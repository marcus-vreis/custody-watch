"""Leitura do dataset CAVIAR para dentro do pipeline.

O CAVIAR substitui o PETS2007, que morreu (ver `scripts/download_caviar.py`).
Ele anota a bagagem como objeto próprio, com `role=leaving object`, o que
permite exercitar a camada de lógica sem detector — as caixas do ground truth
entram direto em `to_observations`.

## A calibração que não existe

O PETS2007 distribuía calibração de câmera; o CAVIAR não. A técnica padrão
para suprir isso é ajustar a altura das pessoas em pixels contra a linha da
imagem: num plano de chão visto em perspectiva, `h_px = c * (y_pé - y_horizonte)`.

**Isso não funciona nesta câmera.** Ajustado sobre 5416 caixas de pessoa dos
quatro clipes utilizáveis, o modelo explica 0% da variância: inclinação de
-0,0018 e horizonte em y=17848, numa imagem de 288 linhas. A causa está na
geometria — a câmera do saguão do INRIA é grande-angular apontada de cima, e
nessa configuração todo mundo fica a distância parecida da lente. A altura
média é 31,7px com desvio de 10,5px, e esse desvio é postura, não profundidade.

Então usamos **escala global isotrópica**, derivada da altura média de pessoa
contra `PERSON_HEIGHT_M`. As distâncias resultantes são estimativas com erro
da ordem de 30%, e a perspectiva residual é ignorada. Para medir se o sistema
grita furto onde não há furto, isso basta; para um `P_miss` publicável, não.
"""

from __future__ import annotations

import math
import tarfile
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from .config import Config
from .ground_plane import GroundPlane
from .json_entrada import com_origem, exige_campo
from .reid import describe
from .tracking import TrackedDetection

CAVIAR_FPS = 25.0
PERSON_HEIGHT_M = 1.7
MIN_BOX_HEIGHT_PX = 8
BAG_ROLE = "leaving object"

# Cenário -> arquivo de ground truth. `LeftBag_BehindChair` fica de fora:
# a bagagem não é anotada como objeto nele, então não há o que rastrear.
SCENARIOS = {
    "LeftBag": "lb1gt.xml",
    "LeftBag_AtChair": "lb2gt.xml",
    "LeftBag_PickedUp": "lbpugt.xml",
    "LeftBox": "lbgt.xml",
}


@dataclass(frozen=True)
class AnnotatedBox:
    track_id: int
    is_bag: bool
    xc: float
    yc: float
    w: float
    h: float

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        return (
            self.xc - self.w / 2,
            self.yc - self.h / 2,
            self.xc + self.w / 2,
            self.yc + self.h / 2,
        )


def _inteiro(elemento: ET.Element, atributo: str, base: str) -> int:
    texto = exige_campo(elemento.attrib, atributo, base)
    try:
        return int(texto)
    except ValueError:
        raise ValueError(f"{base}{atributo}: esperado inteiro, recebido {texto!r:.40}") from None


def _medida(elemento: ET.Element, atributo: str, base: str) -> float:
    texto = exige_campo(elemento.attrib, atributo, base)
    try:
        valor = float(texto)
    except ValueError:
        valor = math.nan
    if not math.isfinite(valor):
        raise ValueError(f"{base}{atributo}: esperado número finito, recebido {texto!r:.40}")
    return valor


def _caixa(obj: ET.Element, base: str) -> AnnotatedBox | None:
    """Objeto sem `box` não está no quadro: não é erro."""
    box = obj.find(".//box")
    if box is None:
        return None
    role = obj.find(".//role")
    return AnnotatedBox(
        track_id=_inteiro(obj, "id", base),
        is_bag=role is not None and role.text == BAG_ROLE,
        xc=_medida(box, "xc", f"{base}box."),
        yc=_medida(box, "yc", f"{base}box."),
        w=_medida(box, "w", f"{base}box."),
        h=_medida(box, "h", f"{base}box."),
    )


def _parse_frames(xml_path: Path) -> list[tuple[int, list[AnnotatedBox]]]:
    try:
        root = ET.parse(xml_path).getroot()
    except (ET.ParseError, LookupError, ValueError) as error:
        # LookupError e ValueError: encoding declarado desconhecido ou multibyte.
        raise ValueError(f"{xml_path}: XML malformado: {error}") from None
    frames: list[tuple[int, list[AnnotatedBox]]] = []

    with com_origem(xml_path):
        for i, frame in enumerate(root.findall(".//frame")):
            base = f"frame[{i}]."
            caixas = (
                _caixa(obj, f"{base}object[{j}].")
                for j, obj in enumerate(frame.findall(".//object"))
            )
            boxes = [caixa for caixa in caixas if caixa is not None]
            frames.append((_inteiro(frame, "number", base), boxes))

    return frames


def estimate_metres_per_pixel(data_root: Path) -> float:
    """Escala global a partir da altura média de pessoa.

    Grosseira de propósito: o ajuste em perspectiva não converge nesta câmera
    (ver docstring do módulo). Uma escala única erra a profundidade, mas erra
    de forma previsível e documentada, o que é melhor que um horizonte
    inventado.
    """
    alturas: list[float] = []
    for scenario, xml_name in SCENARIOS.items():
        xml_path = data_root / scenario / xml_name
        # Download parcial não deve derrubar a estimativa: a escala é a média
        # sobre milhares de caixas, e três clipes chegam ao mesmo número.
        if not xml_path.exists():
            continue
        for _, boxes in _parse_frames(xml_path):
            alturas.extend(b.h for b in boxes if not b.is_bag and b.h >= MIN_BOX_HEIGHT_PX)

    if not alturas:
        raise ValueError(f"nenhuma caixa de pessoa encontrada em {data_root}")

    return PERSON_HEIGHT_M / (sum(alturas) / len(alturas))


def ground_plane(metres_per_pixel: float) -> GroundPlane:
    """Homografia de escala pura, para o CAVIAR, que não distribui calibração."""
    return GroundPlane.uniform(metres_per_pixel)


def _load_jpeg_bytes(archive: Path) -> dict[int, bytes]:
    """Índice de frame para JPEG cru, lido do tar numa passada.

    Os bytes crus ocupam cerca de 30 MB por clipe; decodificados seriam 650 MB.
    Decodificar sob demanda troca memória por CPU, que aqui sobra.
    """
    quadros: dict[int, bytes] = {}
    with tarfile.open(archive, "r:gz") as tar:
        for membro in tar:
            if not membro.name.lower().endswith(".jpg"):
                continue
            digitos = "".join(c for c in Path(membro.name).stem if c.isdigit())
            handle = tar.extractfile(membro)
            if digitos and handle is not None:
                quadros[int(digitos)] = handle.read()
    return quadros


def annotated_config(config: Config) -> Config:
    """A mesma configuração, sem o piso de resolução.

    O piso existe para a confiabilidade do detector. Caixa anotada à mão é
    percepção perfeita por construção, e o CAVIAR anota bagagem de 9 a 22px:
    com o piso ligado a avaliação inteira sumiria, e o motivo seria o
    tamanho do vídeo de 2004, não a lógica.
    """
    return replace(config, pipeline=replace(config.pipeline, min_bag_height_px=0.0))


def load_clip(
    data_root: Path,
    scenario: str,
    fps: float = CAVIAR_FPS,
    with_appearance: bool = False,
) -> Iterator[tuple[float, list[TrackedDetection]]]:
    """Frames anotados como o tracker os entregaria.

    Os ids do CAVIAR são reaproveitados entre pessoas e bagagens no mesmo
    clipe, então a bagagem recebe um espaço de ids deslocado para não colidir
    com o de pessoas.
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"cenário desconhecido {scenario!r}; conhecidos {sorted(SCENARIOS)}")

    jpegs: dict[int, bytes] = {}
    if with_appearance:
        jpegs = _load_jpeg_bytes(data_root / scenario / f"{scenario}_jpg.tar.gz")

    for number, boxes in _parse_frames(data_root / scenario / SCENARIOS[scenario]):
        quadro = _decode_frame(jpegs, number, with_appearance)
        tracked = [_clip_detection(b, quadro) for b in boxes]
        yield number / fps, tracked


def _decode_frame(jpegs: dict[int, bytes], number: int, with_appearance: bool) -> np.ndarray | None:
    """Imagem BGR do frame, ou `None` sem aparência, sem JPEG ou com JPEG corrompido."""
    quadro = None
    if with_appearance and number in jpegs:
        quadro = cv2.imdecode(np.frombuffer(jpegs[number], np.uint8), cv2.IMREAD_COLOR)
    return quadro


def _clip_detection(b: AnnotatedBox, quadro: np.ndarray | None) -> TrackedDetection:
    """A caixa anotada como o tracker a entregaria, com aparência só de pessoa."""
    aparencia = None
    if quadro is not None and not b.is_bag:
        x0, y0, x1, y1 = (int(round(v)) for v in b.bbox)
        recorte = quadro[max(y0, 0) : max(y1, 0), max(x0, 0) : max(x1, 0)]
        if recorte.size:
            aparencia = describe(recorte)

    return TrackedDetection(
        track_id=b.track_id + (BAG_ID_OFFSET if b.is_bag else 0),
        cls="suitcase" if b.is_bag else "person",
        bbox=b.bbox,
        appearance=aparencia,
    )


def load_frames(
    data_root: Path, scenario: str, fps: float = CAVIAR_FPS
) -> Iterator[tuple[float, np.ndarray, list[TrackedDetection]]]:
    """Como `load_clip`, mas entregando também a imagem BGR de cada frame.

    Usado pelo recorte de clipe, que precisa dos pixels. O resto do pipeline
    continua sem vê-los.
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"cenário desconhecido {scenario!r}; conhecidos {sorted(SCENARIOS)}")

    jpegs = _load_jpeg_bytes(data_root / scenario / f"{scenario}_jpg.tar.gz")

    for number, boxes in _parse_frames(data_root / scenario / SCENARIOS[scenario]):
        if number not in jpegs:
            continue
        quadro = cv2.imdecode(np.frombuffer(jpegs[number], np.uint8), cv2.IMREAD_COLOR)
        if quadro is None:
            continue

        tracked = [
            TrackedDetection(
                track_id=b.track_id + (BAG_ID_OFFSET if b.is_bag else 0),
                cls="suitcase" if b.is_bag else "person",
                bbox=b.bbox,
            )
            for b in boxes
        ]
        yield number / fps, quadro, tracked


BAG_ID_OFFSET = 1000
