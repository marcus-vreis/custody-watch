"""O que a tela ao vivo mostra: a fila, os eventos e o quadro anotado.

A página de revisão (`report.py`) é o fim de uma sessão; esta é o meio dela.
Mostra o mesmo conteúdo -- quem, com que gravidade e por quê -- mas enquanto
a câmera ainda está rodando, e sem clipe: ao vivo o operador olha para o
quadro atual, e o clipe é o que ele pede depois.

`Painel` é o único ponto de contato entre a thread que processa quadros e a
que serve HTTP. Guarda só o último quadro e o último estado: a tela sempre
quer o agora, e acumular o passado aqui seria um vazamento numa câmera que
roda por dias.
"""

from __future__ import annotations

import threading
from itertools import islice
from typing import Any

import cv2
import numpy as np

from .events import EventKind
from .orchestrator import LiveSession
from .perfil import PerfilEstagios
from .source_health import SourceHealth
from .tracking import TrackedDetection
from .types import FlagLevel

EVENTOS_MAX = 20

EVENTOS_DE_CUSTODIA = frozenset(
    {
        EventKind.BAG_APPEARED,
        EventKind.BAG_OWNED,
        EventKind.BAG_UNATTENDED,
        EventKind.BAG_REATTENDED,
        EventKind.BAG_AMBIGUOUS,
        EventKind.BAG_OCCLUDED,
        EventKind.BAG_REMOVED_BY_OWNER,
        EventKind.BAG_REMOVED_BY_STRANGER,
    }
)
"""O que vai para a lista da tela. Religar trilha e formar grupo são
contabilidade interna: no vídeo do portão, 13 dos 20 eventos recentes eram
religações, e a lista que devia mostrar o furto mostrava ruído. A lista é
explícita de propósito -- evento novo só aparece para o operador quando
alguém decide que ele importa."""
FILA_MAX = 25
QUALIDADE_JPEG = 80

# BGR, que é o que o OpenCV desenha.
VERMELHO = (57, 57, 230)
LARANJA = (97, 162, 244)
AZUL = (228, 202, 72)
CINZA = (150, 150, 150)


def _fila(sessao: LiveSession, fila_max: int) -> list[dict[str, Any]]:
    return [
        {
            "posicao": posicao,
            "pessoa": item.person,
            "nivel": item.top_level.name,
            "score": round(item.score, 2),
            "explicacoes": list(item.explanations),
            "clipe": [round(item.clip_start, 1), round(item.clip_end, 1)],
        }
        for posicao, item in enumerate(sessao.queue()[:fila_max], start=1)
    ]


def _eventos(sessao: LiveSession, eventos_max: int) -> list[dict[str, Any]]:
    """Os últimos de custódia, mostrados do mais novo para o mais antigo."""
    ultimos = islice(
        (e for e in reversed(sessao.events) if e.kind in EVENTOS_DE_CUSTODIA), eventos_max
    )
    return sorted(
        (
            {
                "t": round(e.t_start, 1),
                "tipo": e.kind.value,
                "bagagem": e.bag,
                "pessoa": e.subject,
                "grupo": e.party,
            }
            for e in ultimos
        ),
        key=lambda e: e["t"],
        reverse=True,
    )


def estado(
    sessao: LiveSession, eventos_max: int = EVENTOS_MAX, fila_max: int = FILA_MAX
) -> dict[str, Any]:
    """Tudo que a tela precisa, em tipos que viram JSON sem conversão."""
    return {
        "t": sessao.t,
        "quadros": sessao.frames,
        "ancoras": len(sessao.anchors()),
        "fila": _fila(sessao, fila_max),
        "eventos": _eventos(sessao, eventos_max),
    }


def _cor_e_rotulo(
    det: TrackedDetection, sessao: LiveSession
) -> tuple[tuple[int, int, int], str, int]:
    if det.cls == "person":
        nivel = sessao.person_level(det.track_id)
        pessoa = sessao.canonical_person(det.track_id)
        if nivel is not None and nivel >= FlagLevel.N3:
            return VERMELHO, f"N3 p{pessoa}", 3
        if nivel is not None and nivel >= FlagLevel.N2:
            return LARANJA, f"N2 p{pessoa}", 2
        return CINZA, "", 1

    bagagem = sessao.bag_for_track(det.track_id)
    if bagagem is not None and bagagem in sessao.anchors():
        dono = f" g{bagagem.owner_party}" if bagagem.owner_party is not None else " órfã"
        return AZUL, f"bagagem {bagagem.bag_id}{dono}", 2
    return CINZA, "", 1


RAIO_APONTADA = 14
"""Raio do círculo que marca a bagagem apontada, em pixels de 360p."""

ALTURA_DE_REFERENCIA = 360.0
"""Altura em que a borda de um pixel por nível já se vê. Acima dela, traço e
letra crescem junto com o quadro: a tela mostra 1920px reduzidos à largura do
navegador, e uma borda de três pixels em 1080p sumiu por completo no primeiro
clipe MEVA que rodou aqui."""


def _desenha_apontadas(anotado: np.ndarray, sessao: LiveSession, escala: float) -> None:
    """A bagagem que o operador apontou não tem caixa de detector.

    Sem desenhá-la no pixel apontado, quem clicou não tem como saber se o
    clique pegou -- e a âncora mais importante da tela seria a única
    invisível.
    """
    ancoradas = {b.bag_id: b for b in sessao.anchors()}
    raio = int(round(RAIO_APONTADA * escala))
    for bag_id, (px, py) in sessao.apontadas().items():
        bagagem = ancoradas.get(bag_id)
        if bagagem is None:
            continue
        centro = (int(round(px)), int(round(py)))
        cv2.circle(anotado, centro, raio, AZUL, max(1, int(round(2 * escala))))
        cv2.drawMarker(anotado, centro, AZUL, cv2.MARKER_CROSS, raio, max(1, int(round(escala))))
        dono = f"g{bagagem.owner_party}" if bagagem.owner_party is not None else "sem dono"
        cv2.putText(
            anotado,
            f"apontada {bag_id} ({dono})",
            (centro[0] + raio, centro[1]),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5 * escala,
            AZUL,
            max(1, int(round(2 * escala))),
        )


def desenha(quadro: np.ndarray, tracked: list[TrackedDetection], sessao: LiveSession) -> np.ndarray:
    """O quadro com as caixas coloridas pelo que a lógica decidiu.

    Vermelho e laranja são N3 e N2; azul é bagagem com custódia em aberto.
    Todo o resto fica cinza e fino: a cor é o que decide para onde o operador
    olha primeiro, e cor demais é o mesmo que nenhuma.
    """
    anotado = quadro.copy()
    escala = max(1.0, anotado.shape[0] / ALTURA_DE_REFERENCIA)
    _desenha_apontadas(anotado, sessao, escala)
    for det in tracked:
        cor, rotulo, espessura = _cor_e_rotulo(det, sessao)
        traco = max(1, int(round(espessura * escala)))
        x0, y0, x1, y1 = (int(round(v)) for v in det.bbox)
        cv2.rectangle(anotado, (x0, y0), (x1, y1), cor, traco)
        if rotulo:
            altura_letra = int(round(12 * escala))
            cv2.putText(
                anotado,
                rotulo,
                (x0, max(altura_letra, y0 - traco - 2)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5 * escala,
                cor,
                max(1, int(round(2 * escala))),
            )
    return anotado


class Painel:
    """O último quadro e o último estado, trocados entre duas threads."""

    def __init__(
        self,
        source_health: SourceHealth | None = None,
        journal_status=None,
        recovery_status=None,
        perfil: PerfilEstagios | None = None,
    ) -> None:
        self.perfil = perfil
        """Latência por estágio do laço que alimenta este painel; `None` desliga."""
        self._trava = threading.Lock()
        self._source_health = source_health
        self._journal_status = journal_status
        self._recovery_status = recovery_status
        self._jpeg: bytes | None = None
        self._estado: dict[str, Any] = {}
        self._tamanho: tuple[float, float] | None = None

    def atualiza(self, quadro: np.ndarray, estado_atual: dict[str, Any]) -> None:
        ok, codificado = cv2.imencode(".jpg", quadro, [cv2.IMWRITE_JPEG_QUALITY, QUALIDADE_JPEG])
        altura, largura = quadro.shape[:2]
        with self._trava:
            if ok:
                self._jpeg = codificado.tobytes()
            self._estado = estado_atual
            self._tamanho = (float(largura), float(altura))

    def tamanho(self) -> tuple[float, float] | None:
        """Largura e altura do último quadro, em pixels.

        O clique chega da tela em fração do quadro -- o navegador mostra a
        imagem reduzida, e mandar pixel de tela apontaria outro lugar da cena.
        É aqui que a fração vira pixel.
        """
        with self._trava:
            return self._tamanho

    def jpeg(self, segment_id: str | None = None) -> bytes | None:
        with self._trava:
            if segment_id is not None and self._estado.get("segment_id") != segment_id:
                return None
            return self._jpeg

    def metricas(self) -> dict[str, Any] | None:
        """Latência por estágio e FPS efetivo (só números), ou None sem perfil."""
        return self.perfil.snapshot() if self.perfil is not None else None

    def estado(self) -> dict[str, Any]:
        with self._trava:
            atual = dict(self._estado)
        # Atualiza a idade na consulta HTTP, não só quando chegar outro frame.
        if self._source_health is not None:
            atual["fonte"] = self._source_health.snapshot()
        if self._journal_status is not None:
            atual["journal"] = self._journal_status()
        if self._recovery_status is not None:
            atual["recovery"] = self._recovery_status()
        return atual


__all__ = ["Painel", "desenha", "estado"]
