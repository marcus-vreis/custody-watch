"""Caracterização de `multicamera_media.FrameImages` antes da decomposição (#83).

Trava o comportamento atual: ordem das recusas, mensagens, liberação da captura em todo
caminho, busca (inclusive para trás), anotação, escala, qualidade JPEG e o esquema SVG.
Passa no código anterior à extração.
"""

import json
import os
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from custody_watch import multicamera_media as media
from custody_watch.camera_registry import load_camera_registry
from custody_watch.multicamera_media import FrameImages
from tests.multicamera_fixture import make_registry
from tests.recorded_fixture import reference, write_json
from tests.test_multicamera_media import make_video_registry

_REAL_CAPTURE = cv2.VideoCapture


class SpyCapture:
    """Delega ao decoder real e registra uso; `mode` força cada falha."""

    instances: list = []
    mode: dict = {}

    def __init__(self, path):
        self.real = _REAL_CAPTURE(path)
        self.sets = []
        self.reads = 0
        self.released = 0
        type(self).instances.append(self)

    def isOpened(self):
        if "opened" in self.mode:
            return self.mode["opened"]
        return self.real.isOpened()

    def set(self, prop, value):
        self.sets.append((prop, value))
        if "set_ok" in self.mode:
            return self.mode["set_ok"]
        return self.real.set(prop, value)

    def read(self):
        self.reads += 1
        if "read" in self.mode:
            return self.mode["read"]
        result = self.real.read()
        if "on_read" in self.mode:
            self.mode["on_read"]()
        return result

    def get(self, prop):
        if "position" in self.mode:
            return self.mode["position"]
        return self.real.get(prop)

    def release(self):
        self.released += 1
        self.real.release()


@pytest.fixture
def spy(monkeypatch):
    SpyCapture.instances = []
    SpyCapture.mode = {}
    monkeypatch.setattr(media.cv2, "VideoCapture", SpyCapture)
    return SpyCapture


def _video(tmp_path, **kwargs):
    path, video = make_video_registry(tmp_path, **kwargs)
    return FrameImages(load_camera_registry(path)), video


# --- liberação da captura e busca ---------------------------------------------------


def test_sucesso_libera_a_captura_e_posiciona_no_indice_pedido(tmp_path, spy):
    images, _ = _video(tmp_path)

    image = images.get("cam-a", "segment-1", 2)

    assert image.content_type == "image/jpeg"
    (capture,) = spy.instances
    assert capture.sets == [(cv2.CAP_PROP_POS_FRAMES, 2)]
    assert capture.reads == 1
    assert capture.released == 1


def test_busca_para_tras_abre_nova_captura_e_posiciona_de_novo(tmp_path, spy):
    images, _ = _video(tmp_path)

    late = images.get("cam-a", "segment-1", 3)
    early = images.get("cam-a", "segment-1", 0)

    assert [c.sets for c in spy.instances] == [
        [(cv2.CAP_PROP_POS_FRAMES, 3)],
        [(cv2.CAP_PROP_POS_FRAMES, 0)],
    ]
    assert [c.released for c in spy.instances] == [1, 1]
    decoded_late = cv2.imdecode(np.frombuffer(late.data, dtype=np.uint8), cv2.IMREAD_COLOR)
    decoded_early = cv2.imdecode(np.frombuffer(early.data, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded_late[230, 390, 0] == pytest.approx(210, abs=5)
    assert decoded_early[230, 390, 0] == pytest.approx(30, abs=5)


def test_captura_nao_aberta_recusa_sem_posicionar_e_libera(tmp_path, spy):
    images, _ = _video(tmp_path)
    spy.mode = {"opened": False}

    with pytest.raises(ValueError, match="^não foi possível posicionar o vídeo local$"):
        images.get("cam-a", "segment-1", 1)

    (capture,) = spy.instances
    assert capture.sets == []
    assert capture.reads == 0
    assert capture.released == 1


def test_posicionamento_recusado_nao_le_e_libera(tmp_path, spy):
    images, _ = _video(tmp_path)
    spy.mode = {"set_ok": False}

    with pytest.raises(ValueError, match="^não foi possível posicionar o vídeo local$"):
        images.get("cam-a", "segment-1", 1)

    (capture,) = spy.instances
    assert capture.reads == 0
    assert capture.released == 1


@pytest.mark.parametrize("result", [(False, None), (True, None), (False, np.zeros((2, 2, 3)))])
def test_leitura_sem_quadro_recusa_e_libera(tmp_path, spy, result):
    images, _ = _video(tmp_path)
    spy.mode = {"read": result}

    with pytest.raises(ValueError, match="^não foi possível ler o quadro local$"):
        images.get("cam-a", "segment-1", 1)

    assert [c.released for c in spy.instances] == [1]


@pytest.mark.parametrize("position", [1.0, 3.0, 2.6, 0.0])
def test_decoder_que_nao_confirma_o_indice_recusa_e_libera(tmp_path, spy, position):
    images, _ = _video(tmp_path)
    spy.mode = {"position": position}

    with pytest.raises(ValueError, match="^decoder não confirmou o índice do quadro$"):
        images.get("cam-a", "segment-1", 1)

    assert [c.released for c in spy.instances] == [1]


@pytest.mark.parametrize("position", [2.0, 2.4, 1.6])
def test_decoder_dentro_da_tolerancia_de_meio_quadro_aceita(tmp_path, spy, position):
    images, _ = _video(tmp_path)
    spy.mode = {"position": position}

    assert images.get("cam-a", "segment-1", 1).content_type == "image/jpeg"
    assert [c.released for c in spy.instances] == [1]


def test_posicao_nao_finita_do_decoder_recusa_e_libera(tmp_path, spy):
    images, _ = _video(tmp_path)
    spy.mode = {"position": float("nan")}

    with pytest.raises(ValueError, match="índice do decoder"):
        images.get("cam-a", "segment-1", 1)

    assert [c.released for c in spy.instances] == [1]


def test_falha_de_codificacao_recusa_e_libera(tmp_path, spy, monkeypatch):
    images, _ = _video(tmp_path)
    monkeypatch.setattr(media.cv2, "imencode", lambda *args: (False, None))

    with pytest.raises(ValueError, match="^falha na codificação JPEG$"):
        images.get("cam-a", "segment-1", 1)

    assert [c.released for c in spy.instances] == [1]


def test_video_alterado_durante_a_leitura_recusa_e_libera(tmp_path, spy):
    images, video = _video(tmp_path)

    def touch():
        stat = video.stat()
        os.utime(video, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))

    spy.mode = {"on_read": touch}

    with pytest.raises(ValueError, match="^vídeo alterado durante a leitura$"):
        images.get("cam-a", "segment-1", 1)

    assert [c.released for c in spy.instances] == [1]


def test_mtime_diferente_antes_de_abrir_recusa_sem_abrir_captura(tmp_path, spy):
    images, video = _video(tmp_path)
    stat = video.stat()
    os.utime(video, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))

    with pytest.raises(ValueError, match="^vídeo alterado após o carregamento$"):
        images.get("cam-a", "segment-1", 1)

    assert spy.instances == []


# --- ordem das recusas ---------------------------------------------------------------


def test_resolucao_e_validada_antes_de_camera_e_quadro(tmp_path, spy):
    images, _ = _video(tmp_path)

    with pytest.raises(ValueError, match="^resolution: esperado preview ou source$"):
        images.get("outra", "velho", "x", resolution="zzz")

    assert spy.instances == []


def test_camera_e_validada_antes_do_tipo_do_indice(tmp_path):
    images = FrameImages(load_camera_registry(make_registry(tmp_path)))

    with pytest.raises(ValueError, match="^câmera ou segmento desconhecido$"):
        images.get("outra", "segment-1", "x")
    with pytest.raises(ValueError, match="^câmera ou segmento desconhecido$"):
        images.get("cam-a", "velho", "x")


@pytest.mark.parametrize("index", [True, False, "0", 0.0, None])
def test_indice_nao_inteiro_e_recusado_antes_da_busca_do_quadro(tmp_path, index):
    images = FrameImages(load_camera_registry(make_registry(tmp_path)))

    with pytest.raises(ValueError, match="^frame_index: esperado inteiro$"):
        images.get("cam-a", "segment-1", index)


@pytest.mark.parametrize(
    "camera,index", [("cam-a", -1), ("cam-a", 100), ("cam-b", 2)], ids=["neg", "alto", "missing"]
)
def test_quadro_ausente_ou_nao_observado_recusa(tmp_path, camera, index):
    images = FrameImages(load_camera_registry(make_registry(tmp_path)))

    with pytest.raises(ValueError, match="^quadro observado não encontrado$"):
        images.get(camera, "segment-1", index)


def test_fonte_nao_verificada_recusa_sem_abrir_captura(tmp_path, spy):
    path = make_registry(tmp_path)
    manifest = tmp_path / "cam-a" / "manifest.json"
    data = json.loads(manifest.read_text(encoding="utf-8"))
    data["source"]["kind"] = "video"
    data["source"]["file"]["path"] = None
    data["predictions"]["provenance"] = "detector"
    write_json(manifest, data)
    group = json.loads(path.read_text(encoding="utf-8"))
    group["cameras"][0]["recording"].update({**reference(manifest), "path": "cam-a/manifest.json"})
    write_json(path, group)
    images = FrameImages(load_camera_registry(path))

    with pytest.raises(ValueError, match="^vídeo local indisponível$"):
        images.get("cam-a", "segment-1", 0)

    assert spy.instances == []


# --- integridade na construção -------------------------------------------------------


def test_mesmo_tamanho_com_conteudo_diferente_diverge_pelo_hash(tmp_path):
    path, video = make_video_registry(tmp_path)
    registry = load_camera_registry(path)
    original = video.read_bytes()
    video.write_bytes(bytes(byte ^ 1 for byte in original))

    with pytest.raises(ValueError, match="^integridade do vídeo diverge da gravação$"):
        FrameImages(registry)


def test_fonte_sintetica_nao_exige_arquivo_nem_abre_captura(tmp_path, spy):
    images = FrameImages(load_camera_registry(make_registry(tmp_path)))

    assert images.get("cam-a", "segment-1", 0).content_type == "image/svg+xml"
    assert spy.instances == []


# --- anotação, escala e qualidade ----------------------------------------------------


def test_anotacao_desenha_cada_deteccao_com_cor_por_classe_e_rotulo(tmp_path, monkeypatch):
    images, _ = _video(tmp_path)
    rects, texts = [], []
    real_rect, real_text = cv2.rectangle, cv2.putText

    def rect(image, p1, p2, color, thickness):
        rects.append((p1, p2, color, thickness))
        return real_rect(image, p1, p2, color, thickness)

    def text(image, label, origin, font, scale, color, thickness, line):
        texts.append((label, origin, font, scale, color, thickness, line))
        return real_text(image, label, origin, font, scale, color, thickness, line)

    monkeypatch.setattr(media.cv2, "rectangle", rect)
    monkeypatch.setattr(media.cv2, "putText", text)

    images.get("cam-a", "segment-1", 0)

    assert rects == [
        ((100, 0), (200, 200), (202, 213, 107), 2),
        ((210, 150), (250, 200), (130, 187, 243), 2),
    ]
    assert texts == [
        ("1", (100, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (202, 213, 107), 1, cv2.LINE_AA),
        ("9", (210, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (130, 187, 243), 1, cv2.LINE_AA),
    ]


def test_quadro_sem_deteccao_nao_desenha(tmp_path, monkeypatch):
    path, _ = make_video_registry(tmp_path)
    images = FrameImages(load_camera_registry(path))
    calls = []
    monkeypatch.setattr(media.cv2, "rectangle", lambda *a: calls.append(a))
    # cam-a só tem detecções; cam-b é sintética. Troca o quadro por um sem detecções.
    frames = images._frames["cam-a"]
    frames[0] = SimpleNamespace(status="observed", detections=[], t=0.0)

    assert images.get("cam-a", "segment-1", 0).content_type == "image/jpeg"
    assert calls == []


@pytest.mark.parametrize(
    "size,resolution,expected_shape,quality",
    [
        ((1440, 900), "preview", (720, 1152, 3), 80),
        ((1440, 900), "source", (900, 1440, 3), 95),
        ((2000, 600), "preview", (384, 1280, 3), 80),
        ((400, 240), "preview", (240, 400, 3), 80),
        ((400, 240), "source", (240, 400, 3), 95),
    ],
)
def test_escala_e_qualidade_dependem_da_resolucao(
    tmp_path, monkeypatch, size, resolution, expected_shape, quality
):
    path, _ = make_video_registry(tmp_path, size=size)
    images = FrameImages(load_camera_registry(path))
    params = []
    real = cv2.imencode

    def encode(ext, image, options):
        params.append((ext, tuple(options)))
        return real(ext, image, options)

    monkeypatch.setattr(media.cv2, "imencode", encode)

    image = images.get("cam-a", "segment-1", 1, resolution=resolution)

    decoded = cv2.imdecode(np.frombuffer(image.data, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape == expected_shape
    assert params == [(".jpg", (cv2.IMWRITE_JPEG_QUALITY, quality))]


# --- esquema SVG ---------------------------------------------------------------------


def _svg(tmp_path, camera, index):
    images = FrameImages(load_camera_registry(make_registry(tmp_path)))
    return images.get(camera, "segment-1", index).data.decode("utf-8")


def test_esquema_com_pessoa_e_mala_tem_forma_e_rotulos_exatos(tmp_path):
    svg = _svg(tmp_path, "cam-b", 0)

    assert svg == (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400.0 240.0"><defs>'
        '<pattern id="grid" width="25" height="25" patternUnits="userSpaceOnUse">'
        '<path d="M 25 0 L 0 0 0 25" fill="none" stroke="#243344" stroke-width=".6"/>'
        "</pattern></defs>"
        '<rect x="0" y="0" width="400.0" height="240.0" fill="#101a26"/>'
        '<rect x="0" y="0" width="400.0" height="240.0" fill="url(#grid)"/>'
        '<rect x="200.0" y="0.0" width="100.0" height="200.0" fill="#6bd5c2" '
        'fill-opacity=".1" stroke="#6bd5c2" stroke-width="2"/>'
        '<text x="205.0" y="18.0" fill="#6bd5c2" font-size="12" '
        'font-family="sans-serif">Pessoa #1</text>'
        '<rect x="310.0" y="150.0" width="40.0" height="50.0" fill="#f3bb82" '
        'fill-opacity=".1" stroke="#f3bb82" stroke-width="2"/>'
        '<text x="315.0" y="168.0" fill="#f3bb82" font-size="12" '
        'font-family="sans-serif">Mala #9</text>'
        '<text x="10" y="228.0" fill="#9aabba" font-size="11" font-family="sans-serif">'
        "Esquema sintético · cam-b · mídia 1s</text></svg>"
    )


def test_esquema_de_quadro_sem_deteccao_usa_a_mesma_moldura_do_cache_inteiro(tmp_path):
    svg = _svg(tmp_path, "cam-b", 1)

    assert 'viewBox="0 0 400.0 240.0"' in svg
    assert "<text" in svg and svg.count("<text") == 1
    assert "Pessoa" not in svg and "Mala" not in svg
    assert svg.endswith("Esquema sintético · cam-b · mídia 2s</text></svg>")


def _stub(camera_id, boxes, current=None, t=0.0):
    detections = [SimpleNamespace(bbox=box, cls=cls, track_id=track) for box, cls, track in boxes]
    frame = SimpleNamespace(
        detections=detections if current is None else current, t=t, status="observed"
    )
    recording = SimpleNamespace(frames=[frame])
    return SimpleNamespace(camera_id=camera_id, recording=recording), frame


def test_esquema_sem_deteccoes_no_cache_usa_moldura_padrao():
    camera, frame = _stub("c", [])

    svg = FrameImages._schematic(camera, frame).decode("utf-8")

    assert svg.startswith('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 240">')
    assert 'x="10" y="228"' in svg


def test_esquema_expande_moldura_para_origem_negativa_e_caixas_grandes():
    camera, frame = _stub(
        "c",
        [((-30.0, -10.0, 100.0, 50.0), "person", 1), ((500.0, 300.0, 700.0, 400.0), "suitcase", 2)],
    )

    svg = FrameImages._schematic(camera, frame).decode("utf-8")

    # left/top = menor entre 0 e os cantos; largura/altura = maior canto menos a origem.
    assert 'viewBox="-30.0 -10.0 730.0 410.0"' in svg
    assert '<rect x="-30.0" y="-10.0" width="730.0" height="410.0" fill="#101a26"/>' in svg
    assert 'x="-20.0" y="388.0"' in svg  # legenda: left + 10, top + height - 12


@pytest.mark.parametrize(
    "cls,label",
    [("person", "Pessoa"), ("suitcase", "Mala"), ("backpack", "Mochila"), ("handbag", "Bolsa")],
)
def test_esquema_nomeia_cada_classe(cls, label):
    camera, frame = _stub("c", [((1.0, 2.0, 11.0, 22.0), cls, 7)])

    svg = FrameImages._schematic(camera, frame).decode("utf-8")

    assert f">{label} #7</text>" in svg


def test_esquema_escapa_o_id_da_camera_e_trunca_o_tempo_com_g():
    camera, frame = _stub('a<b&"c', [], t=2.5)

    svg = FrameImages._schematic(camera, frame).decode("utf-8")

    assert "a&lt;b&amp;&quot;c" in svg
    assert "a<b" not in svg
    assert "mídia 2.5s" in svg


@pytest.mark.parametrize("axis,label", [(2, "largura do esquema"), (3, "altura do esquema")])
def test_esquema_recusa_extensao_nao_finita(axis, label):
    box = [0.0, 0.0, 10.0, 10.0]
    box[axis] = float("inf")
    camera, frame = _stub("c", [(tuple(box), "person", 1)])

    with pytest.raises(ValueError, match=label):
        FrameImages._schematic(camera, frame)
