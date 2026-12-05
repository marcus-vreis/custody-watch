"""`load_clip(with_appearance=True)`: aparência por recorte, sem baixar o CAVIAR."""

import io
import tarfile

import cv2
import numpy as np
import pytest

from custody_watch.caviar import BAG_ID_OFFSET, load_clip

SCENARIO = "LeftBag"
SIGNATURE_LEN = 2 * (12 + 6 + 6)
XML = """<dataset>
  <frame number="0">
    <objectlist>
      <object id="1"><box h="40" w="20" xc="30" yc="30"/><hypothesislist>
        <hypothesis><role>walker</role></hypothesis></hypothesislist></object>
      <object id="2"><box h="40" w="20" xc="80" yc="30"/><hypothesislist>
        <hypothesis><role>walker</role></hypothesis></hypothesislist></object>
      <object id="4"><box h="20" w="20" xc="55" yc="60"/><hypothesislist>
        <hypothesis><role>leaving object</role></hypothesis></hypothesislist></object>
      <object id="5"><box h="40" w="20" xc="500" yc="30"/><hypothesislist>
        <hypothesis><role>walker</role></hypothesis></hypothesislist></object>
      <object id="6"><box h="2" w="2" xc="5" yc="5"/><hypothesislist>
        <hypothesis><role>walker</role></hypothesis></hypothesislist></object>
      <object id="7"><box h="40" w="20" xc="-50" yc="30"/><hypothesislist>
        <hypothesis><role>walker</role></hypothesis></hypothesislist></object>
    </objectlist>
  </frame>
  <frame number="25">
    <objectlist>
      <object id="1"><box h="40" w="20" xc="30" yc="30"/><hypothesislist>
        <hypothesis><role>walker</role></hypothesis></hypothesislist></object>
    </objectlist>
  </frame>
</dataset>
"""


def _jpeg(image):
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok
    return encoded.tobytes()


@pytest.fixture
def root(tmp_path):
    folder = tmp_path / SCENARIO
    folder.mkdir()
    (folder / "lb1gt.xml").write_text(XML, encoding="utf-8")
    image = np.zeros((100, 120, 3), np.uint8)
    image[:, :60] = (0, 0, 255)
    image[:, 60:] = (255, 0, 0)
    members = {"LeftBag/readme.txt": b"nao e jpeg", "LeftBag/frame0000.JPG": _jpeg(image)}
    with tarfile.open(folder / f"{SCENARIO}_jpg.tar.gz", "w:gz") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return tmp_path


def _by_track(tracked):
    return {d.track_id: d for d in tracked}


def test_padrao_nao_le_o_tar_e_nao_calcula_aparencia(root):
    (root / SCENARIO / f"{SCENARIO}_jpg.tar.gz").unlink()

    frames = dict(load_clip(root, SCENARIO))

    assert all(d.appearance is None for d in frames[0.0])


def test_pessoas_com_recorte_valido_ganham_assinatura_distinta_por_cor(root):
    tracked = _by_track(dict(load_clip(root, SCENARIO, with_appearance=True))[0.0])

    left, right = tracked[1].appearance, tracked[2].appearance
    assert len(left.signature) == len(right.signature) == SIGNATURE_LEN
    assert left.signature != right.signature


def test_bagagem_nunca_recebe_aparencia_mesmo_com_imagem(root):
    tracked = _by_track(dict(load_clip(root, SCENARIO, with_appearance=True))[0.0])

    bag = tracked[4 + BAG_ID_OFFSET]
    assert bag.cls == "suitcase"
    assert bag.appearance is None


@pytest.mark.parametrize(
    ("track", "motivo"),
    [
        (5, "caixa fora da imagem"),
        (6, "recorte pequeno demais"),
        (7, "x negativo vira recorte vazio"),
    ],
)
def test_recorte_vazio_ou_pequeno_fica_sem_aparencia(root, track, motivo):
    tracked = _by_track(dict(load_clip(root, SCENARIO, with_appearance=True))[0.0])

    assert tracked[track].cls == "person", motivo
    assert tracked[track].appearance is None, motivo


def test_frame_sem_jpeg_no_tar_mantem_as_caixas_sem_aparencia(root):
    frames = dict(load_clip(root, SCENARIO, with_appearance=True))

    assert [d.track_id for d in frames[1.0]] == [1]
    assert frames[1.0][0].appearance is None


def test_jpeg_corrompido_mantem_as_caixas_sem_aparencia_e_nao_afeta_os_outros(root):
    corrompido = b"isto nao e um jpeg valido" * 8
    assert cv2.imdecode(np.frombuffer(corrompido, np.uint8), cv2.IMREAD_COLOR) is None
    archive = root / SCENARIO / f"{SCENARIO}_jpg.tar.gz"
    with tarfile.open(archive, "r:gz") as tar:
        valido = tar.extractfile("LeftBag/frame0000.JPG").read()
    members = {"LeftBag/frame0000.JPG": valido, "LeftBag/frame0025.jpg": corrompido}
    with tarfile.open(archive, "w:gz") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))

    frames = dict(load_clip(root, SCENARIO, with_appearance=True))

    assert [(d.track_id, d.cls, d.appearance) for d in frames[1.0]] == [(1, "person", None)]
    assert frames[1.0][0].bbox == (20.0, 10.0, 40.0, 50.0)
    assert _by_track(frames[0.0])[1].appearance is not None
