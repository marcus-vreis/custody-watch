"""`scripts/detector_baseline.py` com dataset e detector sintéticos.

Fixa o relatório de recall por classe: o que conta como acerto, o que fica fora
da conta e o que é impresso, sem baixar o CAVIAR nem carregar um modelo.
"""

import importlib.util
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from custody_watch.tracking import TrackedDetection

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "detector_baseline.py"
_spec = importlib.util.spec_from_file_location("detector_baseline_script", SCRIPT)
baseline = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = baseline
_spec.loader.exec_module(baseline)

SCENARIO = "LeftBag"
XML_NAME = "lb1gt.xml"
PERSON_BOX = (40.0, 30.0, 60.0, 70.0)
BAG_BOX = (90.0, 70.0, 110.0, 90.0)
XML = """<dataset>
  <frame number="0"><objectlist>
    <object id="1"><box h="40" w="20" xc="50" yc="50"/><hypothesislist>
      <hypothesis><role>walker</role></hypothesis></hypothesislist></object>
    <object id="4"><box h="20" w="20" xc="100" yc="80"/><hypothesislist>
      <hypothesis><role>leaving object</role></hypothesis></hypothesislist></object>
  </objectlist></frame>
  <frame number="1"><objectlist>
    <object id="1"><box h="60" w="20" xc="50" yc="50"/><hypothesislist>
      <hypothesis><role>walker</role></hypothesis></hypothesislist></object>
  </objectlist></frame>
</dataset>
"""
ROW = re.compile(r"^(\S+)\s+(person|suitcase)\s+(\d+)\s+(\d+)\s+([\d.]+)%\s+(\d+)px$", re.M)


def det(cls, bbox, track_id=1):
    return TrackedDetection(track_id, cls, bbox)


def fake_video(frames):
    class FakeVideo:
        def __init__(self, _path):
            pass

        def __iter__(self):
            return iter(SimpleNamespace(tracked=tracked) for tracked in frames)

    return FakeVideo


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    folder = tmp_path / SCENARIO
    folder.mkdir()
    (folder / XML_NAME).write_text(XML, encoding="utf-8")
    monkeypatch.setattr(baseline, "DATA", tmp_path)
    monkeypatch.setattr(baseline, "SCENARIOS", {SCENARIO: XML_NAME})
    return tmp_path


def test_dataset_ausente_retorna_1_e_orienta_o_download(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(baseline, "DATA", tmp_path / "ausente")

    assert baseline.main() == 1

    err = capsys.readouterr().err
    assert "dataset ausente" in err
    assert "download_caviar.py" in err


def test_recall_por_classe_so_conta_iou_e_classe_certos_e_ignora_quadro_sem_anotacao(
    dataset, monkeypatch, capsys
):
    frames = [
        [det("person", PERSON_BOX), det("suitcase", (0.0, 0.0, 10.0, 10.0), 9)],
        [det("person", (40.0, 30.0, 60.0, 40.0))],
        [det("person", PERSON_BOX)],
    ]
    monkeypatch.setattr(baseline, "VideoSource", fake_video(frames))

    assert baseline.main() == 0

    out = capsys.readouterr().out
    rows = [(m[1], m[2], m[3], m[4], m[5], m[6]) for m in ROW.finditer(out)]
    assert rows == [
        (SCENARIO, "person", "2", "1", "50.0", "50"),
        (SCENARIO, "suitcase", "1", "0", "0.0", "20"),
    ]
    assert "3 quadros, 4 deteccoes" in out
    assert re.search(r"^TOTAL\s+person\s+2\s+1\s+50\.0%$", out, re.M)
    assert re.search(r"^TOTAL\s+suitcase\s+1\s+0\s+0\.0%$", out, re.M)


def test_classe_errada_com_caixa_perfeita_nao_conta_como_acerto(dataset, monkeypatch, capsys):
    frames = [[det("suitcase", PERSON_BOX), det("person", BAG_BOX)], []]
    monkeypatch.setattr(baseline, "VideoSource", fake_video(frames))

    assert baseline.main() == 0

    out = capsys.readouterr().out
    assert re.search(r"^TOTAL\s+person\s+2\s+0\s+0\.0%$", out, re.M)
    assert re.search(r"^TOTAL\s+suitcase\s+1\s+0\s+0\.0%$", out, re.M)


def test_dois_cenarios_imprimem_em_ordem_e_somam_no_total(dataset, monkeypatch, capsys):
    outro = "Rest"
    (dataset / outro).mkdir()
    (dataset / outro / "rest.xml").write_text(
        XML.replace("role>leaving object", "role>walker"), encoding="utf-8"
    )
    monkeypatch.setattr(baseline, "SCENARIOS", {SCENARIO: XML_NAME, outro: "rest.xml"})
    frames = [[det("person", PERSON_BOX), det("suitcase", BAG_BOX, 9)], []]
    monkeypatch.setattr(baseline, "VideoSource", fake_video(frames))

    assert baseline.main() == 0

    out = capsys.readouterr().out
    rows = [(m[1], m[2], m[3], m[4], m[5], m[6]) for m in ROW.finditer(out)]
    assert rows == [
        (SCENARIO, "person", "2", "1", "50.0", "50"),
        (SCENARIO, "suitcase", "1", "1", "100.0", "20"),
        (outro, "person", "3", "1", "33.3", "40"),
    ]
    assert out.count("2 quadros, 2 deteccoes") == 2
    assert out.index(f"{SCENARIO} ") < out.index(f"{outro} ") < out.index("TOTAL")
    assert re.search(r"^TOTAL\s+person\s+5\s+2\s+40\.0%$", out, re.M)
    assert re.search(r"^TOTAL\s+suitcase\s+1\s+1\s+100\.0%$", out, re.M)
    linhas = out.splitlines()
    assert linhas[0] == f"IoU mínimo {baseline.IOU_MINIMO}, detector YOLO26"
    assert linhas[-3] == "-" * len(linhas[3])


def test_classe_sem_anotacao_nao_gera_linha(dataset, monkeypatch, capsys):
    (dataset / SCENARIO / XML_NAME).write_text(
        XML.replace("role>leaving object", "role>walker"), encoding="utf-8"
    )
    monkeypatch.setattr(baseline, "VideoSource", fake_video([[], []]))

    assert baseline.main() == 0

    out = capsys.readouterr().out
    assert "suitcase" not in out
    assert re.search(r"^TOTAL\s+person\s+3\s+0\s+0\.0%$", out, re.M)
