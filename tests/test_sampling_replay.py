import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from custody_watch.recorded_predictions import load_recording
from custody_watch.recorded_sampling import (
    SamplingPolicy,
    apply_policy,
    evaluate_policies,
    parse_policy,
)
from tests.recorded_fixture import make_recording

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_sampling.py"


@pytest.fixture
def recording(tmp_path):
    return load_recording(make_recording(tmp_path / "inputs"))


def _row(report, name):
    return next(row for row in report["policies"] if row["policy"] == name)


def test_espacar_quadros_preserva_relogio_e_nao_antecipa_evento(recording):
    sampled = apply_policy(recording, parse_policy("uniform:5"))

    times = [t for t, _ in sampled.observations()]
    assert times == [float(i) for i in range(0, 46, 5)]  # timestamps originais, sem compressão

    report = evaluate_policies(recording, [parse_policy("uniform:5")])
    full, uniform = _row(report, "full"), _row(report, "uniform:5")
    delay_full = full["metrics"]["bag_unattended"]["delays_s"]
    delay_uniform = uniform["metrics"]["bag_unattended"]["delays_s"]
    assert delay_full == [25.0]
    assert delay_uniform and delay_uniform[0] >= delay_full[0]


def test_quadro_descartado_e_ausente_nao_vazio_nem_caixa_repetida(recording):
    sampled = apply_policy(recording, parse_policy("uniform:3"))

    counts = sampled.frame_counts
    assert counts["expected"] == 46
    assert counts["observed"] == 16
    assert counts["missing"] == 30
    assert counts["empty"] == 0
    dropped = [frame for frame in sampled.frames if frame.status == "missing"]
    assert all(frame.detections == () for frame in dropped)
    assert len(sampled.frames) == len(recording.frames)


def test_evento_curto_entre_amostras_e_perdido_e_aparece_no_relatorio(recording):
    report = evaluate_policies(recording, [parse_policy("uniform:20")])

    metrics = _row(report, "uniform:20")["metrics"]["bag_unattended"]
    assert metrics["matched"] == 0
    assert metrics["missed"] == 1
    assert metrics["matched_in_full_but_not_here"] == 1
    assert _row(report, "full")["metrics"]["bag_unattended"]["matched"] == 1


def test_perda_em_rajada_na_saida_da_pessoa_atrasa_ou_perde_o_evento(recording):
    report = evaluate_policies(recording, [parse_policy("window:4:12")])

    row = _row(report, "window:4:12")
    assert row["frames"]["missing"] == 8
    assert row["frames"]["empty"] == 0
    metrics = row["metrics"]["bag_unattended"]
    assert metrics["matched"] == 0
    assert metrics["missed"] == 1
    assert metrics["spurious"] == 1  # o alarme tardio cai fora da janela de atraso


def test_rajada_com_semente_e_reprodutivel_e_depende_da_semente(recording):
    a = apply_policy(recording, parse_policy("burst:3:0.2:7"))
    b = apply_policy(recording, parse_policy("burst:3:0.2:7"))
    other = apply_policy(recording, parse_policy("burst:3:0.2:8"))

    def dropped(rec):
        return [f.frame_index for f in rec.frames if f.status == "missing"]

    assert dropped(a) == dropped(b)
    assert dropped(a) != dropped(other)
    assert dropped(a)
    assert (
        _row(evaluate_policies(recording, [parse_policy("burst:3:0.2:7")]), "burst:3:0.2:7")["seed"]
        == 7
    )


def test_relatorio_rotula_proxy_unidade_e_limite_do_replay(recording):
    report = evaluate_policies(recording, [parse_policy("uniform:5")])

    assert report["statistical_unit"] == "sequence"
    assert "não é medida de tempo" in report["cost_note"]
    assert "congeladas" in report["limitation"]
    uniform = _row(report, "uniform:5")
    assert uniform["detector_calls_avoided_proxy"] == 36
    assert uniform["observed_retention"] == pytest.approx(10 / 46)
    assert _row(report, "full")["detector_calls_avoided_proxy"] == 0


def test_full_e_sempre_a_linha_de_base_e_nao_se_duplica(recording):
    report = evaluate_policies(recording, [SamplingPolicy("full"), parse_policy("uniform:2")])

    assert [row["policy"] for row in report["policies"]] == ["full", "uniform:2"]


@pytest.mark.parametrize(
    "text",
    [
        "",
        "uniform",
        "uniform:0",
        "uniform:x",
        "window:5:5",
        "window:-1:3",
        "burst:0:0.1:1",
        "burst:2:1.5:1",
        "burst:2:0.1",
        "desconhecida:1",
        "full:1",
    ],
)
def test_politica_invalida_e_recusada(text):
    with pytest.raises(ValueError, match="política inválida"):
        parse_policy(text)


def test_cli_exporta_json_e_csv_e_recusa_sobrescrever(tmp_path):
    manifest = make_recording(tmp_path / "inputs")
    command = [
        sys.executable,
        str(SCRIPT),
        str(manifest),
        "--policy",
        "uniform:5",
        "--policy",
        "window:4:12",
        "--output",
        "report",
    ]

    result = subprocess.run(command, capture_output=True, text=True, cwd=tmp_path)

    assert result.returncode == 0, result.stderr
    document = json.loads((tmp_path / "report" / "sampling.json").read_text(encoding="utf-8"))
    assert document["command"][0] == "evaluate_sampling.py"
    assert [row["policy"] for row in document["reports"][0]["policies"]] == [
        "full",
        "uniform:5",
        "window:4:12",
    ]
    csv_text = (tmp_path / "report" / "sampling.csv").read_text(encoding="utf-8")
    assert "uniform:5" in csv_text and "bag_unattended" in csv_text
    before = (tmp_path / "report" / "sampling.json").read_bytes()
    repeated = subprocess.run(command, capture_output=True, text=True, cwd=tmp_path)
    assert repeated.returncode == 1
    assert (tmp_path / "report" / "sampling.json").read_bytes() == before


def test_cli_politica_invalida_nao_cria_saida(tmp_path):
    manifest = make_recording(tmp_path / "inputs")

    result = subprocess.run(
        [sys.executable, str(SCRIPT), str(manifest), "--policy", "uniform:0", "--output", "r"],
        capture_output=True,
        encoding="utf-8",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        cwd=tmp_path,
    )

    assert result.returncode == 1
    assert not (tmp_path / "r").exists()
    assert "política inválida" in result.stderr
