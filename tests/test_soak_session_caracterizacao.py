"""Caracterização de scripts/soak_session.py (#83): trava o contrato antes de decompor.

Os testes descrevem o comportamento atual (códigos de saída, status, mensagens, o que
conta como orçamento excedido, formato dos artefatos); nada aqui julga se o
comportamento é desejável. Achados ficam marcados com "ACHADO".
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from custody_watch.journal_reader import iter_journal
from custody_watch.session_probe import RETENTION

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "soak_session.py"
MIB = 1024**2


@pytest.fixture
def soak():
    spec = importlib.util.spec_from_file_location("soak_characterization", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run(soak, monkeypatch, capsys, output, *args):
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--output", str(output), *args])
    code = soak.main()
    return code, capsys.readouterr().out


def _summary(output):
    return json.loads((output / "summary.json").read_text(encoding="utf-8"))


def _fixed_memory(rss):
    def snapshot():
        return {
            "python_traced_bytes": None,
            "python_traced_peak_bytes": None,
            "rss_bytes": rss,
            "rss_peak_bytes": rss,
            "rss_scope": "fixed",
        }

    return snapshot


def _journal_rows(output):
    return list(iter_journal(next((output / "journal").iterdir())))


def _interrupt_from(soak, monkeypatch, t_limit):
    original = soak.SessionProbe.feed

    def interrupt(probe, t, tracks):
        if t >= t_limit:
            raise KeyboardInterrupt
        return original(probe, t, tracks)

    monkeypatch.setattr(soak.SessionProbe, "feed", interrupt)


# --- caminho feliz: status, código de saída, mensagem -------------------------------


def test_dentro_dos_orcamentos_sai_zero_e_imprime_resumo(soak, monkeypatch, capsys, tmp_path):
    out = tmp_path / "run"
    code, stdout = _run(soak, monkeypatch, capsys, out, "--frames", "200", "--sample-every", "100")

    summary = _summary(out)
    assert code == 0
    assert summary["status"] == "within_diagnostic_budgets"
    assert summary["exceeded"] == []
    assert summary["unverified"] == []
    assert summary["resources_ok"] is True
    assert summary["faults_ok"] is True
    assert stdout == (
        f"within_diagnostic_budgets: 200 frames sintéticos, 39.8s simulados, "
        f"{summary['wall_s']:.2f}s reais; recursos liberados: True\n"
    )


def test_resumo_publica_metadados_e_limites(soak, monkeypatch, capsys, tmp_path):
    out = tmp_path / "run"
    _run(soak, monkeypatch, capsys, out, "--frames", "100", "--sample-every", "100", "--seed", "3")

    summary = _summary(out)
    assert summary["schema_version"] == 1
    assert summary["mode"] == "synthetic_cpu"
    assert summary["seed"] == 3
    assert summary["step_s"] == 0.2
    assert summary["cycle_frames"] == 100
    assert summary["retention"] == RETENTION
    assert summary["resource_budgets"] == {"rss_mib": None, "feed_max_ms": None}
    assert summary["terminal_archive"]["enabled"] is False
    assert summary["terminal_archive"]["file"] is None
    assert summary["budget_scope"].startswith("limiares diagnósticos")
    assert summary["probe_sha256"] == hashlib.sha256(SCRIPT.read_bytes()).hexdigest()
    assert "scripts/soak_session.py" not in summary["source_sha256"]
    assert "src/custody_watch/orchestrator.py" in summary["source_sha256"]
    assert all("\\" not in key for key in summary["source_sha256"])
    assert len(summary["limits"]) == 6
    assert summary["observed_panel_readable"] is True
    assert set(summary["faults"]) == {"recovered", "exhausted", "blocked"}
    assert summary["last_snapshot"]["input_frames"] == 100
    assert summary["archived_terminal"] == summary["last_snapshot"]["archived_terminal"]


def test_orcamentos_derivados_dos_argumentos(soak, monkeypatch, capsys, tmp_path):
    out = tmp_path / "run"
    _run(
        soak,
        monkeypatch,
        capsys,
        out,
        "--frames",
        "10",
        "--sample-every",
        "10",
        "--max-identities",
        "2",
        "--event-tail",
        "5",
    )

    budgets = _summary(out)["budgets"]
    reid_samples = _summary(out)["config"]["reid"]["max_samples"]
    assert "events_total" not in budgets
    assert budgets["events_retained"] == 5
    assert budgets["history_samples"] == 128
    assert budgets["gate_tracks"] == 6
    assert budgets["appearance_samples"] == 2 * reid_samples
    assert budgets["pending_bag_samples"] == 32
    assert budgets["flags"] == 16
    plain = set(RETENTION) - {
        "events_total",
        "events_retained",
        "history_samples",
        "gate_tracks",
        "appearance_samples",
        "pending_bag_samples",
        "flags",
    }
    assert plain
    assert all(budgets[key] == 2 for key in plain)
    assert set(budgets) == set(RETENTION) - {"events_total"}


def test_arquivo_terminal_opt_in_aparece_no_resumo(soak, monkeypatch, capsys, tmp_path):
    out = tmp_path / "run"
    _run(
        soak,
        monkeypatch,
        capsys,
        out,
        "--frames",
        "100",
        "--sample-every",
        "100",
        "--archive-terminal-bags",
    )

    archive = _summary(out)["terminal_archive"]
    assert archive["enabled"] is True
    assert archive["file"] == "terminal-bags.sqlite"
    assert (out / "terminal-bags.sqlite").is_file()


# --- artefatos: snapshots, curvas, journal -----------------------------------------


def test_snapshots_e_curvas_seguem_a_amostragem(soak, monkeypatch, capsys, tmp_path):
    out = tmp_path / "run"
    _run(soak, monkeypatch, capsys, out, "--frames", "250", "--sample-every", "100")

    rows = [json.loads(line) for line in (out / "snapshots.jsonl").read_text().splitlines()]
    # 100, 200 e uma amostra final porque 250 não é múltiplo de 100.
    assert [row["input_frames"] for row in rows] == [100, 200, 250]
    assert set(rows[0]) == {
        "input_frames",
        "simulated_s",
        "wall_s",
        "counts",
        "archived_terminal",
        "memory",
        "timings",
        "frames",
        "exceeded",
        "threads_total",
        "owned_captures",
    }
    assert rows[0]["owned_captures"] == 0
    assert set(rows[0]["frames"]) == {"received", "processed", "discarded"}
    with (out / "curves.csv").open(encoding="utf-8", newline="") as handle:
        curve = list(csv.DictReader(handle))
    assert [int(row["input_frames"]) for row in curve] == [100, 200, 250]
    assert list(curve[0])[:3] == ["input_frames", "simulated_s", "wall_s"]
    assert list(curve[0])[3 : 3 + len(RETENTION)] == list(RETENTION)
    assert list(curve[0])[-4:] == [
        "rss_bytes",
        "python_traced_bytes",
        "feed_total_s",
        "feed_max_s",
    ]
    assert _summary(out)["last_snapshot"] == rows[-1]


def test_sem_amostra_final_quando_frames_e_multiplo(soak, monkeypatch, capsys, tmp_path):
    out = tmp_path / "run"
    _run(soak, monkeypatch, capsys, out, "--frames", "200", "--sample-every", "100")

    assert len((out / "snapshots.jsonl").read_text().splitlines()) == 2


def test_journal_conta_registros_e_termina_com_fim_normal_do_ensaio(
    soak, monkeypatch, capsys, tmp_path
):
    out = tmp_path / "run"
    _run(soak, monkeypatch, capsys, out, "--frames", "100", "--sample-every", "100")

    rows = _journal_rows(out)
    assert len(rows) == _summary(out)["journal_records"]
    # Contrato mudou de propósito (#181): o fim normal grava segment_end/end_of_file,
    # o mesmo que `serve` grava quando a fonte acaba; antes era segment_interrupted/read_failed.
    assert rows[-1]["kind"] == "segment_end"
    assert rows[-1]["payload"]["reason"] == "end_of_file"
    assert [row["kind"] for row in rows].count("segment_interrupted") == 0


# --- o que conta como orçamento excedido -------------------------------------------


def test_contagem_acima_do_limite_excede_e_sai_dois(soak, monkeypatch, capsys, tmp_path):
    out = tmp_path / "run"
    code, stdout = _run(
        soak,
        monkeypatch,
        capsys,
        out,
        "--frames",
        "300",
        "--sample-every",
        "100",
        "--max-identities",
        "1",
    )

    summary = _summary(out)
    assert code == 2
    assert summary["status"] == "budget_exceeded"
    assert "history_identities" in summary["exceeded"]
    assert summary["exceeded"] == sorted(summary["exceeded"])
    assert stdout.startswith("budget_exceeded: 300 frames sintéticos, 59.8s simulados, ")
    assert stdout.endswith("recursos liberados: True\n")
    # Cada snapshot lista o que excedeu naquele instante; o resumo é a união.
    rows = [json.loads(line) for line in (out / "snapshots.jsonl").read_text().splitlines()]
    union = {key for row in rows for key in row["exceeded"]}
    assert union == set(summary["exceeded"])


def test_limite_exato_nao_excede(soak, monkeypatch, capsys, tmp_path):
    # Comparação estrita (>): descobre o pico real e usa-o como limite.
    probe_out = tmp_path / "probe"
    _run(soak, monkeypatch, capsys, probe_out, "--frames", "100", "--sample-every", "100")
    peak = _summary(probe_out)["last_snapshot"]["counts"]
    derived = {
        "events_total",
        "events_retained",
        "history_samples",
        "gate_tracks",
        "appearance_samples",
        "pending_bag_samples",
        "flags",
    }
    limit = max(count for key, count in peak.items() if key not in derived)
    assert any(count == limit for key, count in peak.items() if key not in derived)

    out = tmp_path / "run"
    code, _ = _run(
        soak,
        monkeypatch,
        capsys,
        out,
        "--frames",
        "100",
        "--sample-every",
        "100",
        "--max-identities",
        str(limit),
    )
    assert code == 0
    assert _summary(out)["exceeded"] == []


def test_rss_acima_do_orcamento_excede(soak, monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(soak, "memory_snapshot", _fixed_memory(10 * MIB + 1))
    out = tmp_path / "run"
    code, _ = _run(
        soak,
        monkeypatch,
        capsys,
        out,
        "--frames",
        "100",
        "--sample-every",
        "100",
        "--max-rss-mib",
        "10",
    )

    summary = _summary(out)
    assert code == 2
    assert summary["status"] == "budget_exceeded"
    assert summary["exceeded"] == ["rss_bytes"]
    assert summary["resource_budgets"] == {"rss_mib": 10.0, "feed_max_ms": None}
    assert summary["unverified"] == []


def test_rss_igual_ao_orcamento_nao_excede(soak, monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(soak, "memory_snapshot", _fixed_memory(10 * MIB))
    out = tmp_path / "run"
    code, _ = _run(
        soak,
        monkeypatch,
        capsys,
        out,
        "--frames",
        "100",
        "--sample-every",
        "100",
        "--max-rss-mib",
        "10",
    )

    assert code == 0
    assert _summary(out)["exceeded"] == []


def test_rss_indisponivel_com_orcamento_e_nao_verificado_e_sai_dois(
    soak, monkeypatch, capsys, tmp_path
):
    monkeypatch.setattr(soak, "memory_snapshot", _fixed_memory(None))
    out = tmp_path / "run"
    code, stdout = _run(
        soak,
        monkeypatch,
        capsys,
        out,
        "--frames",
        "100",
        "--sample-every",
        "100",
        "--max-rss-mib",
        "10",
    )

    summary = _summary(out)
    assert code == 2
    assert summary["status"] == "unverified_budget"
    assert summary["unverified"] == ["rss_budget"]
    assert summary["exceeded"] == []
    assert stdout.startswith("unverified_budget: ")


def test_rss_indisponivel_sem_orcamento_nao_e_problema(soak, monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(soak, "memory_snapshot", _fixed_memory(None))
    out = tmp_path / "run"
    code, _ = _run(soak, monkeypatch, capsys, out, "--frames", "100", "--sample-every", "100")

    assert code == 0
    assert _summary(out)["unverified"] == []


def test_nao_verificado_tem_precedencia_sobre_excedido_e_nunca_vira_sucesso(
    soak, monkeypatch, capsys, tmp_path
):
    monkeypatch.setattr(soak, "memory_snapshot", _fixed_memory(None))
    out = tmp_path / "run"
    code, _ = _run(
        soak,
        monkeypatch,
        capsys,
        out,
        "--frames",
        "300",
        "--sample-every",
        "100",
        "--max-identities",
        "1",
        "--max-rss-mib",
        "10",
    )

    summary = _summary(out)
    assert code == 2
    assert summary["status"] == "unverified_budget"
    assert "history_identities" in summary["exceeded"]


def test_feed_maximo_acima_do_orcamento_excede(soak, monkeypatch, capsys, tmp_path):
    out = tmp_path / "run"
    code, _ = _run(
        soak,
        monkeypatch,
        capsys,
        out,
        "--frames",
        "100",
        "--sample-every",
        "100",
        "--max-feed-ms",
        "0.000001",
    )

    summary = _summary(out)
    assert code == 2
    assert summary["status"] == "budget_exceeded"
    assert summary["exceeded"] == ["feed_max_s"]
    assert summary["resource_budgets"]["feed_max_ms"] == 0.000001


def test_feed_com_folga_nao_excede(soak, monkeypatch, capsys, tmp_path):
    out = tmp_path / "run"
    code, _ = _run(
        soak,
        monkeypatch,
        capsys,
        out,
        "--frames",
        "100",
        "--sample-every",
        "100",
        "--max-feed-ms",
        "600000",
    )

    assert code == 0
    assert _summary(out)["exceeded"] == []


# --- falhas de recurso e de ciclo de vida ------------------------------------------


def _faults(**overrides):
    case = {
        "opened": 1,
        "released": 1,
        "owned_reader_alive": False,
        "journal_records": 2,
        "panel_readable": True,
    }
    return {
        "recovered": {**case, "status": {"state": "stopped"}},
        "exhausted": {**case, "status": {"state": "exhausted"}},
        "blocked": {**case, "status": {"reason": "cleanup_unconfirmed"}},
    } | overrides


@pytest.mark.parametrize(
    ("faults", "resources_ok", "faults_ok"),
    [
        pytest.param(_faults(), True, True, id="tudo-ok"),
        pytest.param(
            _faults(recovered={**_faults()["recovered"], "owned_reader_alive": True}),
            False,
            True,
            id="leitor-vivo",
        ),
        pytest.param(
            _faults(exhausted={**_faults()["exhausted"], "released": 0}),
            False,
            True,
            id="captura-nao-liberada",
        ),
        pytest.param(
            _faults(recovered={**_faults()["recovered"], "status": {"state": "running"}}),
            True,
            False,
            id="estado-recovered-errado",
        ),
        pytest.param(
            _faults(exhausted={**_faults()["exhausted"], "status": {"state": "stopped"}}),
            True,
            False,
            id="estado-exhausted-errado",
        ),
        pytest.param(
            _faults(blocked={**_faults()["blocked"], "status": {"reason": "x"}}),
            True,
            False,
            id="motivo-blocked-errado",
        ),
        pytest.param(
            _faults(blocked={**_faults()["blocked"], "journal_records": 1}),
            True,
            False,
            id="journal-curto",
        ),
        pytest.param(
            _faults(blocked={**_faults()["blocked"], "panel_readable": False}),
            True,
            False,
            id="painel-ilegivel",
        ),
    ],
)
def test_falha_de_ciclo_de_vida_vira_resource_failed(
    soak, monkeypatch, capsys, tmp_path, faults, resources_ok, faults_ok
):
    monkeypatch.setattr(soak, "lifecycle_smoke", lambda directory: faults)
    out = tmp_path / "run"
    code, stdout = _run(soak, monkeypatch, capsys, out, "--frames", "100", "--sample-every", "100")

    summary = _summary(out)
    assert summary["resources_ok"] is resources_ok
    assert summary["faults_ok"] is faults_ok
    if resources_ok and faults_ok:
        assert code == 0
        assert summary["status"] == "within_diagnostic_budgets"
    else:
        assert code == 2
        assert summary["status"] == "resource_failed"
        assert stdout.startswith("resource_failed: ")
        assert stdout.endswith(f"recursos liberados: {resources_ok}\n")


def test_falha_de_recurso_tem_precedencia_sobre_orcamento(soak, monkeypatch, capsys, tmp_path):
    bad = _faults(recovered={**_faults()["recovered"], "owned_reader_alive": True})
    monkeypatch.setattr(soak, "lifecycle_smoke", lambda directory: bad)
    monkeypatch.setattr(soak, "memory_snapshot", _fixed_memory(None))
    out = tmp_path / "run"
    code, _ = _run(
        soak,
        monkeypatch,
        capsys,
        out,
        "--frames",
        "300",
        "--sample-every",
        "100",
        "--max-identities",
        "1",
        "--max-rss-mib",
        "10",
    )

    assert code == 2
    summary = _summary(out)
    assert summary["status"] == "resource_failed"
    assert summary["exceeded"] != []
    assert summary["unverified"] == ["rss_budget"]


# --- interrupção, prazo real e argumentos ------------------------------------------


def test_ctrl_c_sai_130_sem_executar_faults(soak, monkeypatch, capsys, tmp_path):
    _interrupt_from(soak, monkeypatch, 6.0)
    called = []
    monkeypatch.setattr(soak, "lifecycle_smoke", lambda directory: called.append(directory))
    out = tmp_path / "run"
    code, stdout = _run(soak, monkeypatch, capsys, out, "--sample-every", "10")

    summary = _summary(out)
    assert code == 130
    assert called == []
    assert summary["status"] == "interrupted"
    assert summary["faults"] == {}
    assert summary["resources_ok"] is None
    assert summary["faults_ok"] is None
    assert summary["frames"]["received"] == 30
    assert stdout.startswith("interrupted: 30 frames sintéticos, ")
    assert stdout.endswith("recursos liberados: True\n")
    assert _journal_rows(out)[-1]["payload"]["reason"] == "user_stop"


def test_ctrl_c_antes_da_primeira_amostra_usa_resumo_vazio(soak, monkeypatch, capsys, tmp_path):
    _interrupt_from(soak, monkeypatch, 0.0)
    out = tmp_path / "run"
    code, stdout = _run(soak, monkeypatch, capsys, out, "--sample-every", "100")

    summary = _summary(out)
    assert code == 130
    assert summary["frames"] == {"received": 0, "processed": 0, "discarded": 0}
    assert summary["simulated_s"] == 0.0
    assert summary["last_snapshot"]["input_frames"] == 0
    assert set(summary["last_snapshot"]) == {
        "input_frames",
        "simulated_s",
        "counts",
        "frames",
        "memory",
        "timings",
    }
    assert (out / "snapshots.jsonl").read_text() == ""
    assert stdout.startswith("interrupted: 0 frames sintéticos, 0.0s simulados, ")


def test_ctrl_c_tem_precedencia_sobre_excedido(soak, monkeypatch, capsys, tmp_path):
    _interrupt_from(soak, monkeypatch, 6.0)
    out = tmp_path / "run"
    code, _ = _run(soak, monkeypatch, capsys, out, "--sample-every", "10", "--max-identities", "1")

    summary = _summary(out)
    assert code == 130
    assert summary["status"] == "interrupted"
    assert summary["exceeded"] != []


def test_prazo_real_substitui_limite_de_frames(soak, monkeypatch, capsys, tmp_path):
    out = tmp_path / "run"
    code, _ = _run(
        soak,
        monkeypatch,
        capsys,
        out,
        "--frames",
        "5",
        "--wall-seconds",
        "0.3",
        "--sample-every",
        "50",
    )

    summary = _summary(out)
    # O código de saída depende do que o prazo real acumulou; só o laço é caracterizado.
    assert code in (0, 2)
    assert summary["frames"]["received"] > 5
    assert summary["last_snapshot"]["input_frames"] == summary["frames"]["received"]
    assert summary["wall_s"] >= 0.3


def test_output_existente_e_recusado_sem_tocar_no_conteudo(soak, monkeypatch, capsys, tmp_path):
    out = tmp_path / "run"
    out.mkdir()
    (out / "antes.txt").write_text("preservado")
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--output", str(out)])

    with pytest.raises(SystemExit) as info:
        soak.main()

    assert info.value.code == 2
    assert "output já existe; resultados anteriores são preservados" in capsys.readouterr().err
    assert sorted(path.name for path in out.iterdir()) == ["antes.txt"]


@pytest.mark.parametrize(
    "args",
    [
        ["--frames", "0"],
        ["--frames", "-1"],
        ["--sample-every", "0"],
        ["--event-tail", "0"],
        ["--max-identities", "0"],
        ["--wall-seconds", "0"],
        ["--wall-seconds", "nan"],
        ["--max-rss-mib", "inf"],
        ["--max-feed-ms", "-1"],
    ],
)
def test_argumentos_invalidos_saem_dois_sem_criar_output(soak, monkeypatch, tmp_path, args):
    out = tmp_path / "run"
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--output", str(out), *args])

    with pytest.raises(SystemExit) as info:
        soak.main()

    assert info.value.code == 2
    assert not out.exists()


def test_output_e_obrigatorio(soak, monkeypatch):
    monkeypatch.setattr(sys, "argv", [str(SCRIPT)])

    with pytest.raises(SystemExit) as info:
        soak.main()

    assert info.value.code == 2
