"""`soak_appearance_report.py` recusa resumo e amostra de forma errada com arquivo e campo.

Os runs aqui são sintéticos, escritos à mão com os campos que `soak_session.py` grava.
"""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from tests.forma_errada import AUSENTE, rotulo, troca, vazamentos

ROOT = Path(__file__).resolve().parents[1]


def _script():
    caminho = ROOT / "scripts" / "soak_appearance_report.py"
    spec = importlib.util.spec_from_file_location("soak_appearance_report_entrada", caminho)
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


relatorio = _script()

CONTAGENS = dict.fromkeys(relatorio.COLLECTIONS, 2) | {"events_total": 3, "appearance_samples": 4}
AMOSTRAS = [{"input_frames": quadro, "counts": dict(CONTAGENS)} for quadro in (100, 200, 300)]
RESUMO = {
    "seed": 7,
    "revision": "abc",
    "dirty": False,
    "appearance": True,
    "budgets": dict.fromkeys(relatorio.COLLECTIONS, 10),
    "collection_bytes": {
        nome: {"entries": 2, "deep_bytes": 100, "bytes_per_entry": 50.0}
        for nome in relatorio.COLLECTIONS
        if nome != "group_members"
    },
    "frames": {"received": 300},
    "terminal_archive": {"enabled": True},
    "last_snapshot": {"counts": CONTAGENS},
}


def _grava(pasta, resumo=RESUMO, amostras=AMOSTRAS):
    pasta.mkdir(exist_ok=True)
    (pasta / "summary.json").write_text(json.dumps(resumo), encoding="utf-8")
    linhas = amostras if isinstance(amostras, list) else [amostras]
    (pasta / "snapshots.jsonl").write_text(
        "".join(json.dumps(linha) + "\n" for linha in linhas), encoding="utf-8"
    )
    return pasta


def _monta(pasta):
    return relatorio.build_report(
        dict.fromkeys(relatorio.CASES, pasta), command="x", generated_utc="2026-12-25T00:00:00"
    )


def test_run_valido_mantem_os_valores(tmp_path):
    caso = _monta(_grava(tmp_path))["cases"]["com_aparencia_com_arquivo"]

    assert (caso["input_frames"], caso["events_total"]) == (300, 3)
    assert caso["appearance_samples_final"] == 4
    assert caso["collections"]["groups"] == {
        "final": 2,
        "budget": 10,
        "within_budget": True,
        "growth_per_1000_frames": pytest.approx(0.0, abs=1e-9),
        "growth_per_1000_frames_second_half": pytest.approx(0.0, abs=1e-9),
        "deep_bytes": 100,
        "bytes_per_entry": 50.0,
        "bytes_note": None,
    }
    assert caso["collections"]["group_members"]["deep_bytes"] is None


def test_colecao_vazia_no_fim_tem_bytes_por_entrada_nulo(tmp_path):
    resumo = troca(RESUMO, ("collection_bytes", "missing", "bytes_per_entry"), None)

    colecoes = _monta(_grava(tmp_path, resumo))["cases"]["com_aparencia_com_arquivo"]["collections"]

    assert colecoes["missing"]["bytes_per_entry"] is None


@pytest.mark.parametrize(
    ("gravado", "lido"), [(True, True), (False, False), (AUSENTE, False)], ids=rotulo
)
def test_aparencia_do_run_vai_para_o_caso(tmp_path, gravado, lido):
    """Resumo anterior a `--appearance` não tem o campo e conta como run sem aparência."""
    caso = _monta(_grava(tmp_path, troca(RESUMO, ("appearance",), gravado)))["cases"][
        "com_aparencia_com_arquivo"
    ]

    assert caso["appearance"] is lido


def test_resumo_de_forma_errada_so_sai_como_valueerror(tmp_path):
    assert vazamentos(RESUMO, lambda novo: _monta(_grava(tmp_path, resumo=novo))) == []


def test_amostra_de_forma_errada_so_sai_como_valueerror(tmp_path):
    assert vazamentos(AMOSTRAS, lambda novo: _monta(_grava(tmp_path, amostras=novo))) == []


@pytest.mark.parametrize(
    ("caminho", "valor", "trecho"),
    [
        ((), [], "esperado objeto JSON"),
        (("seed",), AUSENTE, "seed: campo obrigatório ausente"),
        (("budgets", "groups"), "x", "budgets.groups: esperado inteiro"),
        (("collection_bytes", "missing"), AUSENTE, "collection_bytes.missing: campo obrigatório"),
        (
            ("collection_bytes", "groups", "deep_bytes"),
            None,
            "collection_bytes.groups.deep_bytes: esperado inteiro",
        ),
        (
            ("collection_bytes", "groups", "bytes_per_entry"),
            "50.0",
            "collection_bytes.groups.bytes_per_entry: esperado número finito",
        ),
        (
            ("collection_bytes", "groups", "bytes_per_entry"),
            float("nan"),
            "collection_bytes.groups.bytes_per_entry: esperado número finito",
        ),
        (
            ("collection_bytes", "groups", "bytes_per_entry"),
            AUSENTE,
            "collection_bytes.groups.bytes_per_entry: campo obrigatório ausente",
        ),
        (("appearance",), "sim", "appearance: esperado booleano"),
        (("appearance",), None, "appearance: esperado booleano"),
        (("last_snapshot", "counts"), [1], "last_snapshot.counts: esperado objeto JSON"),
        (("terminal_archive", "enabled"), 1, "terminal_archive.enabled: esperado booleano"),
    ],
    ids=rotulo,
)
def test_resumo_diz_arquivo_e_campo(tmp_path, caminho, valor, trecho):
    _grava(tmp_path, resumo=troca(RESUMO, caminho, valor))

    with pytest.raises(ValueError) as erro:
        _monta(tmp_path)

    assert str(erro.value).startswith(f"{tmp_path / 'summary.json'}: {trecho}")


@pytest.mark.parametrize(
    ("caminho", "valor", "trecho"),
    [
        ((1,), 1, "esperado objeto JSON"),
        ((1, "input_frames"), "100", "input_frames: esperado inteiro"),
        ((1, "counts", "missing"), AUSENTE, "counts.missing: campo obrigatório ausente"),
        ((1, "counts", "missing"), True, "counts.missing: esperado inteiro"),
    ],
    ids=rotulo,
)
def test_amostra_diz_arquivo_linha_e_campo(tmp_path, caminho, valor, trecho):
    _grava(tmp_path, amostras=troca(AMOSTRAS, caminho, valor))

    with pytest.raises(ValueError) as erro:
        _monta(tmp_path)

    assert str(erro.value).startswith(f"{tmp_path / 'snapshots.jsonl'}:2: {trecho}")


def test_run_sem_amostra_diz_o_arquivo(tmp_path):
    _grava(tmp_path, amostras=[])

    with pytest.raises(ValueError, match=r"snapshots\.jsonl: nenhuma amostra"):
        _monta(tmp_path)


@pytest.mark.parametrize("arquivo", ["summary.json", "snapshots.jsonl"])
@pytest.mark.parametrize(
    ("texto", "trecho"),
    [("[" * 200_000, "JSON aninhado demais"), ('{"a": ', "Expecting value")],
    ids=["aninhado", "cortado"],
)
def test_json_ilegivel_diz_o_arquivo(tmp_path, arquivo, texto, trecho):
    (_grava(tmp_path) / arquivo).write_text(texto, encoding="utf-8")

    with pytest.raises(ValueError) as erro:
        _monta(tmp_path)

    assert str(erro.value).startswith(str(tmp_path / arquivo))
    assert trecho in str(erro.value)


def test_script_sai_com_mensagem_e_nao_grava_relatorio(tmp_path, monkeypatch):
    pasta = _grava(tmp_path / "run", resumo=[])
    monkeypatch.setattr(relatorio, "ROOT", tmp_path)
    (tmp_path / "validation").mkdir()
    saida = tmp_path / "validation" / "relatorio.json"
    casos = [parte for nome in relatorio.CASES for parte in (f"--{nome.replace('_', '-')}", pasta)]
    monkeypatch.setattr(
        sys, "argv", ["relatorio", *map(str, casos), "--output", str(saida), "--command", "x"]
    )

    with pytest.raises(SystemExit) as saiu:
        relatorio.main()

    assert str(saiu.value).startswith("Relatório recusado: ")
    assert "summary.json: esperado objeto JSON" in str(saiu.value)
    assert not saida.exists()
