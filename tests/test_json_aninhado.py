"""JSON aninhado demais é entrada inválida: `ValueError` com a causa, nunca `RecursionError`."""

import json
import sqlite3

import pytest

from custody_watch import cli
from custody_watch.annotations import load_annotations
from custody_watch.calibration import load_calibration
from custody_watch.camera_registry import load_camera_registry
from custody_watch.config import load_config
from custody_watch.event_journal import JournalWriter
from custody_watch.events import EventLog
from custody_watch.ground_contacts import load_ground_contacts
from custody_watch.journal_retention import _first_record
from custody_watch.public_multicamera import build_sample, read_nvidia_prefix
from custody_watch.recorded_predictions import load_recording
from custody_watch.terminal_bag_archive import TerminalBagArchive
from custody_watch.webhook_export import (
    MAX_CURSOR_BYTES,
    SECRET_ENV,
    WebhookConfigError,
    load_cursor,
)
from tests.test_public_multicamera import _wildtrack_fixture

FUNDO = "[" * 200_000


def _arquivo(tmp_path, conteudo=FUNDO, nome="fundo.json"):
    caminho = tmp_path / nome
    caminho.write_text(conteudo, encoding="utf-8")
    return caminho


@pytest.mark.parametrize(
    "carrega",
    [
        load_config,
        load_calibration,
        load_camera_registry,
        lambda caminho: load_ground_contacts(caminho, None),
        load_annotations,
        load_recording,
        EventLog.from_jsonl,
    ],
    ids=["config", "calibracao", "cadastro", "contatos", "anotacoes", "manifesto", "eventos"],
)
def test_leitor_recusa_json_aninhado_demais(tmp_path, carrega):
    caminho = _arquivo(tmp_path)

    with pytest.raises(ValueError, match=r"fundo\.json.*JSON aninhado demais"):
        carrega(caminho)


@pytest.mark.parametrize("opcao", ["--config", "--calibration"])
def test_watch_sai_como_mensagem(tmp_path, capsys, opcao):
    video = tmp_path / "cena.mp4"
    video.write_bytes(b"")
    escala = [] if opcao == "--calibration" else ["--metres-per-pixel", "0.01"]

    assert cli.main(["watch", str(video), *escala, opcao, str(_arquivo(tmp_path))]) == 1

    saida = capsys.readouterr()
    assert "JSON aninhado demais" in saida.err
    assert saida.out == ""


def test_prefixo_nvidia_recusa_json_aninhado_demais(tmp_path):
    caminho = _arquivo(tmp_path, '{"0": ' + FUNDO, "ground_truth.prefix.json.part")

    with pytest.raises(ValueError, match="JSON aninhado demais"):
        read_nvidia_prefix(caminho, [0, 1])


def test_prefixo_nvidia_aninhado_demais_diz_o_arquivo_uma_vez(tmp_path, monkeypatch):
    """Provocado: a profundidade que estoura a recursão do `json` varia com a plataforma."""

    def estoura(*_args):
        raise RecursionError

    caminho = _arquivo(tmp_path, '{"0": []}', "ground_truth.prefix.json.part")
    monkeypatch.setattr(json.JSONDecoder, "raw_decode", estoura)

    with pytest.raises(ValueError) as erro:
        read_nvidia_prefix(caminho, [0])

    assert str(erro.value) == f"{caminho}: JSON aninhado demais"


@pytest.mark.parametrize(
    ("dataset", "arquivo"),
    [
        ("nvidia", "calibration.json"),
        ("wildtrack", "annotations_positions/00000000.json"),
    ],
)
def test_importacao_recusa_json_aninhado_demais(tmp_path, dataset, arquivo):
    origem = tmp_path / "source"
    _wildtrack_fixture(origem)
    (origem / arquivo).write_text(FUNDO, encoding="utf-8")

    with pytest.raises(ValueError, match="JSON aninhado demais"):
        build_sample(
            dataset, origem, tmp_path / "saida", [0, 5], ["C1", "C2"], code_revision="teste"
        )


@pytest.mark.parametrize(
    ("insere", "le"),
    [
        ("INSERT INTO bags VALUES ('1', ?)", lambda arquivo: arquivo.get(1)),
        ("INSERT INTO idle_gate VALUES ('1', ?)", lambda arquivo: arquivo.idle_observation(1)),
        ("INSERT INTO idle_reid VALUES ('1', ?)", lambda arquivo: arquivo.idle_reid_window(1)),
        ("INSERT INTO idle_parties VALUES ('1', ?)", lambda arquivo: arquivo.idle_party_of(1)),
    ],
    ids=["bagagem", "portao", "reid", "grupo"],
)
def test_arquivo_terminal_recusa_json_aninhado_demais(tmp_path, insere, le):
    arquivo = TerminalBagArchive(tmp_path / "terminal.sqlite")
    conexao = sqlite3.connect(arquivo.path)
    try:
        with conexao:
            conexao.execute(insere, (FUNDO,))
            if "idle_parties" in insere:
                conexao.execute("INSERT INTO idle_party_members VALUES ('1', '1')")
    finally:
        conexao.close()

    with pytest.raises(ValueError, match="arquivo terminal: JSON aninhado demais"):
        le(arquivo)


def test_retencao_trata_primeiro_registro_aninhado_como_nao_verificavel(tmp_path):
    parte = tmp_path / "000001.jsonl"
    parte.write_bytes(FUNDO.encode() + b"\n")

    assert _first_record(parte) is None


def test_cursor_do_webhook_recusa_json_aninhado_que_cabe_no_teto(tmp_path):
    cursor = _arquivo(tmp_path, "[" * MAX_CURSOR_BYTES, "cursor.json")

    with pytest.raises(WebhookConfigError, match="cursor recusado"):
        load_cursor(cursor, "sessao")


def test_webhook_sai_como_mensagem(tmp_path, capsys, monkeypatch):
    JournalWriter(tmp_path, session_id="sessao").close()
    _arquivo(tmp_path, "[" * MAX_CURSOR_BYTES, "cursor.json")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(SECRET_ENV, "s" * 64)

    argumentos = ["--url", "http://127.0.0.1:9/", "--cursor", "cursor.json", "--once"]
    assert cli.main(["webhook", "sessao", *argumentos]) == 2

    saida = capsys.readouterr()
    assert saida.err.startswith("export_webhook: cursor recusado")
    assert saida.out == ""


@pytest.mark.parametrize("opcao", ["--config", "--calibration"])
def test_serve_sai_como_mensagem(tmp_path, capsys, opcao):
    escala = [] if opcao == "--calibration" else ["--metres-per-pixel", "0.01"]

    assert cli.main(["serve", "cena.mp4", *escala, opcao, str(_arquivo(tmp_path))]) == 1

    assert "JSON aninhado demais" in capsys.readouterr().err


@pytest.mark.parametrize("comando", ["lab", "replay", "evaluate"])
def test_comando_de_manifesto_sai_como_mensagem(tmp_path, capsys, monkeypatch, comando):
    monkeypatch.chdir(tmp_path)
    saida = [] if comando == "lab" else ["--output", "saida"]

    assert cli.main([comando, str(_arquivo(tmp_path)), *saida]) == 1

    assert "JSON aninhado demais" in capsys.readouterr().err
