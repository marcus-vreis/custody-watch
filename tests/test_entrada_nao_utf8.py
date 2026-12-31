"""Arquivo que não é UTF-8 é entrada inválida: `ValueError` com o arquivo e a linha.

`UnicodeDecodeError` é `ValueError`, mas a mensagem dele não diz de que arquivo veio.
"""

import json

import pytest

from custody_watch import cli
from custody_watch.annotations import load_annotations
from custody_watch.calibration import load_calibration
from custody_watch.camera_registry import load_camera_registry
from custody_watch.config import load_config
from custody_watch.events import EventLog
from custody_watch.ground_contacts import load_ground_contacts
from custody_watch.public_multicamera import (
    _load_nvidia,
    build_sample,
    read_nvidia_prefix,
    read_wildtrack_frame,
)
from custody_watch.recorded_predictions import load_recording
from tests.recorded_fixture import make_recording, reference, write_json
from tests.test_entrada_forma_errada import CAMERAS_NVIDIA, SENSORES
from tests.test_public_multicamera import _wildtrack_fixture
from tests.test_soak_relatorio_entrada import _grava as grava_soak
from tests.test_soak_relatorio_entrada import _monta as monta_soak

# "é" em Latin-1, na segunda linha: o primeiro LF fica antes do byte inválido.
LATIN1 = '\n{"camera": "saída é aqui"}\n'.encode("latin-1")


def _recusa(carrega, caminho, linha=2):
    with pytest.raises(ValueError) as erro:
        carrega()

    assert str(erro.value) == f"{caminho}:{linha}: não é UTF-8"


@pytest.mark.parametrize(
    "carrega",
    [
        load_config,
        load_calibration,
        load_camera_registry,
        lambda caminho: load_ground_contacts(caminho, None),
        load_annotations,
        load_recording,
        read_wildtrack_frame,
        lambda caminho: read_nvidia_prefix(caminho, [0]),
        EventLog.from_jsonl,
    ],
    ids=[
        "config",
        "calibracao",
        "cadastro",
        "contatos",
        "anotacoes",
        "manifesto",
        "wildtrack",
        "nvidia",
        "eventos",
    ],
)
def test_leitor_diz_arquivo_e_linha_do_que_nao_e_utf8(tmp_path, carrega):
    caminho = tmp_path.resolve() / "latin1.json"
    caminho.write_bytes(LATIN1)

    _recusa(lambda: carrega(caminho), caminho)


def test_utf16_do_powershell_e_recusado_na_primeira_linha(tmp_path):
    caminho = tmp_path / "eventos.jsonl"
    caminho.write_text("{}\n", encoding="utf-16")

    _recusa(lambda: EventLog.from_jsonl(caminho), caminho, linha=1)


@pytest.mark.parametrize("chave", ["annotations", "config", "predictions"])
def test_arquivo_da_gravacao_que_nao_e_utf8_diz_o_arquivo(tmp_path, chave):
    manifesto = make_recording(tmp_path.resolve())
    dados = json.loads(manifesto.read_text(encoding="utf-8"))
    caminho = manifesto.parent / dados[chave]["path"]
    caminho.write_bytes(LATIN1)
    dados[chave] |= reference(caminho)
    write_json(manifesto, dados)

    _recusa(lambda: load_recording(manifesto), caminho)


def test_calibracao_da_gravacao_que_nao_e_utf8_diz_o_arquivo(tmp_path):
    manifesto = make_recording(tmp_path.resolve())
    dados = json.loads(manifesto.read_text(encoding="utf-8"))
    caminho = manifesto.parent / "calibration.json"
    caminho.write_bytes(LATIN1)
    dados["geometry"] = {"kind": "calibration", "file": reference(caminho)}
    write_json(manifesto, dados)

    _recusa(lambda: load_recording(manifesto), caminho)


@pytest.mark.parametrize("fim", [b"\n", b"\r\n", b"\r"], ids=["lf", "crlf", "cr"])
def test_linha_do_que_nao_e_utf8_e_a_mesma_da_recusa_de_conteudo(tmp_path, fim):
    """O modo texto termina linha em LF, CRLF e CR; a contagem do byte inválido segue a dele."""
    caminho = tmp_path / "eventos.jsonl"

    caminho.write_bytes(fim * 2 + b"lixo" + fim)
    with pytest.raises(ValueError) as conteudo:
        EventLog.from_jsonl(caminho)
    assert str(conteudo.value).startswith(f"{caminho}:3: ")

    caminho.write_bytes(fim * 2 + b"\xe9" + fim)
    _recusa(lambda: EventLog.from_jsonl(caminho), caminho, linha=3)


@pytest.mark.parametrize("fim", [b"\n", b"\r\n", b"\r"], ids=["lf", "crlf", "cr"])
@pytest.mark.parametrize(
    "carrega",
    [load_camera_registry, lambda caminho: load_ground_contacts(caminho, None), load_config],
    ids=["cadastro", "contatos", "config"],
)
def test_linha_do_json_malformado_e_a_do_que_nao_e_utf8(tmp_path, carrega, fim):
    """Vale igual para quem lê os bytes, por causa do hash, e para quem lê o texto."""
    caminho = tmp_path.resolve() / "entrada.json"

    caminho.write_bytes(b"{" + fim * 2 + b"lixo}")
    with pytest.raises(json.JSONDecodeError) as malformado:
        carrega(caminho)
    assert malformado.value.lineno == 3

    caminho.write_bytes(b"{" + fim * 2 + b"\xe9}")
    _recusa(lambda: carrega(caminho), caminho, linha=3)


def test_prefixo_nvidia_cortado_no_meio_de_um_caractere_e_lido(tmp_path):
    inteiro = '{"0": [], "1": [{"nota": "saída"}], "2": [{"nota": "€'.encode()
    caminho = tmp_path / "ground_truth.prefix.json.part"

    for corte in (0, 1, 2):  # "€" ocupa três bytes
        caminho.write_bytes(inteiro[: len(inteiro) - corte])
        assert read_nvidia_prefix(caminho, [0, 1]) == {"0": [], "1": [{"nota": "saída"}]}
        with pytest.raises(ValueError, match="incompleto"):
            read_nvidia_prefix(caminho, [0, 2])


def test_prefixo_nvidia_com_byte_invalido_antes_do_corte_continua_recusado(tmp_path):
    caminho = tmp_path / "ground_truth.prefix.json.part"
    caminho.write_bytes(b'{"0": [],\n"1": ["\xe9"], "2": ["\xe2\x82')

    _recusa(lambda: read_nvidia_prefix(caminho, [0]), caminho)


def test_arquivo_inteiro_cortado_no_meio_de_um_caractere_continua_recusado(tmp_path):
    """Só o prefixo é cortado por natureza; nos demais leitores o corte é arquivo estragado."""
    caminho = tmp_path / "config.json"
    caminho.write_bytes(b"{}\n\xe2\x82")

    _recusa(lambda: load_config(caminho), caminho)


def test_predicao_diz_a_linha_mesmo_longe_do_inicio_do_arquivo(tmp_path):
    """A leitura é por blocos: a posição que o decodificador informa é a do bloco."""
    manifesto = make_recording(tmp_path.resolve())
    dados = json.loads(manifesto.read_text(encoding="utf-8"))
    caminho = manifesto.parent / dados["predictions"]["path"]
    linhas = caminho.read_bytes().splitlines(keepends=True)
    linhas[1] = linhas[1].rstrip(b"\n") + b" " * 100_000 + b"\n"
    linhas[40] = b"\xe9\n"
    caminho.write_bytes(b"".join(linhas))
    dados["predictions"] |= reference(caminho)
    write_json(manifesto, dados)

    _recusa(lambda: load_recording(manifesto), caminho, linha=41)


@pytest.mark.parametrize(
    "arquivo", ["calibration.json", "ground_truth.json", "ground_truth.prefix.json.part"]
)
def test_importacao_nvidia_que_nao_e_utf8_diz_o_arquivo(tmp_path, arquivo):
    write_json(tmp_path / "calibration.json", SENSORES)
    caminho = tmp_path / arquivo
    caminho.write_bytes(LATIN1)

    _recusa(lambda: _load_nvidia(tmp_path, [0, 3], CAMERAS_NVIDIA, set()), caminho)


def test_importacao_wildtrack_que_nao_e_utf8_diz_o_arquivo(tmp_path):
    origem = tmp_path / "source"
    _wildtrack_fixture(origem)
    caminho = origem / "annotations_positions" / "00000005.json"
    caminho.write_bytes(LATIN1)

    _recusa(
        lambda: build_sample(
            "wildtrack", origem, tmp_path / "saida", [0, 5], ["C1", "C2"], code_revision="teste"
        ),
        caminho,
    )


@pytest.mark.parametrize("arquivo", ["summary.json", "snapshots.jsonl"])
def test_relatorio_do_soak_diz_o_arquivo(tmp_path, arquivo):
    caminho = grava_soak(tmp_path) / arquivo
    caminho.write_bytes(b"\n\xe9\n")

    _recusa(lambda: monta_soak(tmp_path), caminho)


@pytest.mark.parametrize("opcao", ["--config", "--calibration"])
def test_watch_sai_como_mensagem_com_o_arquivo(tmp_path, capsys, opcao):
    video = tmp_path / "cena.mp4"
    video.write_bytes(b"")
    caminho = tmp_path / "latin1.json"
    caminho.write_bytes(LATIN1)
    escala = [] if opcao == "--calibration" else ["--metres-per-pixel", "0.01"]

    assert cli.main(["watch", str(video), *escala, opcao, str(caminho)]) == 1

    saida = capsys.readouterr()
    assert "latin1.json:2: não é UTF-8" in saida.err
    assert saida.out == ""
