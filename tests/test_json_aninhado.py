"""JSON aninhado demais é entrada inválida: `ValueError` com a causa, nunca `RecursionError`."""

import pytest

from custody_watch import cli
from custody_watch.annotations import load_annotations
from custody_watch.calibration import load_calibration
from custody_watch.camera_registry import load_camera_registry
from custody_watch.config import load_config
from custody_watch.ground_contacts import load_ground_contacts
from custody_watch.public_multicamera import build_sample, read_nvidia_prefix
from custody_watch.recorded_predictions import load_recording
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
    ],
    ids=["config", "calibracao", "cadastro", "contatos", "anotacoes", "manifesto"],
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
