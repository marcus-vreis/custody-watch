"""`validation/measure_contact_cases.py`: fonte externa inválida sai como mensagem."""

import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "validation" / "measure_contact_cases.py"


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("measure_contact_cases", SCRIPT)
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


def _wildtrack(raiz, texto):
    caminho = raiz / "annotations_positions" / "00000025.json"
    caminho.parent.mkdir()
    caminho.write_text(texto, encoding="utf-8")
    return raiz


@pytest.mark.parametrize(
    ("texto", "trecho"),
    [
        ("{}", "esperada lista"),
        ("[1]", r"pessoa\[0\]: esperado objeto JSON"),
        ('[{"personID": 7}]', r"pessoa\[0\]: views: campo obrigatório ausente"),
        ("[" * 200_000, "JSON aninhado demais"),
    ],
    ids=["raiz-objeto", "pessoa-numero", "sem-vistas", "aninhado"],
)
def test_anotacao_wildtrack_invalida_diz_o_arquivo(tmp_path, script, texto, trecho):
    fonte = _wildtrack(tmp_path, texto)

    with pytest.raises(ValueError, match=rf"00000025\.json: {trecho}"):
        script.reference_people("wildtrack", fonte, "C1", 25)


def test_anotacao_nvidia_invalida_diz_o_arquivo(tmp_path, script):
    (tmp_path / "ground_truth.prefix.json.part").write_text('{"75": [1]}', encoding="utf-8")

    with pytest.raises(ValueError, match=r"json\.part: objeto\[0\]: esperado objeto JSON"):
        script.reference_people("nvidia", tmp_path, "Camera_0019", 75)


def test_anotacao_valida_devolve_as_posicoes(tmp_path, script):
    vista = {"viewNum": 0, "xmin": 10, "ymin": 20, "xmax": 30, "ymax": 40}
    pessoa = {"personID": 7, "positionID": 128 + 368 * 480, "views": [vista]}

    caminho, posicoes = script.reference_people(
        "wildtrack", _wildtrack(tmp_path, json.dumps([pessoa])), "C1", 25
    )

    assert caminho.name == "00000025.json"
    assert posicoes == {7: pytest.approx([0.2, 0.2])}


def test_pessoa_do_contato_ausente_do_gabarito_diz_qual(script):
    linhas = [{"evidence_present": True, "local_track_id": 9}]

    with pytest.raises(ValueError, match=r"00000025\.json: pessoa 9 ausente do quadro"):
        script.compare_contacts(linhas, {7: [0.2, 0.2]}, Path("00000025.json"), 25)


def test_entrada_invalida_sai_como_mensagem(tmp_path, capsys, script):
    cadastro = tmp_path / "registry.json"
    cadastro.write_text("[]", encoding="utf-8")
    opcoes = [
        f"--{base}-{papel}={cadastro if papel == 'registry' else tmp_path}"
        for base in ("nvidia", "wildtrack")
        for papel in ("registry", "source")
    ]

    assert script.main([*opcoes, f"--output={tmp_path / 'saida.json'}"]) == 1

    saida = capsys.readouterr()
    assert saida.err.startswith(
        f"Medição recusada: {cadastro.resolve()}: camera_registry: esperado objeto"
    )
    assert saida.out == ""
    assert not (tmp_path / "saida.json").exists()
