"""`carrega_json`: a recusa diz a origem sem trocar o tipo que os chamadores esperam."""

import json

import pytest

from custody_watch.annotations import load_annotations
from custody_watch.calibration import load_calibration
from custody_watch.camera_registry import load_camera_registry
from custody_watch.events import EventLog
from custody_watch.ground_contacts import load_ground_contacts
from custody_watch.json_entrada import carrega_json
from custody_watch.public_multicamera import read_wildtrack_frame
from custody_watch.recorded_predictions import load_recording


def test_json_malformado_diz_a_origem_e_continua_jsondecodeerror():
    texto = '{"a": 1,\n "b": }'
    with pytest.raises(json.JSONDecodeError) as original:
        json.loads(texto)

    with pytest.raises(json.JSONDecodeError) as erro:
        carrega_json(texto, "dados.json")

    assert str(erro.value) == f"dados.json: {original.value}"
    assert (erro.value.doc, erro.value.pos) == (texto, original.value.pos)
    assert (erro.value.lineno, erro.value.colno) == (2, 7)


@pytest.mark.parametrize(
    ("texto", "mensagem"),
    [("{", "Expecting property name enclosed in double quotes"), ("[" * 200_000, "JSON aninhado")],
    ids=["cortado", "aninhado"],
)
def test_sem_origem_a_mensagem_sai_sem_prefixo(texto, mensagem):
    with pytest.raises(ValueError) as erro:
        carrega_json(texto, None)

    assert str(erro.value).startswith(mensagem)


def _recusa_do_gancho(_pares):
    raise ValueError("chave duplicada")


@pytest.mark.parametrize(
    ("texto", "opcoes"),
    [('{"a": ' + "1" * 5000 + "}", {}), ("{}", {"object_pairs_hook": _recusa_do_gancho})],
    ids=["inteiro-longo", "gancho"],
)
def test_recusa_de_quem_monta_o_valor_diz_a_origem(texto, opcoes):
    """Inteiro acima do limite de dígitos do Python e gancho do chamador saem como `ValueError`."""
    with pytest.raises(ValueError) as original:
        json.loads(texto, **opcoes)

    with pytest.raises(ValueError) as erro:
        carrega_json(texto, "dados.json", **opcoes)
    assert type(erro.value) is type(original.value) is ValueError
    assert str(erro.value) == f"dados.json: {original.value}"

    with pytest.raises(ValueError) as sem_origem:
        carrega_json(texto, None, **opcoes)
    assert str(sem_origem.value) == str(original.value)


@pytest.mark.parametrize(
    "carrega",
    [load_camera_registry, lambda caminho: load_ground_contacts(caminho, None), load_recording],
    ids=["cadastro", "contatos", "manifesto"],
)
def test_chave_duplicada_diz_o_arquivo(tmp_path, carrega):
    caminho = tmp_path.resolve() / "repetido.json"
    caminho.write_text('{"a": 1, "a": 2}', encoding="utf-8")

    with pytest.raises(ValueError) as erro:
        carrega(caminho)

    assert str(erro.value) == f"{caminho}: JSON: chave duplicada 'a'"


@pytest.mark.parametrize(
    "carrega",
    [
        load_calibration,
        load_camera_registry,
        lambda caminho: load_ground_contacts(caminho, None),
        load_annotations,
        load_recording,
        read_wildtrack_frame,
        EventLog.from_jsonl,
    ],
    ids=["calibracao", "cadastro", "contatos", "anotacoes", "manifesto", "wildtrack", "eventos"],
)
def test_leitor_diz_o_arquivo_do_json_malformado(tmp_path, carrega):
    caminho = tmp_path / "cortado.json"
    caminho.write_text('{"a": ', encoding="utf-8")

    with pytest.raises(json.JSONDecodeError, match=r"cortado\.json.*: Expecting value: line 1"):
        carrega(caminho)
