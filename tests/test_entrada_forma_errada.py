"""JSON válido com forma errada sai como a recusa do leitor, com origem e campo na mensagem."""

import json

import pytest

from custody_watch.annotations import load_annotations
from custody_watch.events import EventLog
from tests.forma_errada import AUSENTE, rotulo, troca, vazamentos

RAIZES = [[], 1, "x", None]


def _grava(caminho, *linhas):
    caminho.write_text("".join(json.dumps(linha) + "\n" for linha in linhas), encoding="utf-8")
    return caminho


# --- anotações ----------------------------------------------------------------

ANOTACAO = {
    "session": "ensaio",
    "note": "chave extra na raiz continua aceita",
    "events": [
        {
            "kind": "bag_unattended",
            "t": 1.0,
            "t_end": 5.0,
            "truncated": False,
            "bag": 1,
            "subject": 2,
            "note": "",
        }
    ],
}


def _anotacoes(tmp_path):
    return lambda documento: load_annotations(_grava(tmp_path / "a.json", documento))


def test_anotacao_de_forma_errada_so_sai_como_valueerror(tmp_path):
    assert vazamentos(ANOTACAO, _anotacoes(tmp_path)) == []


@pytest.mark.parametrize("raiz", RAIZES)
def test_anotacao_com_raiz_errada_diz_o_arquivo(tmp_path, raiz):
    with pytest.raises(ValueError, match=r"a\.json: esperado objeto JSON"):
        _anotacoes(tmp_path)(raiz)


@pytest.mark.parametrize("sessao", [1, True, ["x"], None, ""])
def test_anotacao_exige_sessao_em_texto(tmp_path, sessao):
    with pytest.raises(ValueError, match=r"a\.json: campo 'session' obrigatório"):
        _anotacoes(tmp_path)(troca(ANOTACAO, ("session",), sessao))


@pytest.mark.parametrize(
    ("caminho", "valor", "trecho"),
    [
        (("events",), {}, "events: esperada lista"),
        (("events", 0), 1, r"events\[0\]: esperado objeto JSON"),
        (("events", 0, "kind"), AUSENTE, r"events\[0\]\.kind: campo obrigatório ausente"),
        (("events", 0, "kind"), 1, r"events\[0\]\.kind: tipo de evento desconhecido 1"),
        (("events", 0, "t"), AUSENTE, r"events\[0\]\.t: campo obrigatório ausente"),
        (("events", 0, "t"), True, r"events\[0\]\.t: esperado número finito"),
        (("events", 0, "t"), "1.0", r"events\[0\]\.t: esperado número finito"),
        (("events", 0, "t"), 10**400, r"events\[0\]\.t: esperado número finito"),
        (("events", 0, "t_end"), [1], r"events\[0\]\.t_end: esperado número finito"),
        (("events", 0, "truncated"), "false", r"events\[0\]\.truncated: esperado booleano"),
        (("events", 0, "bag"), True, r"events\[0\]\.bag: esperado inteiro ou null"),
        (("events", 0, "subject"), [1], r"events\[0\]\.subject: esperado inteiro ou null"),
        (("events", 0, "note"), 1, r"events\[0\]\.note: esperado texto"),
    ],
    ids=rotulo,
)
def test_anotacao_diz_arquivo_e_campo(tmp_path, caminho, valor, trecho):
    with pytest.raises(ValueError, match=rf"a\.json: {trecho}"):
        _anotacoes(tmp_path)(troca(ANOTACAO, caminho, valor))


def test_anotacao_so_com_os_campos_obrigatorios_continua_valida(tmp_path):
    documento = {"session": "x", "events": [{"kind": "bag_unattended", "t": 3, "t_end": None}]}

    (evento,) = _anotacoes(tmp_path)(documento)

    assert (evento.t, evento.t_end, evento.truncated) == (3.0, None, False)
    assert (evento.bag, evento.subject, evento.note) == (None, None, "")
    assert _anotacoes(tmp_path)({"session": "x"}) == []


# --- eventos em JSONL -----------------------------------------------------------

EVENTO = {
    "kind": "bag_unattended",
    "t_start": 1.0,
    "t_end": 2.0,
    "subject": 1,
    "bag": 2,
    "party": 3,
    "evidence": {"distance_m": 4.2},
}


def _eventos(tmp_path):
    """O evento sob teste fica na terceira linha: válido, linha em branco e ele."""

    def carrega(documento):
        texto = json.dumps(EVENTO) + "\n\n" + json.dumps(documento) + "\n"
        caminho = tmp_path / "e.jsonl"
        caminho.write_text(texto, encoding="utf-8")
        return EventLog.from_jsonl(caminho)

    return carrega


def test_evento_de_forma_errada_so_sai_como_valueerror(tmp_path):
    assert vazamentos(EVENTO, _eventos(tmp_path)) == []


@pytest.mark.parametrize("raiz", RAIZES)
def test_evento_com_raiz_errada_diz_arquivo_e_linha(tmp_path, raiz):
    with pytest.raises(ValueError, match=r"e\.jsonl:3: evento: esperado objeto JSON"):
        _eventos(tmp_path)(raiz)


@pytest.mark.parametrize(
    ("campo", "valor", "trecho"),
    [
        ("kind", AUSENTE, "campo obrigatório ausente"),
        ("kind", None, "tipo de evento desconhecido None"),
        ("t_start", AUSENTE, "campo obrigatório ausente"),
        ("t_start", True, "esperado número finito"),
        ("t_end", [], "esperado número finito"),
        ("t_end", 10**400, "esperado número finito"),
        ("subject", AUSENTE, "campo obrigatório ausente"),
        ("subject", "1", "esperado inteiro ou null"),
        ("bag", True, "esperado inteiro ou null"),
        ("party", 1.5, "esperado inteiro ou null"),
        ("evidence", None, "esperado objeto JSON"),
        ("evidence", [], "esperado objeto JSON"),
    ],
    ids=rotulo,
)
def test_evento_diz_arquivo_linha_e_campo(tmp_path, campo, valor, trecho):
    with pytest.raises(ValueError, match=rf"e\.jsonl:3: {campo}: {trecho}"):
        _eventos(tmp_path)(troca(EVENTO, (campo,), valor))


def test_evento_sem_evidencia_continua_valido(tmp_path):
    log = _eventos(tmp_path)(troca(EVENTO, ("evidence",), AUSENTE))

    assert [evento.evidence for evento in log] == [{"distance_m": 4.2}, {}]
