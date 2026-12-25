"""JSON válido com forma errada sai como a recusa do leitor, com origem e campo na mensagem."""

import json

import pytest

from custody_watch.annotations import load_annotations
from custody_watch.calibration import load_calibration
from custody_watch.events import EventLog
from custody_watch.recorded_predictions import load_recording
from custody_watch.reid import SIGNATURE_SIZE
from tests.forma_errada import AUSENTE, rotulo, troca, vazamentos
from tests.recorded_fixture import make_recording, reference, write_json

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


# --- calibração -------------------------------------------------------------------

CALIBRACAO = {
    "camera": "cam",
    "note": "medida com trena",
    "correspondences": [
        {"pixel": [x, y], "world": [x / 100, y / 100]}
        for x, y in [(0, 0), (800, 0), (0, 600), (800, 600)]
    ],
}


@pytest.mark.parametrize("campo", ["camera", "note"])
@pytest.mark.parametrize("valor", [None, True, 1, ["x"], {"a": 1}, AUSENTE], ids=rotulo)
def test_calibracao_exige_camera_e_nota_em_texto(tmp_path, campo, valor):
    """`str(None)` passava por nome de câmera: a calibração ficava da câmera "None"."""
    caminho = _grava(tmp_path / "c.json", troca(CALIBRACAO, (campo,), valor))

    with pytest.raises(ValueError, match=rf"c\.json: campo '{campo}' obrigatório"):
        load_calibration(caminho)


# --- manifesto e predições gravadas -----------------------------------------------

QUADRO = {
    "schema_version": 1,
    "frame_index": 0,
    "t": 0.0,
    "status": "observed",
    "detections": [
        {
            "track_id": 1,
            "cls": "person",
            "bbox": [0, 0, 1, 2],
            "touches_bottom": False,
            "appearance": [0.5] * SIGNATURE_SIZE,
        }
    ],
}


ANOTACAO_DA_GRAVACAO = {"session": "synthetic-deposit", "events": ANOTACAO["events"]}


@pytest.fixture
def gravacao(tmp_path):
    """(manifesto, função que troca um arquivo referenciado e recarrega a gravação)."""
    caminho = make_recording(tmp_path / "gravacao")
    manifesto = json.loads(caminho.read_text(encoding="utf-8"))

    def carrega(novo):
        write_json(caminho, novo)
        return load_recording(caminho)

    def com_arquivo(chave, documento):
        arquivo = _grava(caminho.with_name(f"novo-{chave}"), documento)
        if chave == "geometry":
            valor = {"kind": "calibration", "file": reference(arquivo)}
        else:
            valor = manifesto[chave] | reference(arquivo)
        return carrega(manifesto | {chave: valor})

    return manifesto, carrega, com_arquivo


def test_manifesto_de_forma_errada_so_sai_como_valueerror(gravacao):
    manifesto, carrega, _ = gravacao

    assert vazamentos(manifesto, carrega) == []


@pytest.mark.parametrize(
    ("chave", "documento"),
    [
        ("annotations", ANOTACAO_DA_GRAVACAO),
        ("geometry", CALIBRACAO),
        ("config", {"party": {"min_extent_m": 2.0}}),
        ("predictions", QUADRO),
    ],
    ids=["anotacoes", "calibracao", "config", "predicoes"],
)
def test_arquivo_da_gravacao_de_forma_errada_so_sai_como_valueerror(gravacao, chave, documento):
    *_, com_arquivo = gravacao

    assert vazamentos(documento, lambda novo: com_arquivo(chave, novo)) == []


def test_inteiro_que_nao_cabe_em_float_diz_o_campo(gravacao):
    manifesto, carrega, com_arquivo = gravacao

    with pytest.raises(ValueError, match="clock.fps: esperado número finito"):
        carrega(troca(manifesto, ("clock", "fps"), 10**400))
    with pytest.raises(ValueError, match="predictions linha 1: timestamp: esperado número finito"):
        com_arquivo("predictions", troca(QUADRO, ("t",), 10**400))
