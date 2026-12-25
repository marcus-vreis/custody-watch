"""JSON válido com forma errada sai como a recusa do leitor, com origem e campo na mensagem."""

import json
import sqlite3
from contextlib import closing

import pytest

from custody_watch.annotations import load_annotations
from custody_watch.calibration import load_calibration
from custody_watch.events import EventLog
from custody_watch.journal_reader import validate_record
from custody_watch.journal_retention import _first_record
from custody_watch.public_multicamera import _load_nvidia, _load_wildtrack
from custody_watch.recorded_predictions import load_recording
from custody_watch.reid import SIGNATURE_SIZE
from custody_watch.terminal_bag_archive import TerminalBagArchive
from custody_watch.webhook_export import (
    WebhookConfigError,
    build_payload,
    iter_confirmed,
    load_cursor,
)
from tests.forma_errada import AUSENTE, rotulo, troca, vazamentos
from tests.recorded_fixture import make_recording, reference, write_json
from tests.test_public_multicamera import _wildtrack_fixture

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
    carrega = _anotacoes(tmp_path)

    with pytest.raises(ValueError, match=r"a\.json: esperado objeto JSON"):
        carrega(raiz)


@pytest.mark.parametrize("sessao", [1, True, ["x"], None, ""])
def test_anotacao_exige_sessao_em_texto(tmp_path, sessao):
    carrega = _anotacoes(tmp_path)
    trocado = troca(ANOTACAO, ("session",), sessao)

    with pytest.raises(ValueError, match=r"a\.json: campo 'session' obrigatório"):
        carrega(trocado)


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
    carrega = _anotacoes(tmp_path)
    trocado = troca(ANOTACAO, caminho, valor)

    with pytest.raises(ValueError, match=rf"a\.json: {trecho}"):
        carrega(trocado)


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
    carrega = _eventos(tmp_path)

    with pytest.raises(ValueError, match=r"e\.jsonl:3: evento: esperado objeto JSON"):
        carrega(raiz)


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
    carrega = _eventos(tmp_path)
    trocado = troca(EVENTO, (campo,), valor)

    with pytest.raises(ValueError, match=rf"e\.jsonl:3: {campo}: {trecho}"):
        carrega(trocado)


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


# --- multicâmera pública ------------------------------------------------------------

CAMERAS_NVIDIA = ["Camera_0000", "Camera_0001"]
SENSORES = {
    "sensors": [
        {
            "id": camera,
            "homography": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            "coordinates": {"x": 1, "y": 2},
            "attributes": [
                {"name": "fps", "value": "30"},
                {"name": "frameWidth", "value": "1920"},
                {"name": "frameHeight", "value": "1080"},
            ],
        }
        for camera in CAMERAS_NVIDIA
    ]
}
OBJETOS = {
    str(quadro): [
        {
            "object type": "Person",
            "object id": 7,
            "3d location": [2, 3, 1],
            "2d bounding box visible": {"Camera_0000": [10, 20, 30, 40]},
        }
    ]
    for quadro in (0, 3)
}
PESSOAS = [
    {
        "personID": 7,
        "positionID": 300,
        "views": [
            {"viewNum": 0, "xmin": 10, "ymin": 20, "xmax": 30, "ymax": 40},
            {"viewNum": 1, "xmin": -1, "ymin": -1, "xmax": -1, "ymax": -1},
        ],
    }
]


def _nvidia(tmp_path, arquivo, documento):
    _grava(tmp_path / "calibration.json", SENSORES)
    if arquivo != "ground_truth.prefix.json.part":
        _grava(tmp_path / "ground_truth.json", OBJETOS)
    _grava(tmp_path / arquivo, documento)
    return _load_nvidia(tmp_path, [0, 3], CAMERAS_NVIDIA, set())


def _wildtrack(tmp_path, documento):
    if not (tmp_path / "calibrations").is_dir():
        _wildtrack_fixture(tmp_path)
    _grava(tmp_path / "annotations_positions" / "00000000.json", documento)
    return _load_wildtrack(tmp_path, [0], ["C1", "C2"], set())


@pytest.mark.parametrize(
    ("arquivo", "documento"),
    [
        ("calibration.json", SENSORES),
        ("ground_truth.json", OBJETOS),
        ("ground_truth.prefix.json.part", OBJETOS),
    ],
)
def test_fonte_nvidia_de_forma_errada_so_sai_como_valueerror(tmp_path, arquivo, documento):
    assert vazamentos(documento, lambda novo: _nvidia(tmp_path, arquivo, novo)) == []


def test_fonte_wildtrack_de_forma_errada_so_sai_como_valueerror(tmp_path):
    assert vazamentos(PESSOAS, lambda novo: _wildtrack(tmp_path, novo)) == []


@pytest.mark.parametrize(
    ("caminho", "valor", "trecho"),
    [
        ((), [], "esperado objeto JSON"),
        (("sensors",), AUSENTE, "sensors: campo obrigatório ausente"),
        (("sensors",), {}, "sensors: esperada lista"),
        (("sensors", 1), 1, r"sensors\[1\]: esperado objeto JSON"),
        (("sensors", 0, "id"), ["x"], r"sensors\[0\]\.id: esperado texto"),
        (("sensors", 1), AUSENTE, "sensors: câmera Camera_0001 ausente"),
        (("sensors", 0, "homography"), AUSENTE, "Camera_0000: homography: campo obrigatório"),
        (("sensors", 0, "coordinates"), [1, 2], "Camera_0000: coordinates: esperado objeto"),
        (("sensors", 0, "coordinates", "y"), AUSENTE, r"coordinates\.y: campo obrigatório"),
        (("sensors", 0, "attributes", 1), 1, r"attributes\[1\]: esperado objeto JSON"),
        (("sensors", 0, "attributes", 0), AUSENTE, r"attributes\.fps: campo obrigatório"),
        (("sensors", 0, "attributes", 0, "value"), True, r"attributes\.fps: esperado número"),
        (("sensors", 0, "attributes", 1, "value"), None, r"attributes\.frameWidth: esperado n"),
    ],
    ids=rotulo,
)
def test_calibracao_nvidia_diz_arquivo_e_campo(tmp_path, caminho, valor, trecho):
    trocado = troca(SENSORES, caminho, valor)

    with pytest.raises(ValueError, match=rf"calibration\.json: .*{trecho}"):
        _nvidia(tmp_path, "calibration.json", trocado)


@pytest.mark.parametrize("arquivo", ["ground_truth.json", "ground_truth.prefix.json.part"])
@pytest.mark.parametrize(
    ("campo", "valor", "trecho"),
    [
        ("object type", AUSENTE, "object type: campo obrigatório ausente"),
        ("object id", True, "object id: esperado inteiro"),
        ("3d location", AUSENTE, "3d location: campo obrigatório ausente"),
        ("2d bounding box visible", "x", "2d bounding box visible: esperado objeto JSON"),
    ],
    ids=rotulo,
)
def test_anotacao_nvidia_diz_arquivo_quadro_e_campo(tmp_path, arquivo, campo, valor, trecho):
    documento = troca(OBJETOS, ("3", 0, campo), valor)

    with pytest.raises(ValueError, match=rf"ground_truth\..*: frame 3: objeto\[0\]: {trecho}"):
        _nvidia(tmp_path, arquivo, documento)


@pytest.mark.parametrize(
    ("caminho", "valor", "trecho"),
    [
        ((), {}, "esperada lista"),
        ((0,), 1, r"pessoa\[0\]: esperado objeto JSON"),
        ((0, "personID"), AUSENTE, r"pessoa\[0\]: personID: campo obrigatório ausente"),
        ((0, "positionID"), True, r"pessoa\[0\]: positionID: esperado inteiro"),
        ((0, "views"), {}, r"pessoa\[0\]: views: esperada lista"),
        ((0, "views", 1), None, r"pessoa\[0\]: views\[1\]: esperado objeto JSON"),
        ((0, "views", 1, "viewNum"), True, r"pessoa\[0\]: views\[1\]\.viewNum: esperado inteiro"),
        (
            (0, "views", 0, "xmax"),
            AUSENTE,
            r"pessoa\[0\]: views\[0\]\.xmax: campo obrigatório ausente",
        ),
    ],
    ids=rotulo,
)
def test_anotacao_wildtrack_diz_arquivo_e_campo(tmp_path, caminho, valor, trecho):
    trocado = troca(PESSOAS, caminho, valor)

    with pytest.raises(ValueError, match=rf"00000000\.json: {trecho}"):
        _wildtrack(tmp_path, trocado)


INTRINSECO = "intrinsic_zero/intr_CVLab1.xml"
EXTRINSECO = "extrinsic/extr_CVLab1.xml"


def _matriz_xml(dados, linhas=3, nome="camera_matrix"):
    return (
        f'<?xml version="1.0"?>\n<opencv_storage>\n<{nome} type_id="opencv-matrix">'
        f"<rows>{linhas}</rows><cols>{linhas}</cols><dt>d</dt>"
        f"<data>{dados}</data></{nome}>\n</opencv_storage>\n"
    )


def _pose_xml(rvec="<rvec>0 0 0</rvec>", tvec="<tvec>0 0 1000</tvec>"):
    return f"<opencv_storage>{rvec}{tvec}</opencv_storage>"


MATRIZ = "100. 0. 0. 0. 100. 0. 0. 0. 1."


def _camera_wildtrack(tmp_path, arquivo, texto):
    _wildtrack_fixture(tmp_path)
    (tmp_path / "calibrations" / arquivo).write_text(texto, encoding="utf-8")
    return _load_wildtrack(tmp_path, [0], ["C1", "C2"], set())


@pytest.mark.parametrize(
    ("arquivo", "texto", "trecho"),
    [
        (EXTRINSECO, "", "XML malformado"),
        (EXTRINSECO, "<opencv_storage><rvec>", "XML malformado"),
        (EXTRINSECO, '<?xml version="1.0" encoding="xpto"?><a/>', "XML malformado"),
        (EXTRINSECO, _pose_xml(rvec=""), "rvec: campo obrigatório ausente"),
        (EXTRINSECO, _pose_xml(tvec=""), "tvec: campo obrigatório ausente"),
        (EXTRINSECO, _pose_xml(rvec="<rvec/>"), "rvec: esperados três números finitos"),
        (EXTRINSECO, _pose_xml(rvec="<rvec>a 0 0</rvec>"), "rvec: esperados três números finitos"),
        (EXTRINSECO, _pose_xml(rvec="<rvec>0 0</rvec>"), "rvec: esperados três números finitos"),
        (EXTRINSECO, _pose_xml(tvec="<tvec>0 b 0</tvec>"), "tvec: esperados três números finitos"),
        (
            EXTRINSECO,
            _pose_xml(tvec="<tvec>nan 0 0</tvec>"),
            "tvec: esperados três números finitos",
        ),
        (INTRINSECO, "", "XML malformado"),
        (INTRINSECO, _matriz_xml(MATRIZ)[:120], "XML malformado"),
        (INTRINSECO, _matriz_xml(MATRIZ, nome="outra"), "camera_matrix: campo obrigatório ausente"),
        (
            INTRINSECO,
            '<?xml version="1.0"?>\n'
            "<opencv_storage><camera_matrix>5</camera_matrix></opencv_storage>",
            "camera_matrix: esperada matriz 3x3",
        ),
        (INTRINSECO, _matriz_xml("1. 0. 0. 1.", linhas=2), "camera_matrix: esperada matriz 3x3"),
        (INTRINSECO, _matriz_xml("1. 0."), "camera_matrix: esperada matriz 3x3"),
        (
            INTRINSECO,
            _matriz_xml(MATRIZ.replace("100.", "abc")),
            "camera_matrix: esperada matriz 3x3",
        ),
        (
            INTRINSECO,
            _matriz_xml(MATRIZ.replace("100.", ".Nan")),
            "camera_matrix: esperada matriz 3x3",
        ),
        (INTRINSECO, _matriz_xml("0. " * 9), "homography: matriz singular"),
    ],
    ids=[
        "extr-vazio",
        "extr-cortado",
        "extr-encoding-desconhecido",
        "sem-rvec",
        "sem-tvec",
        "rvec-vazio",
        "rvec-texto",
        "rvec-curto",
        "tvec-texto",
        "tvec-nan",
        "intr-vazio",
        "intr-cortado",
        "sem-camera_matrix",
        "matriz-escalar",
        "matriz-2x2",
        "matriz-incompleta",
        "matriz-texto",
        "matriz-nan",
        "matriz-singular",
    ],
)
def test_calibracao_wildtrack_quebrada_diz_arquivo_e_campo(tmp_path, arquivo, texto, trecho):
    with pytest.raises(ValueError) as erro:
        _camera_wildtrack(tmp_path, arquivo, texto)

    assert arquivo.rpartition("/")[2] in str(erro.value)
    assert trecho in str(erro.value)


def test_intrinseco_wildtrack_ausente_diz_o_arquivo(tmp_path):
    _wildtrack_fixture(tmp_path)
    (tmp_path / "calibrations" / INTRINSECO).unlink()

    with pytest.raises(ValueError, match=r"intr_CVLab1\.xml: arquivo ausente ou ilegível"):
        _load_wildtrack(tmp_path, [0], ["C1", "C2"], set())


# --- arquivo terminal ----------------------------------------------------------------

BAGAGEM = {
    "bag_id": 1,
    "anchor": {"x": 1.0, "y": 2.0},
    "state": "RETIRADA_DONO",
    "owner_party": 3,
    "last_seen": 9.0,
    "anchored_at": 1.0,
    "unattended_since": None,
    "apontada": False,
    "occluded_since": 4.0,
    "occlusion_candidates": [1, 2],
    "moved_since": None,
}
TERMINAIS = {
    "bagagem": (BAGAGEM, "INSERT INTO bags VALUES ('1', ?)", lambda a: a.get(1)),
    "portao": (
        {"cls": "person", "x": 1.0, "y": 2.0, "t": 3.0},
        "INSERT INTO idle_gate VALUES ('1', ?)",
        lambda a: a.idle_observation(1),
    ),
    "reid": (
        {"first_t": 1.0, "last_t": 2.0, "x": 1.0, "y": 2.0, "seq": 3},
        "INSERT INTO idle_reid VALUES ('1', ?)",
        lambda a: a.idle_reid_window(1),
    ),
    "grupo": (
        {"party_id": 1, "members": [[1, "strong"], [2, "weak"]]},
        "INSERT INTO idle_parties VALUES ('1', ?)",
        lambda a: a.idle_party_of(1),
    ),
}


def _terminal(tmp_path, insere, le):
    """Função que troca o registro 1 do arquivo pelo documento e o lê de volta."""
    arquivo = TerminalBagArchive(tmp_path / "terminal.sqlite")

    def carrega(documento):
        with closing(sqlite3.connect(arquivo.path)) as conexao, conexao:
            for tabela in ("bags", "idle_gate", "idle_reid", "idle_party_members", "idle_parties"):
                conexao.execute(f"DELETE FROM {tabela}")
            conexao.execute(insere, (json.dumps(documento),))
            if "idle_parties" in insere:
                conexao.execute("INSERT INTO idle_party_members VALUES ('1', '1')")
        return le(arquivo)

    return carrega


@pytest.mark.parametrize(("documento", "insere", "le"), TERMINAIS.values(), ids=TERMINAIS)
def test_arquivo_terminal_de_forma_errada_so_sai_como_valueerror(tmp_path, documento, insere, le):
    assert vazamentos(documento, _terminal(tmp_path, insere, le)) == []


@pytest.mark.parametrize(
    ("registro", "caminho", "valor", "trecho"),
    [
        ("bagagem", (), [], "esperado objeto JSON"),
        ("bagagem", ("anchor",), AUSENTE, "anchor: campo obrigatório ausente"),
        ("bagagem", ("anchor", "x"), True, "anchor.x: esperado número finito"),
        ("bagagem", ("anchor", "z"), 0.0, r"anchor: campos desconhecidos \['z'\]"),
        ("bagagem", ("state",), 1, "state: estado desconhecido 1"),
        ("bagagem", ("owner_party",), "3", "owner_party: esperado inteiro ou null"),
        ("bagagem", ("last_seen",), None, "last_seen: esperado número finito"),
        ("bagagem", ("apontada",), 0, "apontada: esperado booleano"),
        ("bagagem", ("occlusion_candidates", 0), None, "occlusion_candidates: esperado inteiro"),
        ("bagagem", ("cor",), "azul", r"campos desconhecidos \['cor'\]"),
        ("portao", ("cls",), 1, "cls: esperado texto"),
        ("portao", ("t",), "3", "t: esperado número finito"),
        ("reid", ("first_t",), AUSENTE, "first_t: campo obrigatório ausente"),
        ("reid", ("seq",), 1.5, "seq: esperado inteiro"),
        ("grupo", ("party_id",), True, "party_id: esperado inteiro"),
        ("grupo", ("members",), {}, "members: esperada lista"),
        ("grupo", ("members", 0), 1, r"members\[0\]: esperado par de id e vínculo"),
        ("grupo", ("members", 1, 1), "forte", r"members\[1\]: vínculo desconhecido 'forte'"),
    ],
    ids=rotulo,
)
def test_arquivo_terminal_diz_o_campo(tmp_path, registro, caminho, valor, trecho):
    documento, insere, le = TERMINAIS[registro]
    carrega = _terminal(tmp_path, insere, le)
    trocado = troca(documento, caminho, valor)

    with pytest.raises(ValueError, match=rf"^arquivo terminal: {trecho}"):
        carrega(trocado)


# --- retenção e webhook ----------------------------------------------------------------

REGISTRO = {
    "schema_version": 1,
    "session_id": "sessao",
    "segment_id": "s1",
    "sequence": 0,
    "kind": "event",
    "payload": EVENTO,
}


@pytest.mark.parametrize("sequencia", [float("inf"), None, [], True, "0", 1.5], ids=rotulo)
def test_retencao_trata_sequencia_de_forma_errada_como_nao_verificavel(tmp_path, sequencia):
    parte = _grava(tmp_path / "000001.jsonl", troca(REGISTRO, ("sequence",), sequencia))

    assert _first_record(parte) is None


def test_webhook_descarta_evidencia_que_nao_cabe_em_float():
    """O registro é válido no journal; o número gigante derrubava o exportador."""
    evidencia = {"distance_m": 10**400, "elapsed_s": 3.0, "anchor": [1.0, 10**400]}
    registro = troca(REGISTRO, ("payload", "evidence"), evidencia)
    validate_record(registro)

    assert build_payload(registro)["event"]["evidence"] == {"elapsed_s": 3.0}


CURSOR = {"version": 1, "session_id": "sessao", "part": 0, "offset": 0, "next_sequence": 0}


def test_cursor_de_forma_errada_so_sai_como_recusa(tmp_path):
    def carrega(documento):
        cursor = load_cursor(_grava(tmp_path / "cursor.json", documento), "sessao")
        return list(iter_confirmed(tmp_path, cursor, 65536))

    _grava(tmp_path / "000000.jsonl", REGISTRO)

    assert vazamentos(CURSOR, carrega, WebhookConfigError) == []


@pytest.mark.parametrize(("campo", "valor"), [("version", True), ("offset", 2**63)])
def test_cursor_recusa_versao_booleana_e_offset_que_nao_e_posicao(tmp_path, campo, valor):
    cursor = _grava(tmp_path / "cursor.json", CURSOR | {campo: valor})

    with pytest.raises(WebhookConfigError, match="cursor recusado"):
        load_cursor(cursor, "sessao")
