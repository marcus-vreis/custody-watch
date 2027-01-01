"""Caracterização de load_recording e _frames antes da decomposição (#83).

Travam mensagens exatas e a ordem das validações: cada entrada recusada precisa
falhar com o mesmo texto, na mesma etapa, antes e depois da refatoração.
"""

import hashlib
import json

import numpy as np
import pytest

from custody_watch import recorded_predictions
from custody_watch.calibration import Calibration, load_calibration
from custody_watch.ground_plane import GroundPlane
from custody_watch.recorded_predictions import RecordedFrame, load_recording
from custody_watch.reid import SIGNATURE_SIZE
from custody_watch.tracking import TrackedDetection
from tests.recorded_fixture import make_recording, reference, rewrite_cache, write_json

HASH = "0" * 64


def _manifest(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _load_error(path) -> ValueError:
    with pytest.raises(ValueError) as info:
        load_recording(path)
    return info.value


def _origin(root, name="manifest.json") -> str:
    """O arquivo que abre a recusa de conteúdo."""
    return str(root.resolve() / name)


def _predictions(root) -> str:
    return f"{_origin(root, 'predictions.jsonl')}: predictions"


def _rows(root):
    lines = (root / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def _rewrite_referenced(root, manifest, field, name, text):
    """Reescreve um arquivo referenciado e atualiza o hash para passar na integridade."""
    target = root / name
    target.write_text(text, encoding="utf-8", newline="\n")
    manifest[field].update(reference(target))


def _bad_config(root, manifest):
    _rewrite_referenced(root, manifest, "config", "config.json", '{"a": 1, "a": 2}\n')


def _bad_annotations(root, manifest):
    _rewrite_referenced(
        root, manifest, "annotations", "annotations.json", '{"session": "outra", "events": []}\n'
    )


def _bad_frames(root, manifest):
    rows = _rows(root)
    rows[1]["status"] = "talvez"
    text = "".join(json.dumps(row) + "\n" for row in rows)
    _rewrite_referenced(root, manifest, "predictions", "predictions.jsonl", text)


def _set(*keys_and_value):
    *keys, field, value = keys_and_value

    def change(_root, manifest):
        target = manifest
        for key in keys:
            target = target[key]
        target[field] = value

    return change


def _delete(*keys):
    *parents, field = keys

    def change(_root, manifest):
        target = manifest
        for key in parents:
            target = target[key]
        del target[field]

    return change


def _manifest_error(root, *changes) -> ValueError:
    path = make_recording(root)
    manifest = _manifest(path)
    for change in changes:
        change(root, manifest)
    write_json(path, manifest)
    return _load_error(path)


CLASSES_ERROR = "classes: lista de classes compatíveis, sem duplicatas"
KINDS_ERROR = "evaluation.kinds: tipos de custódia válidos, sem duplicatas"
GEOMETRY_KIND_ERROR = "geometry.kind: esperado uniform_scale ou calibration"
PROVENANCE_ERROR = "predictions.provenance incompatível: ground_truth exige mode oracle"


@pytest.mark.parametrize(
    "change,message",
    [
        pytest.param(
            _set("extra", 1), "manifest: campos ausentes []; desconhecidos ['extra']", id="extra"
        ),
        pytest.param(
            _delete("producer"),
            "manifest: campos ausentes ['producer']; desconhecidos []",
            id="faltando",
        ),
        pytest.param(
            lambda _r, m: (m.pop("clock"), m.update(z=1, a=2)),
            "manifest: campos ausentes ['clock']; desconhecidos ['a', 'z']",
            id="faltando-e-extra",
        ),
        pytest.param(
            _set("schema_version", 2), "manifest.schema_version: versão não suportada 2", id="v2"
        ),
        pytest.param(
            _set("schema_version", True),
            "manifest.schema_version: versão não suportada True",
            id="v-bool",
        ),
        pytest.param(
            _set("schema_version", 1.0),
            "manifest.schema_version: versão não suportada 1.0",
            id="v-float",
        ),
        pytest.param(
            _set("schema_version", "1"),
            "manifest.schema_version: versão não suportada '1'",
            id="v-texto",
        ),
        pytest.param(
            _set("sequence_id", "  "), "sequence_id: esperado texto não vazio", id="seq-branco"
        ),
        pytest.param(_set("sequence_id", 7), "sequence_id: esperado texto não vazio", id="seq-int"),
        pytest.param(_set("mode", "live"), "mode: esperado predictions ou oracle", id="mode"),
        pytest.param(
            _set("mode", ["oracle"]), "mode: esperado predictions ou oracle", id="mode-lista"
        ),
        pytest.param(_set("source", []), "source: esperado objeto JSON", id="source-tipo"),
        pytest.param(
            _set("source", "x", 1),
            "source: campos ausentes []; desconhecidos ['x']",
            id="source-extra",
        ),
        pytest.param(
            _set("source", "kind", "camera"),
            "source.kind: esperado video ou synthetic",
            id="source-kind",
        ),
        pytest.param(
            _set("source", "origin", ""), "source.origin: esperado texto não vazio", id="origin"
        ),
        pytest.param(
            _set("source", "redistribution", None),
            "source.redistribution: esperado texto não vazio",
            id="redistribution",
        ),
        pytest.param(
            _set("source", "file", "sha256", "ABC"),
            "source.file: hash sha256 inválido",
            id="ref-hash-formato",
        ),
        pytest.param(
            _set("source", "file", "sha256", "A" * 64),
            "source.file: hash sha256 inválido",
            id="ref-hash-maiusculo",
        ),
        pytest.param(
            _set("source", "file", "size_bytes", -1),
            "source.file.size_bytes: esperado inteiro não negativo",
            id="ref-size-negativo",
        ),
        pytest.param(
            _set("source", "file", "size_bytes", True),
            "source.file.size_bytes: esperado inteiro não negativo",
            id="ref-size-bool",
        ),
        pytest.param(
            lambda _r, m: m["source"]["file"].update(path=None, sha256="x"),
            "source.file: hash sha256 inválido",
            id="offline-ainda-valida-hash",
        ),
        pytest.param(
            lambda _r, m: m["source"]["file"].update(path=None, size_bytes=1.5),
            "source.file.size_bytes: esperado inteiro não negativo",
            id="offline-ainda-valida-tamanho",
        ),
        pytest.param(
            _set("predictions", "path", None),
            "predictions.path: esperado texto não vazio",
            id="ref-sem-offline",
        ),
        pytest.param(
            _set("predictions", "path", "C:\\abs\\predictions.jsonl"),
            "predictions: use path relativo ao manifesto",
            id="ref-absoluto-windows",
        ),
        pytest.param(
            _set("annotations", "path", "C:annotations.json"),
            "annotations: use path relativo ao manifesto",
            id="ref-drive",
        ),
        pytest.param(
            _set("config", "path", "\\config.json"),
            "config: use path relativo ao manifesto",
            id="ref-barra-invertida",
        ),
        pytest.param(
            _set("config", "path", "nao-existe.json"),
            "config: arquivo não encontrado",
            id="ref-ausente",
        ),
        pytest.param(
            lambda _r, m: m["config"].update(size_bytes=m["config"]["size_bytes"] + 1),
            "config: tamanho diverge do manifesto",
            id="ref-tamanho",
        ),
        pytest.param(
            _set("config", "sha256", HASH), "config: hash diverge do manifesto", id="ref-hash"
        ),
        pytest.param(
            _delete("predictions", "provenance"),
            "predictions: campos ausentes ['provenance']; desconhecidos []",
            id="sem-provenance",
        ),
        pytest.param(
            _set("annotations", "provenance", "synthetic"),
            "annotations: campos ausentes []; desconhecidos ['provenance']",
            id="provenance-fora-de-lugar",
        ),
        pytest.param(_set("classes", []), CLASSES_ERROR, id="classes-vazia"),
        pytest.param(_set("classes", "person"), CLASSES_ERROR, id="classes-texto"),
        pytest.param(
            _set("classes", ["person", "person", "suitcase"]), CLASSES_ERROR, id="classes-dup"
        ),
        pytest.param(_set("classes", ["person", 1]), CLASSES_ERROR, id="classes-int"),
        pytest.param(_set("classes", ["person", ["suitcase"]]), CLASSES_ERROR, id="classes-lista"),
        pytest.param(_set("classes", ["person", "chair"]), CLASSES_ERROR, id="classes-chair"),
        pytest.param(
            _set("clock", "extra", 1),
            "clock: campos ausentes []; desconhecidos ['extra']",
            id="clock-extra",
        ),
        pytest.param(
            _set("clock", "fps", 0), "clock.fps: esperado número finito > 0.0", id="fps-zero"
        ),
        pytest.param(
            _set("clock", "fps", True), "clock.fps: esperado número finito > 0.0", id="fps-bool"
        ),
        pytest.param(
            _set("clock", "fps", "1"), "clock.fps: esperado número finito > 0.0", id="fps-texto"
        ),
        pytest.param(
            _set("clock", "start_s", -1),
            "clock.start_s: esperado número finito >= 0.0",
            id="start-negativo",
        ),
        pytest.param(
            _set("clock", "end_s", 0.0),
            "clock.end_s: esperado número finito > 0.0",
            id="end-igual-start",
        ),
        pytest.param(
            lambda _r, m: m["clock"].update(start_s=0, end_s=0),
            "clock.end_s: esperado número finito > 0",
            id="end-minimo-cru",
        ),
        pytest.param(
            lambda _r, m: m["clock"].update(start_s=10, end_s=5),
            "clock.end_s: esperado número finito > 10",
            id="end-antes-de-start",
        ),
        pytest.param(
            _set("clock", "frame_count", 0),
            "clock.frame_count: precisa ser positivo",
            id="frames-zero",
        ),
        pytest.param(
            _set("clock", "frame_count", 46.0),
            "clock.frame_count: esperado inteiro não negativo",
            id="frames-float",
        ),
        pytest.param(
            _delete("producer", "seeds"),
            "producer: campos ausentes ['seeds']; desconhecidos []",
            id="producer-faltando",
        ),
        pytest.param(
            _set("producer", "tracker", ""),
            "producer.tracker: esperado texto não vazio",
            id="tracker",
        ),
        pytest.param(
            _set("producer", "weights_sha256", "abc"),
            "producer.weights_sha256: hash inválido",
            id="weights-formato",
        ),
        pytest.param(
            _set("producer", "weights_sha256", 5),
            "producer.weights_sha256: hash inválido",
            id="weights-int",
        ),
        pytest.param(
            _set("producer", "environment", {}),
            "producer.environment: esperado objeto não vazio",
            id="env-vazio",
        ),
        pytest.param(
            _set("producer", "environment", ["x"]),
            "producer.environment: esperado objeto não vazio",
            id="env-lista",
        ),
        pytest.param(
            _set("producer", "environment", {"python": "3.11", "os": " "}),
            "environment.os: esperado texto não vazio",
            id="env-valor",
        ),
        pytest.param(
            _set("producer", "command", []),
            "producer.command: esperada lista não vazia",
            id="cmd-vazio",
        ),
        pytest.param(
            _set("producer", "command", "run"),
            "producer.command: esperada lista não vazia",
            id="cmd-texto",
        ),
        pytest.param(
            _set("producer", "command", ["run", ""]),
            "producer.command: esperado texto não vazio",
            id="cmd-parte",
        ),
        pytest.param(
            _set("producer", "seeds", []), "producer.seeds: esperado objeto", id="seeds-lista"
        ),
        pytest.param(
            _set("producer", "seeds", {"noise": -1}),
            "seed.noise: esperado inteiro não negativo",
            id="seed-negativa",
        ),
        pytest.param(
            _set("evaluation", "extra", 1),
            "evaluation: campos ausentes []; desconhecidos ['extra']",
            id="eval-extra",
        ),
        pytest.param(_set("evaluation", "kinds", []), KINDS_ERROR, id="kinds-vazio"),
        pytest.param(
            _set("evaluation", "kinds", ["bag_owned"]), KINDS_ERROR, id="kind-nao-avaliado"
        ),
        pytest.param(
            _set("evaluation", "kinds", ["bag_unattended", "bag_unattended"]),
            KINDS_ERROR,
            id="kinds-dup",
        ),
        pytest.param(_set("evaluation", "kinds", "bag_unattended"), KINDS_ERROR, id="kinds-texto"),
        pytest.param(
            _set("evaluation", "lag_window_s", -1),
            "evaluation.lag_window_s: esperado número finito >= 0.0",
            id="lag",
        ),
        pytest.param(
            _set("evaluation", "slack_before_s", None),
            "evaluation.slack_before_s: esperado número finito >= 0.0",
            id="slack",
        ),
        pytest.param(
            _set("evaluation", "target_rfa", "0.5"),
            "evaluation.target_rfa: esperado número finito >= 0.0",
            id="rfa",
        ),
        pytest.param(_set("geometry", []), "geometry: esperado objeto", id="geo-tipo"),
        pytest.param(_set("geometry", "kind", "planar"), GEOMETRY_KIND_ERROR, id="geo-kind"),
        pytest.param(_delete("geometry", "kind"), GEOMETRY_KIND_ERROR, id="geo-sem-kind"),
        pytest.param(
            _set("geometry", "kind", ["uniform_scale"]), GEOMETRY_KIND_ERROR, id="geo-kind-lista"
        ),
        pytest.param(
            _set("geometry", "extra", 1),
            "geometry: campos ausentes []; desconhecidos ['extra']",
            id="geo-extra",
        ),
        pytest.param(
            _set("geometry", "limitation", ""),
            "geometry.limitation: esperado texto não vazio",
            id="geo-limitation",
        ),
        pytest.param(
            _set("geometry", "metres_per_pixel", -0.5),
            "escala: esperado número finito > 0.0",
            id="geo-escala-negativa",
        ),
        pytest.param(
            _set("geometry", "kind", "calibration"),
            "geometry: campos ausentes ['file']; desconhecidos ['limitation', 'metres_per_pixel']",
            id="geo-calibration-campos",
        ),
        pytest.param(
            _set("geometry", {"kind": "calibration", "file": {"path": "x"}}),
            "calibration: campos ausentes ['sha256', 'size_bytes']; desconhecidos []",
            id="geo-calibration-ref",
        ),
        pytest.param(
            _set("geometry", "metres_per_pixel", float("inf")),
            "JSON: número não finito Infinity",
            id="inf",
        ),
        pytest.param(_set("clock", "fps", float("nan")), "JSON: número não finito NaN", id="nan"),
        pytest.param(
            _set("clock", "fps", float("-inf")), "JSON: número não finito -Infinity", id="-inf"
        ),
    ],
)
def test_manifesto_mensagem_exata(tmp_path, change, message):
    error = _manifest_error(tmp_path, change)

    assert str(error) == f"{_origin(tmp_path)}: {message}"


@pytest.mark.parametrize(
    "text,message",
    [
        ("[]", "manifest: esperado objeto JSON"),
        ('{"mode": 1, "mode": 2}', "JSON: chave duplicada 'mode'"),
        ('{"a": {"b": 1, "b": 1}}', "JSON: chave duplicada 'b'"),
    ],
)
def test_manifesto_texto_cru(tmp_path, text, message):
    path = make_recording(tmp_path)
    path.write_text(text, encoding="utf-8")

    assert str(_load_error(path)) == f"{path.resolve()}: {message}"


def test_manifesto_json_malformado_propaga_decode_error(tmp_path):
    path = make_recording(tmp_path)
    path.write_text("{", encoding="utf-8")

    assert isinstance(_load_error(path), json.JSONDecodeError)


# Cada etapa tem um defeito; o primeiro diagnóstico é o da etapa mais cedo. `<arquivo>` marca
# a recusa de um arquivo referenciado; sem ele, a origem é o próprio manifesto.
MANIFEST_ORDER = [
    (_set("schema_version", 2), "manifest.schema_version: versão não suportada 2"),
    (_set("sequence_id", ""), "sequence_id: esperado texto não vazio"),
    (_set("mode", "live"), "mode: esperado predictions ou oracle"),
    (_set("source", "kind", "camera"), "source.kind: esperado video ou synthetic"),
    (_set("source", "origin", ""), "source.origin: esperado texto não vazio"),
    (_set("source", "redistribution", ""), "source.redistribution: esperado texto não vazio"),
    (_set("source", "file", "sha256", "x"), "source.file: hash sha256 inválido"),
    (_set("predictions", "sha256", "x"), "predictions: hash sha256 inválido"),
    (_set("annotations", "sha256", "x"), "annotations: hash sha256 inválido"),
    (_set("config", "sha256", "x"), "config: hash sha256 inválido"),
    (_set("predictions", "provenance", "detector"), PROVENANCE_ERROR),
    (_set("classes", []), CLASSES_ERROR),
    (_set("clock", "fps", 0), "clock.fps: esperado número finito > 0.0"),
    (_set("clock", "start_s", -1), "clock.start_s: esperado número finito >= 0.0"),
    (_set("clock", "end_s", -1), "clock.end_s: esperado número finito > 0.0"),
    (_set("clock", "frame_count", 0), "clock.frame_count: precisa ser positivo"),
    (_set("producer", "code_revision", ""), "producer.code_revision: esperado texto não vazio"),
    (_set("producer", "detector", ""), "producer.detector: esperado texto não vazio"),
    (_set("producer", "tracker", ""), "producer.tracker: esperado texto não vazio"),
    (_set("producer", "weights_sha256", "x"), "producer.weights_sha256: hash inválido"),
    (_set("producer", "environment", {}), "producer.environment: esperado objeto não vazio"),
    (_set("producer", "command", []), "producer.command: esperada lista não vazia"),
    (_set("producer", "seeds", []), "producer.seeds: esperado objeto"),
    (_set("evaluation", "kinds", []), KINDS_ERROR),
    (
        _set("evaluation", "lag_window_s", -1),
        "evaluation.lag_window_s: esperado número finito >= 0.0",
    ),
    (
        _set("evaluation", "slack_before_s", -1),
        "evaluation.slack_before_s: esperado número finito >= 0.0",
    ),
    (_set("evaluation", "target_rfa", -1), "evaluation.target_rfa: esperado número finito >= 0.0"),
    (_set("geometry", "limitation", ""), "geometry.limitation: esperado texto não vazio"),
    (_set("geometry", "metres_per_pixel", 0), "escala: esperado número finito > 0.0"),
    (_bad_config, "<config.json>: JSON: chave duplicada 'a'"),
    (_bad_annotations, "<annotations.json>: annotations.session diverge de sequence_id"),
    (_bad_frames, "<predictions.jsonl>: predictions linha 2: status: esperado observed ou missing"),
]


@pytest.mark.parametrize("start", range(len(MANIFEST_ORDER)))
def test_ordem_das_validacoes_do_manifesto(tmp_path, start):
    # Aplicadas de trás para frente: reescrever um arquivo atualiza a referência,
    # e o hash inválido de uma etapa anterior precisa prevalecer sobre ela.
    changes = [change for change, _ in reversed(MANIFEST_ORDER[start:])]

    message = MANIFEST_ORDER[start][1]
    if not message.startswith("<"):
        message = f"<manifest.json>: {message}"
    name, rest = message[1:].split(">", 1)
    assert str(_manifest_error(tmp_path, *changes)) == f"{_origin(tmp_path, name)}{rest}"


def test_ordem_dentro_da_referencia(tmp_path):
    steps = [
        (_set("config", "sha256", "x"), "config: hash sha256 inválido"),
        (_set("config", "size_bytes", -1), "config.size_bytes: esperado inteiro não negativo"),
        (_set("config", "path", ""), "config.path: esperado texto não vazio"),
    ]
    for start in range(len(steps)):
        root = tmp_path / str(start)
        error = _manifest_error(root, *(c for c, _ in steps[start:]))
        assert str(error) == f"{_origin(root)}: {steps[start][1]}"


# Contrato do #177 (mudou de propósito; substitui os testes que travavam o comportamento
# antigo): a referência tem de ficar dentro do diretório do manifesto, igual em qualquer
# plataforma.
@pytest.mark.parametrize(
    ("value", "message"),
    [
        ("/abs/predictions.jsonl", "use path relativo ao manifesto"),
        ("//host/share/x.jsonl", "use path relativo ao manifesto"),
        (r"\\host\share\x.jsonl", "use path relativo ao manifesto"),
        ("../predictions.jsonl", "path fora do diretório do manifesto"),
        ("sub/../../predictions.jsonl", "path fora do diretório do manifesto"),
        (r"..\predictions.jsonl", "path fora do diretório do manifesto"),
    ],
    ids=[
        "raiz-posix",
        "unc-barras",
        "unc-invertidas",
        "sobe",
        "sobe-apos-descer",
        "sobe-invertida",
    ],
)
def test_referencia_fora_do_manifesto_recusada_em_qualquer_plataforma(tmp_path, value, message):
    error = _manifest_error(tmp_path, _set("predictions", "path", value))

    assert str(error) == f"{_origin(tmp_path)}: predictions: {message}"


def test_referencia_que_sobe_para_arquivo_existente_e_recusada(tmp_path):
    root = tmp_path / "recording"
    path = make_recording(root)
    (tmp_path / "config.json").write_bytes((root / "config.json").read_bytes())
    manifest = _manifest(path)
    manifest["config"]["path"] = "../config.json"
    write_json(path, manifest)

    assert str(_load_error(path)) == f"{_origin(root)}: config: path fora do diretório do manifesto"


def test_referencia_com_subida_que_continua_dentro_e_aceita(tmp_path):
    path = make_recording(tmp_path)
    (tmp_path / "sub").mkdir()
    manifest = _manifest(path)
    manifest["config"]["path"] = "sub/../config.json"
    write_json(path, manifest)

    assert load_recording(path).config is not None


def test_tamanho_diverge_antes_do_hash(tmp_path):
    path = make_recording(tmp_path)
    (tmp_path / "config.json").write_text("{}\n\n", encoding="utf-8", newline="\n")

    assert str(_load_error(path)) == f"{_origin(tmp_path)}: config: tamanho diverge do manifesto"


def test_geometria_antes_do_config(tmp_path):
    error = _manifest_error(tmp_path, _set("geometry", "kind", "x"), _bad_config)

    assert str(error) == f"{_origin(tmp_path)}: {GEOMETRY_KIND_ERROR}"


def test_calibracao_invalida_antes_do_config(tmp_path):
    calibration = tmp_path / "calibration.json"

    def geometry(root, manifest):
        write_json(calibration, {"camera": "c", "note": "n", "correspondences": {}})
        manifest["geometry"] = {"kind": "calibration", "file": reference(calibration)}

    error = _manifest_error(tmp_path, geometry, _bad_config)

    assert str(error) == f"{calibration.resolve()}: calibration.correspondences: esperada lista"


@pytest.mark.parametrize(
    "correspondences,message",
    [
        ([{"pixel": [0, 0]}], "calibration.correspondence: campos ausentes ['world']"),
        ([{"pixel": [0], "world": [0, 0]}], "calibration.pixel: esperado par de coordenadas"),
        ([{"pixel": [0, 0], "world": [0, "0"]}], "calibration.world: esperado número finito"),
        (
            [{"pixel": [i, i], "world": [0, 0]} for i in range(4)],
            "cv2.findHomography falhou",
        ),
    ],
    ids=["campo", "par", "numero", "homografia"],
)
def test_calibracao_recusada_diz_o_arquivo_uma_vez(tmp_path, correspondences, message):
    calibration = tmp_path / "calibration.json"

    def geometry(root, manifest):
        write_json(calibration, {"camera": "c", "note": "n", "correspondences": correspondences})
        manifest["geometry"] = {"kind": "calibration", "file": reference(calibration)}

    error = str(_manifest_error(tmp_path, geometry))

    assert error.startswith(f"{calibration.resolve()}: {message}")
    assert error.count("calibration.json") == 1


def _calibration_geometry(calibration, pixels, world):
    def geometry(root, manifest):
        pairs = [{"pixel": p, "world": w} for p, w in zip(pixels, world, strict=True)]
        write_json(calibration, {"camera": "c", "note": "n", "correspondences": pairs})
        manifest["geometry"] = {"kind": "calibration", "file": reference(calibration)}

    return geometry


SQUARE = [[0, 0], [1, 0], [1, 1], [0, 1]]


@pytest.mark.parametrize(
    "pixels,world",
    [
        ([[0, 0], [1, 0], [2, 0], [0, 1]], [[0, 0], [1, 0], [0, 1], [1, 1]]),
        (SQUARE, [[x * 1e308, y * 1e308] for x, y in SQUARE]),
        ([[x * 1e308, y * 1e308] for x, y in SQUARE], SQUARE),
    ],
    ids=["tres-colineares", "mundo-enorme", "pixel-enorme"],
)
def test_projecao_nao_finita_e_recusada_antes_pela_calibracao(tmp_path, pixels, world):
    """Por que a guarda da projeção em `_calibrated_plane` é inalcançável com o arquivo estável."""
    calibration = tmp_path / "calibration.json"

    error = str(_manifest_error(tmp_path, _calibration_geometry(calibration, pixels, world)))

    with pytest.raises(ValueError) as direct:
        load_calibration(calibration)
    assert error == str(direct.value)
    assert error.count(str(calibration.resolve())) == 1


@pytest.mark.parametrize(
    "value,message",
    [
        (0.0, "ponto (0, 0) projeta no infinito"),
        (float("nan"), "calibration.projected_x: esperado número finito >= -inf"),
    ],
    ids=["infinito", "nan"],
)
def test_projecao_de_calibracao_trocada_diz_o_arquivo_uma_vez(
    tmp_path, monkeypatch, value, message
):
    calibration = tmp_path / "calibration.json"
    swapped = Calibration("c", "n", GroundPlane(np.full((3, 3), value)), 0.0, 0.0)
    monkeypatch.setattr(recorded_predictions, "load_calibration", lambda _path: swapped)

    error = _manifest_error(tmp_path, _calibration_geometry(calibration, SQUARE, SQUARE))

    assert str(error) == f"{calibration.resolve()}: {message}"


@pytest.mark.parametrize(
    "document,message",
    [
        ({"events": []}, "annotations: campos ausentes ['session']; desconhecidos []"),
        ({"events": {}}, "annotations.events: esperada lista"),
        (
            {"events": [{"kind": "x", "t": 0}]},
            "anotação.kind: tipo de evento desconhecido 'x'",
        ),
        (
            {"events": [{"kind": ["bag_unattended"], "t": 0}]},
            "anotação.kind: tipo de evento desconhecido ['bag_unattended']",
        ),
        (
            {"events": [{"kind": "bag_unattended", "t": 1e9}]},
            "anotação.t fora do intervalo da mídia",
        ),
        (
            {"events": [{"kind": "bag_unattended", "t": 0, "bag": -1}]},
            "anotação.bag: esperado inteiro não negativo",
        ),
        (
            {"events": [{"kind": "bag_unattended", "t": 0, "note": 1}]},
            "events[0].note: esperado texto",
        ),
    ],
    ids=["sessao", "eventos", "tipo", "tipo-lista", "tempo", "bagagem", "leitor-legado"],
)
def test_anotacao_recusada_diz_o_arquivo_uma_vez(tmp_path, document, message):
    def annotations(root, manifest):
        session = (
            {} if message.startswith("annotations: ") else {"session": manifest["sequence_id"]}
        )
        text = json.dumps(session | document)
        _rewrite_referenced(root, manifest, "annotations", "annotations.json", text)

    error = _manifest_error(tmp_path, annotations)

    assert str(error) == f"{_origin(tmp_path, 'annotations.json')}: {message}"


@pytest.mark.parametrize(
    "text,message",
    [
        ('{"x": NaN}', "JSON: número não finito NaN"),
        ('{"x": 1, "x": 1}', "JSON: chave duplicada 'x'"),
    ],
)
def test_config_recusado_pelo_json_estrito(tmp_path, text, message):
    def change(root, manifest):
        _rewrite_referenced(root, manifest, "config", "config.json", text)

    error = _manifest_error(tmp_path, change)

    assert str(error) == f"{_origin(tmp_path, 'config.json')}: {message}"


@pytest.mark.parametrize(
    "text,message",
    [
        ("[]", "raiz do JSON deve ser um objeto"),
        ('{"nada": {}}', "seção desconhecida 'nada'"),
        (
            '{"pipeline": {"min_bag_height_px": "9"}}',
            "pipeline.min_bag_height_px: valor deve ser numérico",
        ),
    ],
)
def test_config_delegado_ao_leitor_legado(tmp_path, text, message):
    def change(root, manifest):
        _rewrite_referenced(root, manifest, "config", "config.json", text)

    error = _manifest_error(tmp_path, change)

    assert str(error).startswith(f"{(tmp_path / 'config.json').resolve()}: {message}")


@pytest.mark.parametrize(
    "mode,kind,provenance,accepted",
    [
        ("predictions", "synthetic", "synthetic", True),
        ("predictions", "synthetic", "detector", False),
        ("predictions", "synthetic", "ground_truth", False),
        ("predictions", "video", "detector", True),
        ("predictions", "video", "synthetic", False),
        ("predictions", "video", "ground_truth", False),
        ("oracle", "synthetic", "ground_truth", True),
        ("oracle", "synthetic", "synthetic", False),
        ("oracle", "video", "ground_truth", True),
        ("oracle", "video", "detector", False),
    ],
)
def test_oracle_separado_por_procedencia(tmp_path, mode, kind, provenance, accepted):
    path = make_recording(tmp_path)
    manifest = _manifest(path)
    manifest["mode"] = mode
    manifest["source"]["kind"] = kind
    manifest["predictions"]["provenance"] = provenance
    write_json(path, manifest)

    if accepted:
        assert load_recording(path).manifest["mode"] == mode
    else:
        assert str(_load_error(path)) == f"{_origin(tmp_path)}: {PROVENANCE_ERROR}"


def test_sucesso_preserva_tipos_e_identidade(tmp_path):
    path = make_recording(tmp_path)
    manifest = _manifest(path)
    manifest["producer"]["weights_sha256"] = "a" * 64
    manifest["producer"]["seeds"] = {"tracker": 0}
    manifest["evaluation"]["kinds"] = ["bag_removed_by_stranger", "bag_unattended"]
    write_json(path, manifest)

    recording = load_recording(str(path))

    assert recording.manifest == manifest
    assert recording.manifest_sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    assert recording.source_verified is True
    assert len(recording.frames) == 46
    assert recording.frames[0] == RecordedFrame(
        0,
        0.0,
        "observed",
        (
            TrackedDetection(1, "person", (100.0, 0.0, 200.0, 200.0), None, False),
            TrackedDetection(9, "suitcase", (210.0, 150.0, 250.0, 200.0), None, False),
        ),
    )
    assert type(recording.frames[0].t) is float
    assert all(type(value) is float for value in recording.frames[0].detections[0].bbox)
    point = recording.plane.project(100, 0)
    assert (point.x, point.y) == pytest.approx((1.0, 0.0))


def test_cache_vazio_e_aceito_como_tudo_ausente(tmp_path):
    path = make_recording(tmp_path)
    rewrite_cache(tmp_path, [])

    recording = load_recording(path)

    assert recording.frames == ()
    assert recording.frame_counts == {"expected": 46, "observed": 0, "empty": 0, "missing": 46}


def test_bbox_negativa_e_appearance_nula_sao_aceitas(tmp_path):
    path = make_recording(tmp_path)
    rows = _rows(tmp_path)
    rows[1]["detections"][0].update(bbox=[-5, -5, -1, -1], appearance=None, touches_bottom=False)
    rewrite_cache(tmp_path, rows)

    detection = load_recording(path).frames[1].detections[0]

    assert detection.bbox == (-5.0, -5.0, -1.0, -1.0)
    assert detection.appearance is None


def _frame_error(root, mutation) -> ValueError:
    path = make_recording(root)
    rows = _rows(root)
    mutation(rows)
    rewrite_cache(root, rows)
    return _load_error(path)


def _row(index, **fields):
    return lambda rows: rows[index].update(fields)


def _det(index, **fields):
    return lambda rows: rows[index]["detections"][0].update(fields)


@pytest.mark.parametrize(
    "mutation,line,message",
    [
        pytest.param(
            _row(1, extra=1), 2, "quadro: campos ausentes []; desconhecidos ['extra']", id="extra"
        ),
        pytest.param(
            lambda rows: rows[1].pop("t"),
            2,
            "quadro: campos ausentes ['t']; desconhecidos []",
            id="faltando",
        ),
        pytest.param(
            _row(1, schema_version=True),
            2,
            "quadro.schema_version: versão não suportada True",
            id="versao",
        ),
        pytest.param(
            _row(1, frame_index=-1), 2, "frame_index: esperado inteiro não negativo", id="idx-neg"
        ),
        pytest.param(
            _row(1, frame_index=1.0),
            2,
            "frame_index: esperado inteiro não negativo",
            id="idx-float",
        ),
        pytest.param(
            _row(1, frame_index=0),
            2,
            "frame_index: repetido, fora de ordem ou fora da sequência",
            id="idx-repetido",
        ),
        pytest.param(
            _row(45, frame_index=46),
            46,
            "frame_index: repetido, fora de ordem ou fora da sequência",
            id="idx-alem-do-fim",
        ),
        pytest.param(_row(1, t=-1), 2, "timestamp: esperado número finito >= 0.0", id="t-neg"),
        pytest.param(_row(1, t="1"), 2, "timestamp: esperado número finito >= 0.0", id="t-texto"),
        pytest.param(
            _row(1, t=0.0),
            2,
            "timestamp: fora de ordem ou fora do intervalo da mídia",
            id="t-igual",
        ),
        pytest.param(
            _row(45, t=45.5),
            46,
            "timestamp: fora de ordem ou fora do intervalo da mídia",
            id="t-alem-do-fim",
        ),
        pytest.param(_row(1, status=None), 2, "status: esperado observed ou missing", id="status"),
        pytest.param(_row(1, detections={}), 2, "detections: esperada lista", id="det-tipo"),
        pytest.param(
            _row(1, status="missing"),
            2,
            "missing: frame ausente não pode carregar detecções",
            id="missing-com-det",
        ),
        pytest.param(
            lambda rows: rows[1]["detections"].__setitem__(0, []),
            2,
            "detecção: esperado objeto JSON",
            id="det-nao-objeto",
        ),
        pytest.param(
            _det(1, score=0.9),
            2,
            "detecção: campos ausentes []; desconhecidos ['score']",
            id="det-extra",
        ),
        pytest.param(
            lambda rows: rows[1]["detections"][0].pop("bbox"),
            2,
            "detecção: campos ausentes ['bbox']; desconhecidos []",
            id="det-faltando",
        ),
        pytest.param(
            _det(1, track_id=-1), 2, "track_id: esperado inteiro não negativo", id="track-neg"
        ),
        pytest.param(
            _det(1, track_id=True), 2, "track_id: esperado inteiro não negativo", id="track-bool"
        ),
        pytest.param(
            _det(1, cls="backpack"),
            2,
            "classe incompatível com o manifesto: 'backpack'",
            id="classe-fora-do-manifesto",
        ),
        pytest.param(
            _det(1, cls=["person"]),
            2,
            "classe incompatível com o manifesto: ['person']",
            id="classe-lista",
        ),
        pytest.param(
            _det(1, bbox=[0, 0, 1]), 2, "bbox: esperadas quatro coordenadas xyxy", id="bbox-3"
        ),
        pytest.param(
            _det(1, bbox="0,0,1,1"),
            2,
            "bbox: esperadas quatro coordenadas xyxy",
            id="bbox-texto",
        ),
        pytest.param(
            _det(1, bbox=[0, 0, "1", 1]), 2, "bbox: esperado número finito >= -inf", id="bbox-str"
        ),
        pytest.param(
            _det(1, bbox=[1, 0, 1, 4]),
            2,
            "bbox: largura e altura precisam ser positivas",
            id="bbox-largura-zero",
        ),
        pytest.param(
            _det(1, touches_bottom=1), 2, "touches_bottom: esperado booleano", id="bottom-int"
        ),
        pytest.param(
            _det(1, touches_bottom=None), 2, "touches_bottom: esperado booleano", id="bottom-null"
        ),
        pytest.param(
            _det(1, appearance={}),
            2,
            "appearance: esperada lista de valores",
            id="appearance-tipo",
        ),
        pytest.param(
            _det(1, appearance=[-0.1]),
            2,
            "appearance: esperado número finito >= 0.0",
            id="appearance-neg",
        ),
        pytest.param(
            _det(1, appearance=[0.1, 0.2]),
            2,
            f"assinatura deve ter {SIGNATURE_SIZE} dimensões, tem 2",
            id="appearance-tamanho",
        ),
        pytest.param(
            lambda rows: rows[1]["detections"][1].update(track_id=1),
            2,
            "track_id: duplicado no mesmo quadro",
            id="track-duplicado",
        ),
    ],
)
def test_quadro_mensagem_exata_com_linha_e_causa(tmp_path, mutation, line, message):
    error = _frame_error(tmp_path, mutation)

    assert str(error) == f"{_predictions(tmp_path)} linha {line}: {message}"
    assert type(error) is ValueError
    assert isinstance(error.__cause__, ValueError)
    assert str(error.__cause__) == message


@pytest.mark.parametrize(
    "line,message",
    [
        # A linha chega ao parser com o "\n": a posição do erro reflete isso.
        ("", "Expecting value: line 2 column 1 (char 1)"),
        ("{", "Expecting property name enclosed in double quotes: line 2 column 1 (char 2)"),
        ("[]", "quadro: esperado objeto JSON"),
        ('{"t": 1, "t": 2}', "JSON: chave duplicada 't'"),
        ('{"t": NaN}', "JSON: número não finito NaN"),
        ('{"t": -Infinity}', "JSON: número não finito -Infinity"),
    ],
)
def test_quadro_texto_cru(tmp_path, line, message):
    path = make_recording(tmp_path)
    lines = (tmp_path / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    lines[2] = line
    text = "\n".join(lines) + "\n"

    def change(root, manifest):
        _rewrite_referenced(root, manifest, "predictions", "predictions.jsonl", text)

    manifest = _manifest(path)
    change(tmp_path, manifest)
    write_json(path, manifest)

    error = _load_error(path)

    assert str(error) == f"{_predictions(tmp_path)} linha 3: {message}"
    assert str(error.__cause__) == message


ROW_ORDER = [
    (_row(1, schema_version=2), "quadro.schema_version: versão não suportada 2"),
    (_row(1, frame_index=0), "frame_index: repetido, fora de ordem ou fora da sequência"),
    (_row(1, t=0.0), "timestamp: fora de ordem ou fora do intervalo da mídia"),
    (_row(1, status="talvez"), "status: esperado observed ou missing"),
    (_row(1, detections={}), "detections: esperada lista"),
]


@pytest.mark.parametrize("start", range(len(ROW_ORDER)))
def test_ordem_das_validacoes_do_quadro(tmp_path, start):
    def mutation(rows):
        for change, _ in ROW_ORDER[start:]:
            change(rows)

    error = _frame_error(tmp_path, mutation)

    assert str(error) == f"{_predictions(tmp_path)} linha 2: {ROW_ORDER[start][1]}"


DETECTION_ORDER = [
    (_det(1, track_id=-1), "track_id: esperado inteiro não negativo"),
    (_det(1, cls="chair"), "classe incompatível com o manifesto: 'chair'"),
    (_det(1, bbox=[0, 0, 1]), "bbox: esperadas quatro coordenadas xyxy"),
    (_det(1, touches_bottom=1), "touches_bottom: esperado booleano"),
    (_det(1, appearance={}), "appearance: esperada lista de valores"),
]


@pytest.mark.parametrize("start", range(len(DETECTION_ORDER)))
def test_ordem_das_validacoes_da_deteccao(tmp_path, start):
    def mutation(rows):
        for change, _ in DETECTION_ORDER[start:]:
            change(rows)

    error = _frame_error(tmp_path, mutation)

    assert str(error) == f"{_predictions(tmp_path)} linha 2: {DETECTION_ORDER[start][1]}"


def test_missing_com_deteccao_invalida_acusa_missing_antes_da_deteccao(tmp_path):
    def mutation(rows):
        rows[1]["status"] = "missing"
        rows[1]["detections"][0]["cls"] = "chair"

    error = _frame_error(tmp_path, mutation)

    assert str(error) == (
        f"{_predictions(tmp_path)} linha 2: missing: frame ausente não pode carregar detecções"
    )


def test_primeiro_quadro_invalido_interrompe_e_ausente_avanca_a_ordem(tmp_path):
    def mutation(rows):
        rows[1].update(status="missing", detections=[])
        rows[2].update(frame_index=1)  # repete o índice do ausente
        rows[5]["status"] = "talvez"

    error = _frame_error(tmp_path, mutation)

    assert str(error) == (
        f"{_predictions(tmp_path)} linha 3: "
        "frame_index: repetido, fora de ordem ou fora da sequência"
    )


def test_ordem_entre_deteccao_e_duplicata(tmp_path):
    def mutation(rows):
        rows[1]["detections"][1].update(track_id=1, cls="chair")

    error = _frame_error(tmp_path, mutation)

    assert str(error) == (
        f"{_predictions(tmp_path)} linha 2: classe incompatível com o manifesto: 'chair'"
    )


def test_timestamp_inteiro_vira_float_e_intervalo_e_fechado(tmp_path):
    path = make_recording(tmp_path)
    rows = _rows(tmp_path)
    rows[0]["t"] = 0  # igual a start_s
    rows[45]["t"] = 45  # igual a end_s
    rewrite_cache(tmp_path, rows)

    recording = load_recording(path)

    assert (recording.frames[0].t, recording.frames[-1].t) == (0.0, 45.0)
    assert type(recording.frames[-1].t) is float
