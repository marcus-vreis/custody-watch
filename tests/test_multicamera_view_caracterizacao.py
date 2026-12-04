"""Caracterização de `multicamera_view.ReplayView` antes da decomposição (#83).

Trava o comportamento atual de `snapshot`: status por instante (limites exatos), imagem
histórica, últimas observações, ordem das trilhas, busca para trás sem estado e a URL da
imagem. Passa no código anterior à extração.
"""

import json
from urllib.parse import parse_qsl, urlsplit

import pytest

from custody_watch.camera_registry import load_camera_registry
from custody_watch.multicamera_view import ReplayView
from tests.multicamera_fixture import make_registry
from tests.recorded_fixture import reference, rewrite_cache, write_json
from tests.test_multicamera_media import make_video_registry

GOLDEN = {
    (-2, "cam-a"): ("not_started", None, None, None, None, 0, ()),
    (-2, "cam-b"): ("not_started", None, None, None, None, 0, ()),
    (-0.5, "cam-a"): ("not_started", None, None, None, None, 0, ()),
    (-0.5, "cam-b"): ("not_started", None, None, None, None, 0, ()),
    (0, "cam-a"): (
        "observed",
        0,
        0.0,
        [0.0, 0.0],
        (0, 0.0, 0.0, 0.0, False, "schematic", 2),
        2,
        ((1, 0.0, 0.0), (9, 0.0, 0.0)),
    ),
    (0, "cam-b"): (
        "observed",
        0,
        0.0,
        [-0.05, 0.05],
        (0, 0.0, 1.0, 0.0, False, "schematic", 2),
        2,
        ((1, 0.0, 0.0), (9, 0.0, 0.0)),
    ),
    (0.5, "cam-a"): (
        "observed",
        0,
        0.0,
        [0.0, 0.0],
        (0, 0.0, 0.0, 0.5, False, "schematic", 2),
        2,
        ((1, 0.0, 0.5), (9, 0.0, 0.5)),
    ),
    (0.5, "cam-b"): (
        "observed",
        0,
        0.0,
        [-0.05, 0.05],
        (0, 0.0, 1.0, 0.5, False, "schematic", 2),
        2,
        ((1, 0.0, 0.5), (9, 0.0, 0.5)),
    ),
    (1, "cam-a"): (
        "observed",
        1,
        1.0,
        [1.0, 1.0],
        (1, 1.0, 1.0, 0.0, False, "schematic", 2),
        2,
        ((1, 1.0, 0.0), (9, 1.0, 0.0)),
    ),
    (1, "cam-b"): (
        "observed",
        1,
        1.0,
        [0.95, 1.05],
        (1, 1.0, 2.0, 0.0, False, "schematic", 0),
        0,
        ((1, 0.0, 1.0), (9, 0.0, 1.0)),
    ),
    (1.5, "cam-a"): (
        "observed",
        1,
        1.0,
        [1.0, 1.0],
        (1, 1.0, 1.0, 0.5, False, "schematic", 2),
        2,
        ((1, 1.0, 0.5), (9, 1.0, 0.5)),
    ),
    (1.5, "cam-b"): (
        "observed",
        1,
        1.0,
        [0.95, 1.05],
        (1, 1.0, 2.0, 0.5, False, "schematic", 0),
        0,
        ((1, 0.0, 1.5), (9, 0.0, 1.5)),
    ),
    (2, "cam-a"): (
        "observed",
        2,
        2.0,
        [2.0, 2.0],
        (2, 2.0, 2.0, 0.0, False, "schematic", 2),
        2,
        ((1, 2.0, 0.0), (9, 2.0, 0.0)),
    ),
    (2, "cam-b"): (
        "missing",
        2,
        2.0,
        [1.95, 2.05],
        (1, 1.0, 2.0, 1.0, True, "schematic", 0),
        0,
        ((1, 0.0, 2.0), (9, 0.0, 2.0)),
    ),
    (2.5, "cam-a"): (
        "observed",
        2,
        2.0,
        [2.0, 2.0],
        (2, 2.0, 2.0, 0.5, False, "schematic", 2),
        2,
        ((1, 2.0, 0.5), (9, 2.0, 0.5)),
    ),
    (2.5, "cam-b"): (
        "missing",
        2,
        2.0,
        [1.95, 2.05],
        (1, 1.0, 2.0, 1.5, True, "schematic", 0),
        0,
        ((1, 0.0, 2.5), (9, 0.0, 2.5)),
    ),
    (3, "cam-a"): (
        "observed",
        3,
        3.0,
        [3.0, 3.0],
        (3, 3.0, 3.0, 0.0, False, "schematic", 2),
        2,
        ((1, 3.0, 0.0), (9, 3.0, 0.0)),
    ),
    (3, "cam-b"): (
        "observed",
        3,
        3.0,
        [2.95, 3.05],
        (3, 3.0, 4.0, 0.0, False, "schematic", 2),
        2,
        ((1, 3.0, 0.0), (9, 3.0, 0.0)),
    ),
    (3.5, "cam-a"): (
        "observed",
        3,
        3.0,
        [3.0, 3.0],
        (3, 3.0, 3.0, 0.5, False, "schematic", 2),
        2,
        ((1, 3.0, 0.5), (9, 3.0, 0.5)),
    ),
    (3.5, "cam-b"): (
        "observed",
        3,
        3.0,
        [2.95, 3.05],
        (3, 3.0, 4.0, 0.5, False, "schematic", 2),
        2,
        ((1, 3.0, 0.5), (9, 3.0, 0.5)),
    ),
    (3.99, "cam-a"): (
        "observed",
        3,
        3.0,
        [3.0, 3.0],
        (3, 3.0, 3.0, 0.9900000000000002, False, "schematic", 2),
        2,
        ((1, 3.0, 0.9900000000000002), (9, 3.0, 0.9900000000000002)),
    ),
    (3.99, "cam-b"): (
        "observed",
        3,
        3.0,
        [2.95, 3.05],
        (3, 3.0, 4.0, 0.9900000000000002, False, "schematic", 2),
        2,
        ((1, 3.0, 0.9900000000000002), (9, 3.0, 0.9900000000000002)),
    ),
    (4, "cam-a"): (
        "completed",
        3,
        3.0,
        [3.0, 3.0],
        (3, 3.0, 3.0, 1.0, True, "schematic", 2),
        0,
        ((1, 3.0, 1.0), (9, 3.0, 1.0)),
    ),
    (4, "cam-b"): (
        "completed",
        3,
        3.0,
        [2.95, 3.05],
        (3, 3.0, 4.0, 1.0, True, "schematic", 2),
        0,
        ((1, 3.0, 1.0), (9, 3.0, 1.0)),
    ),
    (5, "cam-a"): (
        "completed",
        3,
        3.0,
        [3.0, 3.0],
        (3, 3.0, 3.0, 2.0, True, "schematic", 2),
        0,
        ((1, 3.0, 2.0), (9, 3.0, 2.0)),
    ),
    (5, "cam-b"): (
        "completed",
        3,
        3.0,
        [2.95, 3.05],
        (3, 3.0, 4.0, 2.0, True, "schematic", 2),
        0,
        ((1, 3.0, 2.0), (9, 3.0, 2.0)),
    ),
}


def _digest(camera):
    image = camera["image"]
    return (
        camera["status"],
        camera["frame_index"],
        camera["frame_t"],
        camera["time_interval_s"],
        None
        if image is None
        else (
            image["frame_index"],
            image["t"],
            image["media_t"],
            image["age_s"],
            image["historical"],
            image["kind"],
            len(image["tracks"]),
        ),
        len(camera["tracks"]),
        tuple(
            (x["track_key"]["local_track_id"], x["t"], x["age_s"]) for x in camera["last_tracks"]
        ),
    )


def _view(tmp_path):
    return ReplayView(load_camera_registry(make_registry(tmp_path)))


def _edit_cache(tmp_path, camera, edit):
    path = make_registry(tmp_path)
    folder = tmp_path / camera
    rows = [json.loads(line) for line in (folder / "predictions.jsonl").read_text().splitlines()]
    edit(rows)
    rewrite_cache(folder, rows)
    data = json.loads(path.read_text(encoding="utf-8"))
    entry = next(item for item in data["cameras"] if item["camera_id"] == camera)
    entry["recording"].update(
        {**reference(folder / "manifest.json"), "path": f"{camera}/manifest.json"}
    )
    write_json(path, data)
    return ReplayView(load_camera_registry(path))


def test_grade_de_instantes_mantem_status_quadro_imagem_e_ultimas_trilhas(tmp_path):
    view = _view(tmp_path)

    actual = {}
    for t, camera_id in GOLDEN:
        cameras = {c["camera_id"]: c for c in view.snapshot(t)["cameras"]}
        actual[(t, camera_id)] = _digest(cameras[camera_id])

    assert actual == GOLDEN


def test_busca_para_tras_nao_depende_do_que_foi_consultado_antes(tmp_path):
    view = _view(tmp_path)
    fresh = _view(tmp_path / "outro")
    times = [5, 3.5, 2.5, 0.5, -1, 4, 1.5, 0, 3]

    seen = {t: view.snapshot(t) for t in times}

    for t in reversed(times):
        assert view.snapshot(t) == seen[t] == fresh.snapshot(t)


def _destroy(node):
    """Esvazia recursivamente todo dict e lista do snapshot (pior caso de um consumidor)."""
    if isinstance(node, dict):
        for child in node.values():
            _destroy(child)
        node.clear()
    elif isinstance(node, list):
        for child in node:
            _destroy(child)
        node.clear()


def test_mutar_o_snapshot_nao_altera_os_seguintes(tmp_path):
    # Contrato mudado de proposito (#184): o snapshot devolve copias das trilhas. Antes, `tracks`
    # e `image["tracks"]` eram a lista interna do cache e mutar o retorno corrompia os seguintes.
    # Cobre tambem os dicts/listas aninhados (`track_key`, `bbox`) de `last_tracks`.
    view = _view(tmp_path)
    expected = _view(tmp_path)
    times = [0, 0.5, 1, 2.5, 3.5, 5]
    for t in times:
        _destroy(view.snapshot(t))

    for t in times:
        assert view.snapshot(t) == expected.snapshot(t)


def test_mutar_tracks_da_imagem_nao_altera_tracks_nem_o_cache(tmp_path):
    view = _view(tmp_path)
    first = view.snapshot(2.5)["cameras"][0]
    assert first["image"]["tracks"] and first["tracks"]
    assert first["image"]["tracks"] is not first["tracks"]
    first["image"]["tracks"].clear()
    first["tracks"][0]["track_key"]["local_track_id"] = -1
    first["last_tracks"][0]["bbox"].append(99)

    again = view.snapshot(2.5)["cameras"][0]
    assert len(again["image"]["tracks"]) == 2
    assert again["tracks"][0]["track_key"]["local_track_id"] != -1
    assert 99 not in again["last_tracks"][0]["bbox"]


def test_snapshot_tem_schema_e_cameras_em_ordem_de_id(tmp_path):
    snapshot = _view(tmp_path).snapshot(0.5)

    assert list(snapshot) == ["schema_version", "t", "cameras"]
    assert snapshot["schema_version"] == 2
    assert snapshot["t"] == 0.5
    assert [c["camera_id"] for c in snapshot["cameras"]] == ["cam-a", "cam-b"]
    assert list(snapshot["cameras"][0]) == [
        "camera_id",
        "floor_id",
        "segment_id",
        "status",
        "frame_index",
        "frame_t",
        "time_interval_s",
        "image",
        "tracks",
        "last_tracks",
    ]
    assert list(snapshot["cameras"][0]["image"]) == [
        "url",
        "t",
        "media_t",
        "frame_index",
        "age_s",
        "historical",
        "kind",
        "registry_sha256",
        "sequence_sha256",
        "tracks",
    ]
    json.dumps(snapshot, allow_nan=False)


def test_last_tracks_ordenado_por_id_e_tracks_mantem_ordem_do_quadro(tmp_path):
    view = _edit_cache(tmp_path, "cam-a", lambda rows: rows[0]["detections"].reverse())

    camera = view.snapshot(0.5)["cameras"][0]

    ids = lambda items: [x["track_key"]["local_track_id"] for x in items]  # noqa: E731
    assert ids(camera["tracks"]) == ids(camera["image"]["tracks"]) == [9, 1]
    assert ids(camera["last_tracks"]) == [1, 9]


def test_last_tracks_acrescenta_t_e_idade_aos_campos_da_observacao(tmp_path):
    camera = _view(tmp_path).snapshot(1.5)["cameras"][1]

    last = camera["last_tracks"][0]
    assert list(last)[-2:] == ["t", "age_s"]
    assert (last["t"], last["age_s"]) == (0.0, 1.5)
    assert last["track_key"]["local_track_id"] == 1
    assert last["bbox"] == [200.0, 0.0, 300.0, 200.0]
    assert last["cls"] == "person"


def test_limites_exatos_de_inicio_fim_e_validade_do_quadro(tmp_path):
    view = _edit_cache(tmp_path, "cam-a", lambda rows: rows.pop(1))
    status = lambda t: view.snapshot(t)["cameras"][0]["status"]  # noqa: E731

    assert status(-0.001) == "not_started"
    assert status(0) == "observed"
    assert status(0.999) == "observed"
    assert status(1) == "stale"  # t >= t_do_quadro + período
    assert status(1.999) == "stale"
    assert status(2) == "observed"
    assert status(3.999) == "observed"
    assert status(4) == "completed"  # t >= fim


def test_sem_quadro_ainda_no_inicio_e_indisponivel_sem_imagem(tmp_path):
    view = _edit_cache(tmp_path, "cam-a", lambda rows: rows.pop(0))

    camera = view.snapshot(0.5)["cameras"][0]

    assert camera["status"] == "unavailable"
    assert camera["frame_index"] is None
    assert camera["frame_t"] is None
    assert camera["time_interval_s"] is None
    assert camera["image"] is None
    assert camera["tracks"] == camera["last_tracks"] == []


def test_stale_mantem_ultima_imagem_historica_com_idade_e_ultimas_trilhas(tmp_path):
    view = _edit_cache(tmp_path, "cam-a", lambda rows: rows.pop(1))

    camera = view.snapshot(1.5)["cameras"][0]

    assert camera["frame_index"] == 0
    assert camera["image"]["historical"] is True
    assert camera["image"]["age_s"] == 1.5
    assert camera["tracks"] == []
    assert [x["age_s"] for x in camera["last_tracks"]] == [1.5, 1.5]


def test_url_da_imagem_leva_ids_quadro_e_hashes_na_ordem_do_contrato(tmp_path):
    registry = load_camera_registry(make_registry(tmp_path))
    view = ReplayView(registry)

    image = view.snapshot(2.5)["cameras"][1]["image"]

    parts = urlsplit(image["url"])
    assert parts.path == "/api/image"
    assert parse_qsl(parts.query) == [
        ("camera_id", "cam-b"),
        ("segment_id", "segment-1"),
        ("frame_index", "1"),
        ("registry_sha256", registry.manifest_sha256),
        ("sequence_sha256", registry.cameras[1].recording.manifest_sha256),
    ]


def test_video_verificado_anuncia_midia_video_na_config_e_na_imagem(tmp_path):
    path, _ = make_video_registry(tmp_path)
    view = ReplayView(load_camera_registry(path))

    assert view.config()["cameras"][0]["media_kind"] == "video"
    assert view.snapshot(1.5)["cameras"][0]["image"]["kind"] == "video"
    assert view.snapshot(1.5)["cameras"][1]["image"]["kind"] == "schematic"


@pytest.mark.parametrize("t", [True, "1", None, float("nan"), float("-inf")])
def test_tempo_invalido_e_recusado_antes_de_qualquer_camera(tmp_path, t):
    view = _view(tmp_path)

    with pytest.raises(ValueError, match="tempo do replay"):
        view.snapshot(t)


def test_tempo_inteiro_e_devolvido_como_float(tmp_path):
    snapshot = _view(tmp_path).snapshot(2)

    assert snapshot["t"] == 2.0
    assert type(snapshot["t"]) is float
