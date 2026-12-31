"""Importa recortes anotados de NVIDIA/WILDTRACK como oracle, sem detector."""

from __future__ import annotations

import json
import platform
import re
import shutil
import uuid
import xml.etree.ElementTree as ET
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from .calibration import load_calibration
from .camera_registry import finite_number, load_camera_registry
from .ground_plane import GroundPlane
from .json_entrada import (
    carrega_json,
    com_origem,
    exige_campo,
    exige_lista,
    exige_objeto,
    exige_texto,
    le_texto,
)
from .multicamera_media import FrameImages
from .multicamera_view import ReplayView
from .recorded_predictions import file_digest
from .types import Point


@dataclass(frozen=True)
class SampleCamera:
    camera_id: str
    plane: GroundPlane
    position_m: Point
    source_fps: float
    width: int
    height: int


@dataclass(frozen=True)
class AnnotatedPerson:
    track_id: int
    bbox: tuple[float, float, float, float]
    world: Point


def _index(value, label):
    if type(value) is not int or value < 0:
        raise ValueError(f"{label}: esperado inteiro não negativo")
    return value


def _matrix(value):
    values = np.asarray(value, dtype=object)
    if values.shape != (3, 3):
        raise ValueError("homography: esperada matriz 3x3")
    matrix = np.array([[finite_number(v, "homography") for v in row] for row in values])
    try:
        inverse = np.linalg.inv(matrix)
    except np.linalg.LinAlgError as error:
        raise ValueError("homography: matriz singular") from error
    if not np.isfinite(inverse).all():
        raise ValueError("homography: inversa não finita")
    return inverse


def _field(row, name):
    alternate = name.replace("_", " ")
    if name in row and alternate in row and name != alternate:
        raise ValueError(f"campo ambíguo: {name}")
    return row[name] if name in row else exige_campo(row, alternate)


def _next_key(text: str, position: int, first: bool) -> int | None:
    """Posição da próxima chave, ou None se o objeto fechou ou o texto foi cortado.

    Entre pares há exatamente uma vírgula (espaço JSON ao redor); o resto é JSON inválido.
    """
    position = _skip_json_space(text, position)
    if position >= len(text) or text[position] == "}":
        return None
    if not first:
        if text[position] != ",":
            raise ValueError(_INVALID_PREFIX)
        position = _skip_json_space(text, position + 1)
        if position >= len(text) or text[position] == "}":
            return None
    if text[position] == ",":
        raise ValueError(_INVALID_PREFIX)
    return position


def _skip_json_space(text: str, position: int) -> int:
    while position < len(text) and text[position] in " \r\n\t":
        position += 1
    return position


_INVALID_PREFIX = "prefixo GT: JSON inválido (separador ou chave)"


def _skip_space(text: str, position: int) -> int:
    while position < len(text) and text[position].isspace():
        position += 1
    return position


def _read_entry(text: str, position: int, decoder: json.JSONDecoder, seen: set):
    """Próximo par chave/valor do prefixo, ou None se o objeto acabou ou o texto foi cortado.

    Recusa o que um prefixo de JSON válido não teria: vírgula ausente ou sobrando e chave
    que não é texto.
    """
    position = _next_key(text, position, first=not seen)
    if position is None:
        return None
    key, position = decoder.raw_decode(text, position)
    if not isinstance(key, str):
        raise ValueError(_INVALID_PREFIX)
    if key in seen:
        raise ValueError("frame duplicado no prefixo GT")
    seen.add(key)
    position = _skip_space(text, position)
    if position >= len(text) or text[position] != ":":
        return None
    position = _skip_space(text, position + 1)
    value, position = decoder.raw_decode(text, position)
    return key, value, position


def read_nvidia_prefix(path: Path, frame_ids: list[int]) -> dict:
    """Extrai somente frames completos de um prefixo; não verifica o JSON integral."""
    text = le_texto(path, cortado=True)
    with com_origem(path):
        return _prefix_frames(text, frame_ids)


def _prefix_frames(text: str, frame_ids: list[int]) -> dict:
    decoder = json.JSONDecoder()
    position = len(text) - len(text.lstrip())
    if position >= len(text) or text[position] != "{":
        raise ValueError("prefixo GT: esperado objeto JSON")
    position += 1
    wanted = {str(i) for i in frame_ids}
    found, seen = {}, set()
    try:
        while (entry := _read_entry(text, position, decoder, seen)) is not None:
            key, value, position = entry
            if key in wanted:
                if not isinstance(value, list):
                    raise ValueError("frame GT: esperada lista")
                found[key] = value
            if found.keys() == wanted:
                return found
    except json.JSONDecodeError:
        pass
    except RecursionError:
        raise ValueError("JSON aninhado demais") from None
    raise ValueError("prefixo GT incompleto para os frames solicitados")


def _bbox(values):
    if not isinstance(values, (list, tuple)) or len(values) != 4:
        raise ValueError("bbox: esperadas quatro coordenadas")
    box = tuple(finite_number(v, "bbox") for v in values)
    if box[2] <= box[0] or box[3] <= box[1]:
        raise ValueError("bbox: área não positiva")
    return box


def _attributes(sensor: dict) -> dict:
    values = {}
    for index, value in enumerate(exige_lista(exige_campo(sensor, "attributes"), "attributes")):
        label = f"attributes[{index}]"
        item = exige_objeto(value, label)
        name = exige_texto(exige_campo(item, "name", f"{label}."), f"{label}.name")
        values[name] = exige_campo(item, "value", f"{label}.")
    return values


def _attribute(attrs: dict, name: str, convert):
    """A fonte publica os números como texto; número JSON também serve, booleano não."""
    value = exige_campo(attrs, name, "attributes.")
    try:
        if type(value) in (str, int, float):
            return convert(value)
    except (ValueError, OverflowError):
        pass
    raise ValueError(f"attributes.{name}: esperado número finito, recebido {value!r:.40}")


def nvidia_camera(sensor: dict) -> SampleCamera:
    camera_id = exige_campo(sensor, "id")
    if not isinstance(camera_id, str) or not re.fullmatch(r"Camera_\d{4}", camera_id):
        raise ValueError("id: esperado Camera_NNNN")
    attrs = _attributes(sensor)
    fps = finite_number(_attribute(attrs, "fps", float), "fps da fonte")
    width, height = _attribute(attrs, "frameWidth", int), _attribute(attrs, "frameHeight", int)
    if fps <= 0 or min(width, height) <= 0:
        raise ValueError("dimensões/fps da fonte precisam ser positivos")
    coordinates = exige_objeto(exige_campo(sensor, "coordinates"), "coordinates")
    return SampleCamera(
        camera_id,
        GroundPlane(_matrix(exige_campo(sensor, "homography"))),
        Point(
            *(
                finite_number(exige_campo(coordinates, axis, "coordinates."), "coordinates")
                for axis in ("x", "y")
            )
        ),
        fps,
        width,
        height,
    )


def _nvidia_person(row: dict, camera_id: str) -> AnnotatedPerson | None:
    """A pessoa anotada, ou None se o objeto é de outra classe ou esta câmera não o vê."""
    if exige_texto(_field(row, "object_type"), "object type").lower() != "person":
        return None
    views = exige_objeto(_field(row, "2d_bounding_box_visible"), "2d bounding box visible")
    if camera_id not in views:
        return None
    location = _field(row, "3d_location")
    if not isinstance(location, list) or len(location) != 3:
        raise ValueError("3d location: esperado vetor de três valores")
    return AnnotatedPerson(
        _index(_field(row, "object_id"), "object id"),
        _bbox(views[camera_id]),
        Point(*(finite_number(v, "3d location") for v in location[:2])),
    )


def nvidia_observations(rows: list, camera_id: str) -> list[AnnotatedPerson]:
    people = []
    for index, row in enumerate(rows):
        label = f"objeto[{index}]"
        exige_objeto(row, label)
        with com_origem(label):
            person = _nvidia_person(row, camera_id)
        if person is not None:
            people.append(person)
    if len({person.track_id for person in people}) != len(people):
        raise ValueError("object id duplicado")
    return people


def wildtrack_position(position_id: int) -> Point:
    position_id = _index(position_id, "positionID")
    if position_id >= 480 * 1440:
        raise ValueError("positionID fora da grade WILDTRACK")
    return Point(
        (-300 + 2.5 * (position_id % 480)) / 100, (-900 + 2.5 * (position_id // 480)) / 100
    )


def _wildtrack_intrinsic(path: Path) -> np.ndarray:
    try:
        storage = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    except (cv2.error, SystemError):  # o construtor embrulha o erro de parse em SystemError
        raise ValueError("XML malformado") from None
    try:
        if not storage.isOpened():
            raise ValueError("arquivo ausente ou ilegível")
        node = storage.getNode("camera_matrix")
        if node.empty():
            raise ValueError("camera_matrix: campo obrigatório ausente")
        try:
            matrix = node.mat()
        except cv2.error:
            matrix = None
    finally:
        storage.release()
    if matrix is None or matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("camera_matrix: esperada matriz 3x3 de números finitos")
    return matrix


def _wildtrack_vector(xml: ET.Element, name: str) -> np.ndarray:
    text = xml.findtext(name)
    if text is None:
        raise ValueError(f"{name}: campo obrigatório ausente")
    try:
        values = np.array([float(v) for v in text.split()])
    except ValueError:
        values = np.empty(0)
    if values.shape != (3,) or not np.isfinite(values).all():
        raise ValueError(f"{name}: esperados três números finitos")
    return values


def _wildtrack_extrinsic(path: Path) -> tuple[np.ndarray, np.ndarray]:
    try:
        xml = ET.parse(path).getroot()
    except (ET.ParseError, LookupError) as error:  # LookupError: encoding declarado desconhecido
        raise ValueError(f"XML malformado: {error}") from None
    rotation, _ = cv2.Rodrigues(_wildtrack_vector(xml, "rvec"))
    return rotation, _wildtrack_vector(xml, "tvec")


def wildtrack_camera(root: Path, camera_id: str) -> SampleCamera:
    if camera_id not in [f"C{i}" for i in range(1, 8)]:
        raise ValueError("camera_id: esperado C1 a C7")
    index = int(camera_id[1:]) - 1
    name = f"CVLab{index + 1}" if index < 4 else f"IDIAP{index - 3}"
    calibrations = root / "calibrations"
    intrinsic_path = calibrations / "intrinsic_zero" / f"intr_{name}.xml"
    with com_origem(intrinsic_path):
        intrinsic = _wildtrack_intrinsic(intrinsic_path)
    extrinsic_path = calibrations / "extrinsic" / f"extr_{name}.xml"
    with com_origem(extrinsic_path):
        rotation, translation = _wildtrack_extrinsic(extrinsic_path)
    # K[R1 R2 t] projeta chão em cm para pixels. A inversa precisa virar metros.
    world_to_pixel = intrinsic @ np.column_stack((rotation[:, :2], translation))
    with com_origem(f"{intrinsic_path} e {extrinsic_path}"):
        inverse = np.diag([0.01, 0.01, 1.0]) @ _matrix(world_to_pixel.tolist())
    center = -rotation.T @ translation / 100
    return SampleCamera(
        camera_id, GroundPlane(inverse), Point(float(center[0]), float(center[1])), 10, 1920, 1080
    )


def _wildtrack_box(row: dict, view_index: int) -> list:
    """As quatro coordenadas da vista pedida, que aparece exatamente uma vez."""
    boxes = []
    for index, view in enumerate(exige_lista(exige_campo(row, "views"), "views")):
        label = f"views[{index}]"
        exige_objeto(view, label)
        number = _index(exige_campo(view, "viewNum", f"{label}."), f"{label}.viewNum")
        if number == view_index:
            keys = ("xmin", "ymin", "xmax", "ymax")
            boxes.append([exige_campo(view, key, f"{label}.") for key in keys])
    if len(boxes) != 1:
        raise ValueError("viewNum ausente ou duplicado")
    return boxes[0]


def _wildtrack_person(row: dict, view_index: int) -> AnnotatedPerson | None:
    """A pessoa anotada, ou None se esta vista não a enxerga."""
    box = _wildtrack_box(row, view_index)
    if box == [-1, -1, -1, -1]:
        return None
    return AnnotatedPerson(
        _index(exige_campo(row, "personID"), "personID"),
        _bbox(box),
        wildtrack_position(exige_campo(row, "positionID")),
    )


def wildtrack_observations(rows: list, view_index: int) -> list[AnnotatedPerson]:
    people = []
    for index, row in enumerate(rows):
        label = f"pessoa[{index}]"
        exige_objeto(row, label)
        with com_origem(label):
            person = _wildtrack_person(row, view_index)
        if person is not None:
            people.append(person)
    if len({person.track_id for person in people}) != len(people):
        raise ValueError("personID duplicado")
    return people


def read_wildtrack_frame(path: Path) -> list:
    """As pessoas anotadas de um quadro; `wildtrack_observations` confere cada uma."""
    return exige_lista(carrega_json(le_texto(path), path), str(path))


def _write(path: Path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _reference(path: Path):
    return {"path": path.name, "size_bytes": path.stat().st_size, "sha256": file_digest(path)}


def _calibration(camera: SampleCamera) -> dict:
    points = [
        (camera.width * x, camera.height * y)
        for x, y in [(0.25, 0.55), (0.75, 0.55), (0.25, 0.95), (0.75, 0.95)]
    ]
    return {
        "camera": camera.camera_id,
        "note": (
            "Correspondências algébricas derivadas da calibração publicada. "
            "Resíduo verifica conversão numérica; não mede precisão física."
        ),
        "correspondences": [
            {"pixel": list(pixel), "world": [point.x, point.y]}
            for pixel in points
            for point in [camera.plane.project(*pixel)]
        ],
    }


def _stats(values):
    return {
        "count": len(values),
        "median_m": float(np.median(values)) if values else None,
        "p95_m": float(np.quantile(values, 0.95)) if values else None,
        "max_m": max(values, default=None),
    }


@dataclass(frozen=True)
class _Request:
    dataset: str
    source: Path
    output: Path
    frame_ids: list[int]
    stride: int
    code_revision: str


class _Errors:
    """Desvios base da bbox x posição anotada de uma câmera, com e sem bbox na borda."""

    def __init__(self):
        self.all: list[float] = []
        self.unclipped: list[float] = []
        self.rows: list[dict] = []


def _validate_request(dataset: str, frame_ids: list[int], camera_ids: list[str]) -> int:
    if dataset not in ("nvidia", "wildtrack"):
        raise ValueError("dataset não suportado")
    if len(frame_ids) < 2 or any(type(i) is not int or i < 0 for i in frame_ids):
        raise ValueError("frames: esperados ao menos dois índices não negativos")
    stride = frame_ids[1] - frame_ids[0]
    if stride <= 0 or any(
        b - a != stride for a, b in zip(frame_ids[:-1], frame_ids[1:], strict=True)
    ):
        raise ValueError("frames: a amostragem precisa ser crescente e uniforme")
    if len(camera_ids) < 2 or len(set(camera_ids)) != len(camera_ids):
        raise ValueError("cameras: esperadas ao menos duas câmeras distintas")
    return stride


def _nvidia_cameras(data: dict, camera_ids: list[str]) -> list[SampleCamera]:
    by_id = {}
    for index, item in enumerate(exige_lista(exige_campo(data, "sensors"), "sensors")):
        label = f"sensors[{index}]"
        exige_objeto(item, label)
        by_id[exige_texto(exige_campo(item, "id", f"{label}."), f"{label}.id")] = item
    cameras = []
    for camera_id in camera_ids:
        if camera_id not in by_id:
            raise ValueError(f"sensors: câmera {camera_id} ausente")
        with com_origem(camera_id):
            cameras.append(nvidia_camera(by_id[camera_id]))
    return cameras


def _nvidia_frame(truth: dict, frame_id: int, camera_id: str) -> list[AnnotatedPerson]:
    label = f"frame {frame_id}"
    if str(frame_id) not in truth:
        raise ValueError(f"{label} ausente")
    rows = exige_lista(truth[str(frame_id)], label)
    with com_origem(label):
        return nvidia_observations(rows, camera_id)


def _load_nvidia(source: Path, frame_ids: list[int], camera_ids: list[str], inputs: set):
    calibration_path = source / "calibration.json"
    calibration = carrega_json(le_texto(calibration_path), calibration_path)
    exige_objeto(calibration, str(calibration_path))
    with com_origem(calibration_path):
        cameras = _nvidia_cameras(calibration, camera_ids)
    truth_path = source / "ground_truth.prefix.json.part"
    if truth_path.is_file():
        truth = read_nvidia_prefix(truth_path, frame_ids)
    else:
        truth_path = source / "ground_truth.json"
        truth = carrega_json(le_texto(truth_path), truth_path)
        exige_objeto(truth, str(truth_path))
    with com_origem(truth_path):
        observations = {
            c.camera_id: [_nvidia_frame(truth, i, c.camera_id) for i in frame_ids] for c in cameras
        }
    inputs.update([calibration_path, truth_path])
    return cameras, observations


def _wildtrack_frame(path: Path, rows: list, view_index: int) -> list[AnnotatedPerson]:
    with com_origem(path):
        return wildtrack_observations(rows, view_index)


def _load_wildtrack(source: Path, frame_ids: list[int], camera_ids: list[str], inputs: set):
    cameras = [wildtrack_camera(source, c) for c in camera_ids]
    truth_files = [source / "annotations_positions" / f"{i:08d}.json" for i in frame_ids]
    truth = [(path, read_wildtrack_frame(path)) for path in truth_files]
    observations = {
        c.camera_id: [
            _wildtrack_frame(path, rows, int(c.camera_id[1:]) - 1) for path, rows in truth
        ]
        for c in cameras
    }
    inputs.update(truth_files)
    inputs.update(path for path in (source / "calibrations").rglob("*.xml"))
    return cameras, observations


def _open_capture(video: Path, camera: SampleCamera, inputs: set):
    capture = cv2.VideoCapture(str(video))
    inputs.add(video)
    if not capture.isOpened() or abs(capture.get(cv2.CAP_PROP_FPS) - camera.source_fps) > 0.001:
        capture.release()
        raise ValueError("vídeo ausente ou fps diverge da calibração")
    return capture


def _decoded_frame(capture, original: int):
    if not capture.set(cv2.CAP_PROP_POS_FRAMES, original):
        raise ValueError("decoder não aceitou busca por índice")
    ok, image = capture.read()
    position = finite_number(capture.get(cv2.CAP_PROP_POS_FRAMES), "índice do decoder")
    if not ok or abs(position - original - 1) > 0.5:
        raise ValueError("decoder não confirmou o quadro da anotação")
    return image


def _source_image(request: _Request, camera: SampleCamera, original: int, capture, inputs: set):
    if capture is None:
        path = request.source / "Image_subsets" / camera.camera_id / f"{original:08d}.png"
        inputs.add(path)
        return cv2.imread(str(path))
    return _decoded_frame(capture, original)


def _write_video(
    request: _Request, camera: SampleCamera, video: Path, fps: float, capture, inputs: set
):
    writer = cv2.VideoWriter(
        str(video), cv2.VideoWriter_fourcc(*"MJPG"), fps, (camera.width, camera.height)
    )
    try:
        if not writer.isOpened():
            raise ValueError("codec MJPG indisponível")
        for original in request.frame_ids:
            image = _source_image(request, camera, original, capture, inputs)
            if image is None or image.shape[:2] != (camera.height, camera.width):
                raise ValueError("imagem ausente ou dimensões divergentes")
            writer.write(image)
    finally:
        writer.release()
        if capture is not None:
            capture.release()


def _project_person(
    camera: SampleCamera, plane: GroundPlane, person: AnnotatedPerson, source_frame: int, errors
) -> dict:
    point = plane.foot_point(person.bbox)
    error = finite_number(point.distance_to(person.world), "desvio de projeção")
    errors.all.append(error)
    x1, y1, x2, y2 = person.bbox
    clipped = x1 <= 0 or y1 <= 0 or x2 >= camera.width - 1 or y2 >= camera.height - 1
    if not clipped:
        errors.unclipped.append(error)
    errors.rows.append(
        {
            "camera_id": camera.camera_id,
            "source_frame": source_frame,
            "annotation_id": person.track_id,
            "error_m": error,
            "bbox_at_boundary": clipped,
        }
    )
    return {
        "track_id": person.track_id,
        "cls": "person",
        "bbox": list(person.bbox),
        "touches_bottom": y2 >= camera.height - 1,
    }


def _prediction_rows(
    request: _Request, camera: SampleCamera, plane: GroundPlane, people_by_frame: list, fps: float
):
    errors, rows = _Errors(), []
    for index, people in enumerate(people_by_frame):
        detections = [
            _project_person(camera, plane, person, request.frame_ids[index], errors)
            for person in people
        ]
        rows.append(
            {
                "schema_version": 1,
                "frame_index": index,
                "t": index / fps,
                "status": "observed",
                "detections": detections,
            }
        )
    return rows, errors


def _redistribution(dataset: str) -> str:
    if dataset == "nvidia":
        return "CC BY 4.0"
    return "Não redistribuído; condições de reutilização a confirmar na fonte WILDTRACK"


def _producer(request: _Request) -> dict:
    return {
        "code_revision": request.code_revision,
        "detector": "oracle: anotações publicadas; sem detector",
        "tracker": "IDs anotados; sem associação calculada",
        "weights_sha256": None,
        "environment": {
            "importer_sha256": file_digest(Path(__file__)),
            "python": platform.python_version(),
            "opencv": cv2.__version__,
            "numpy": np.__version__,
        },
        "command": [
            "import_multicamera_sample",
            request.dataset,
            "--frames",
            ",".join(map(str, request.frame_ids)),
        ],
        "seeds": {},
    }


def _manifest(request: _Request, camera: SampleCamera, folder: Path, fps: float) -> dict:
    return {
        "schema_version": 1,
        "sequence_id": f"{request.dataset}-{camera.camera_id}",
        "mode": "oracle",
        "source": {
            "kind": "video",
            "origin": (
                f"{request.dataset}; câmera {camera.camera_id}; "
                f"quadros originais {request.frame_ids}; derivado MJPG"
            ),
            "redistribution": _redistribution(request.dataset),
            "file": _reference(folder / "sample.avi"),
        },
        "predictions": {**_reference(folder / "predictions.jsonl"), "provenance": "ground_truth"},
        "config": _reference(folder / "config.json"),
        "annotations": _reference(folder / "annotations.json"),
        "geometry": {"kind": "calibration", "file": _reference(folder / "calibration.json")},
        "clock": {
            "fps": fps,
            "start_s": 0.0,
            "end_s": (len(request.frame_ids) - 1) / fps,
            "frame_count": len(request.frame_ids),
        },
        "classes": ["person"],
        "producer": _producer(request),
        "evaluation": {
            "kinds": ["bag_unattended"],
            "lag_window_s": 0,
            "slack_before_s": 0,
            "target_rfa": 0,
        },
    }


def _registry_camera(request: _Request, camera: SampleCamera, manifest_path: Path) -> dict:
    return {
        "camera_id": camera.camera_id,
        "floor_id": "ground",
        "segment_id": "sample-1",
        "position_m": [camera.position_m.x, camera.position_m.y],
        "coverage_m": None,
        "projection_frame_id": f"{request.dataset}-ground-m",
        "recording": {
            **_reference(manifest_path),
            "path": f"{camera.camera_id}/manifest.json",
        },
        "clock": {
            "offset_s": request.frame_ids[0] / camera.source_fps,
            "uncertainty_s": None,
            "method": "Sincronização declarada pelo dataset; limite de erro não fornecido.",
        },
    }


def _camera_report(camera: SampleCamera, errors: _Errors) -> dict:
    return {
        "camera_id": camera.camera_id,
        "observations": len(errors.all),
        "bbox_foot_to_world_annotation": _stats(errors.all),
        "bbox_foot_to_world_annotation_unclipped": _stats(errors.unclipped),
    }


def _import_camera(request: _Request, camera: SampleCamera, people_by_frame: list, inputs: set):
    """Grava vídeo, calibração, predições e manifesto de uma câmera."""
    folder = request.output / camera.camera_id
    folder.mkdir()
    fps = camera.source_fps / request.stride
    original_video = request.source / f"{camera.camera_id}.mp4"
    capture = None
    if request.dataset == "nvidia":
        capture = _open_capture(original_video, camera, inputs)
    _write_video(request, camera, folder / "sample.avi", fps, capture, inputs)
    _write(folder / "calibration.json", _calibration(camera))
    plane = load_calibration(folder / "calibration.json").plane
    rows, errors = _prediction_rows(request, camera, plane, people_by_frame, fps)
    (folder / "predictions.jsonl").write_text(
        "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows),
        encoding="utf-8",
        newline="\n",
    )
    _write(folder / "config.json", {})
    _write(
        folder / "annotations.json",
        {"session": f"{request.dataset}-{camera.camera_id}", "events": []},
    )
    manifest_path = folder / "manifest.json"
    _write(manifest_path, _manifest(request, camera, folder, fps))
    return _registry_camera(request, camera, manifest_path), _camera_report(camera, errors), errors


def _write_registry(request: _Request, registry_cameras: list):
    _write(
        request.output / "registry.json",
        {
            "schema_version": 1,
            "site_id": f"{request.dataset}-public-sample",
            "floors": [
                {
                    "floor_id": "ground",
                    "coordinate_frame": {
                        "frame_id": f"{request.dataset}-ground-m",
                        "unit": "m",
                        "origin": "Origem da calibração publicada",
                        "x_axis": "X do dataset",
                        "y_axis": "Y do dataset",
                    },
                }
            ],
            "cameras": registry_cameras,
        },
    )


def _verify_integration(request: _Request, camera: SampleCamera):
    """Carrega o registro importado e decodifica o primeiro e o último quadro de cada câmera."""
    registry = load_camera_registry(request.output / "registry.json")
    images = FrameImages(registry)
    view = ReplayView(registry)
    for item in registry.cameras:
        for index in (0, len(request.frame_ids) - 1):
            images.get(item.camera_id, "sample-1", index)
    end_t = (len(request.frame_ids) - 1) / (camera.source_fps / request.stride) + request.frame_ids[
        0
    ] / camera.source_fps
    view.snapshot(end_t)


def _report(
    request: _Request, source_revision: str | None, camera: SampleCamera, reports: list, inputs: set
) -> dict:
    return {
        "dataset": request.dataset,
        "source_revision": source_revision,
        "importer_sha256": file_digest(Path(__file__)),
        "code_revision": request.code_revision,
        "runs": 1,
        "selection": "Quadros e câmeras explícitos; recorte de conveniência, não aleatório.",
        "mode": "oracle",
        "integration_status": "passed",
        "frames_per_camera": len(request.frame_ids),
        "source_frame_ids": request.frame_ids,
        "source_fps": camera.source_fps,
        "sample_fps": camera.source_fps / request.stride,
        "cameras": reports,
        "detector_validated": False,
        "identity_association_validated": False,
        "custody_validated": False,
        "physical_calibration_accuracy_validated": False,
        "limitations": [
            "Somente pessoas anotadas; nenhuma anotação de posse/bagagem importada.",
            "Desvio entre base da bbox e posição anotada mistura convenções/oclusão "
            "e calibração; não é erro puro da calibração.",
            "Correspondências da calibração foram geradas algebricamente, não medidas no ambiente.",
            "Recorte pequeno em oracle; não mede detecção, tracking aprendido "
            "ou redução de furtos.",
        ],
        "inputs": [
            {
                "path": relative,
                "size_bytes": path.stat().st_size,
                "sha256": file_digest(path),
            }
            for relative, path in sorted(
                (path.relative_to(request.source).as_posix(), path) for path in inputs
            )
        ],
    }


def build_sample(
    dataset: str,
    source: Path,
    output: Path,
    frame_ids: list[int],
    camera_ids: list[str],
    *,
    code_revision: str,
    source_revision: str | None = None,
) -> dict:
    if output.exists():
        raise ValueError("output já existe; escolha outro diretório")
    stride = _validate_request(dataset, frame_ids, camera_ids)
    request = _Request(dataset, source, output, frame_ids, stride, code_revision)
    inputs: set[Path] = set()
    load = _load_nvidia if dataset == "nvidia" else _load_wildtrack
    cameras, observations = load(source, frame_ids, camera_ids, inputs)
    if len({camera.source_fps for camera in cameras}) != 1:
        raise ValueError("fps diferentes exigem outro protocolo de sincronização")
    return _build_atomically(request, source_revision, cameras, observations, inputs)


def _build_atomically(request, source_revision, cameras, observations, inputs) -> dict:
    """Monta tudo ao lado do destino e só o renomeia no fim; falha não deixa saída parcial."""
    output = request.output
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_name(f".{output.name}.{uuid.uuid4().hex}.tmp")
    staging.mkdir()
    try:
        report = _build_into(
            replace(request, output=staging), source_revision, cameras, observations, inputs
        )
        staging.rename(output)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return report


def _build_into(request, source_revision, cameras, observations, inputs) -> dict:
    output = request.output
    registry_cameras, reports, error_rows = [], [], []
    for camera in cameras:
        registry_camera, report, errors = _import_camera(
            request, camera, observations[camera.camera_id], inputs
        )
        registry_cameras.append(registry_camera)
        reports.append(report)
        error_rows.extend(errors.rows)
    _write_registry(request, registry_cameras)
    _verify_integration(request, cameras[0])
    _write(output / "projection-errors.json", error_rows)
    report = _report(request, source_revision, cameras[0], reports, inputs)
    _write(output / "validation.json", report)
    return report
