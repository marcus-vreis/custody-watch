"""Snapshots sem estado para buscar para frente ou para trás no laboratório."""

from __future__ import annotations

from bisect import bisect_right
from copy import deepcopy
from dataclasses import asdict
from urllib.parse import urlencode

from .camera_registry import CameraRecording, CameraRegistry, finite_number
from .multicamera_replay import SynchronizedFrame, frame_to_dict


def media_kind(camera: CameraRecording) -> str:
    if camera.recording.manifest["source"]["kind"] == "synthetic":
        return "schematic"
    return "video" if camera.recording.source_verified else "unavailable"


def _xy(point):
    return None if point is None else [point.x, point.y]


def _track_history(observed) -> dict[int, tuple[list[float], list[dict]]]:
    history: dict[int, tuple[list[float], list[dict]]] = {}
    for row in observed:
        for track in row["tracks"]:
            times, values = history.setdefault(track["track_key"]["local_track_id"], ([], []))
            times.append(row["t"])
            values.append(track)
    return history


class _CameraTimeline:
    def __init__(self, camera: CameraRecording, registry_sha256: str):
        self.camera = camera
        self.registry_sha256 = registry_sha256
        clock = camera.recording.manifest["clock"]
        self.period = finite_number(1 / clock["fps"], "período do replay")
        self.start = camera.clock.global_time(clock["start_s"])
        self.end = finite_number(
            camera.clock.global_time(clock["end_s"]) + self.period, "fim do replay"
        )
        self.rows = tuple(
            frame_to_dict(
                SynchronizedFrame(
                    camera, frame, camera.clock.global_time(frame.t), camera.clock.interval(frame.t)
                )
            )
            for frame in camera.recording.frames
        )
        self.times = tuple(row["t"] for row in self.rows)
        self.observed = tuple(row for row in self.rows if row["status"] == "observed")
        self.observed_times = tuple(row["t"] for row in self.observed)
        self.track_history = _track_history(self.observed)

    def _status(self, t: float, row) -> str:
        if t < self.start:
            return "not_started"
        if t >= self.end:
            return "completed"
        if row is None:
            return "unavailable"
        if row["status"] == "missing":
            return "missing"
        if t >= row["t"] + self.period:
            return "stale"
        return "observed"

    def _last_tracks(self, t: float) -> list[dict]:
        """Última observação de cada trilha até `t`, ordenada pelo id local."""
        last_tracks = []
        for key in sorted(self.track_history):
            times, tracks = self.track_history[key]
            last = bisect_right(times, t) - 1
            if last >= 0:
                last_tracks.append(
                    {
                        **deepcopy(tracks[last]),
                        "t": times[last],
                        "age_s": finite_number(t - times[last], "idade da observação"),
                    }
                )
        return last_tracks

    def _image(self, t: float, status: str) -> dict | None:
        """Último quadro observado até `t`; histórico quando o quadro atual não é observado."""
        camera = self.camera
        observed_index = bisect_right(self.observed_times, t) - 1
        kind = media_kind(camera)
        if observed_index < 0 or kind == "unavailable" or status == "not_started":
            return None
        observed = self.observed[observed_index]
        query = urlencode(
            {
                "camera_id": camera.camera_id,
                "segment_id": camera.segment_id,
                "frame_index": observed["frame_index"],
                "registry_sha256": self.registry_sha256,
                "sequence_sha256": camera.recording.manifest_sha256,
            }
        )
        return {
            "url": f"/api/image?{query}",
            "t": observed["t"],
            "media_t": observed["media_t"],
            "frame_index": observed["frame_index"],
            "age_s": finite_number(t - observed["t"], "idade da imagem"),
            "historical": status != "observed",
            "kind": kind,
            "registry_sha256": self.registry_sha256,
            "sequence_sha256": camera.recording.manifest_sha256,
            "tracks": deepcopy(observed["tracks"]),
        }

    def snapshot(self, t: float) -> dict:
        camera = self.camera
        index = bisect_right(self.times, t) - 1
        row = None if index < 0 else self.rows[index]
        status = self._status(t, row)
        last_tracks = self._last_tracks(t) if status != "not_started" else []
        image = self._image(t, status)
        return {
            "camera_id": camera.camera_id,
            "floor_id": camera.floor_id,
            "segment_id": camera.segment_id,
            "status": status,
            "frame_index": None if row is None else row["frame_index"],
            "frame_t": None if row is None else row["t"],
            "time_interval_s": None if row is None else deepcopy(row["time_interval_s"]),
            "image": image,
            "tracks": deepcopy(row["tracks"]) if row is not None and status == "observed" else [],
            "last_tracks": last_tracks,
        }


class ReplayView:
    def __init__(self, registry: CameraRegistry):
        self.registry = registry
        self._cameras = tuple(
            _CameraTimeline(camera, registry.manifest_sha256)
            for camera in sorted(registry.cameras, key=lambda camera: camera.camera_id)
        )

    def config(self) -> dict:
        registry = self.registry
        return {
            "schema_version": 2,
            "registry_sha256": registry.manifest_sha256,
            "site_id": registry.site_id,
            "position_method": "unverified_bbox_bottom_projection",
            "floors": [asdict(floor) for floor in registry.floors],
            "timeline": {
                "start_s": finite_number(
                    min(c.start - c.period for c in self._cameras), "início do replay"
                ),
                "end_s": max(c.end for c in self._cameras),
                "step_s": 0.05,
            },
            "cameras": [
                {
                    "camera_id": c.camera_id,
                    "floor_id": c.floor_id,
                    "segment_id": c.segment_id,
                    "sequence_sha256": c.recording.manifest_sha256,
                    "position_m": _xy(c.position_m),
                    "coverage_m": None if c.coverage_m is None else [_xy(p) for p in c.coverage_m],
                    "projection_frame_id": c.projection_frame_id,
                    "clock": asdict(c.clock),
                    "source_kind": c.recording.manifest["source"]["kind"],
                    "mode": c.recording.manifest["mode"],
                    "provenance": c.recording.manifest["predictions"]["provenance"],
                    "media_kind": media_kind(c),
                }
                for c in (item.camera for item in self._cameras)
            ],
        }

    def snapshot(self, t: float) -> dict:
        t = finite_number(t, "tempo do replay")
        return {
            "schema_version": 2,
            "t": t,
            "cameras": [camera.snapshot(t) for camera in self._cameras],
        }
