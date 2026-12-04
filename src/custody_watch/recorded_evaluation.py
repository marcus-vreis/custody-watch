"""Avaliação CPU da lógica sobre predições congeladas, sem consultar vídeo."""

from __future__ import annotations

import hashlib
import platform
import subprocess
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

from .annotations import GroundTruthEvent, match_events
from .events import Event, EventKind, EventLog
from .metrics import ScoredEvent, p_miss_at_rfa
from .orchestrator import run_session
from .recorded_predictions import RecordedSequence


def _runtime() -> dict:
    # Inclui arquivos ainda não commitados: só HEAD não identifica uma mudança local.
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    revision = None
    dirty = None
    root = Path(__file__).resolve().parents[2]
    try:
        head = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=3,
            check=True,
        )
        status = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=3,
            check=True,
        )
        revision, dirty = head.stdout.strip(), bool(status.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass  # Wheel sem checkout: o fingerprint do código continua disponível.
    return {
        "python": platform.python_version(),
        "platform": platform.system(),
        "package_version": version("custody-watch"),
        "logic_sha256": digest.hexdigest(),
        "code_revision": revision,
        "working_tree_dirty": dirty,
        "libraries": {name: version(name) for name in ("numpy", "scipy", "opencv-python")},
    }


def _split_truth(
    truth: list[GroundTruthEvent], kind: EventKind, unattended_time_s: float
) -> tuple[list[GroundTruthEvent], list[GroundTruthEvent], list[GroundTruthEvent]]:
    eligible, short, censored = [], [], []
    for event in truth:
        verdict = (
            event.sustained_for(unattended_time_s) if kind is EventKind.BAG_UNATTENDED else True
        )
        {True: eligible, False: short, None: censored}[verdict].append(event)
    return eligible, short, censored


def _unscored(
    spurious: list[Event], censored: list[GroundTruthEvent], slack_before_s: float, end_s: float
) -> list[Event]:
    # Previsões sobre um estado cujo fim não é observável ficam sem julgamento.
    return [
        event
        for event in spurious
        if any(annotation.t - slack_before_s <= event.t_start <= end_s for annotation in censored)
    ]


def _p_miss_refusal(eligible: list[GroundTruthEvent], uncertain: list[Event]) -> str | None:
    if not eligible:
        return "nenhum positivo mensurável desta classe"
    if uncertain:
        return "censura impede verificar o orçamento de falsos alarmes"
    return None


def _operating_point(
    matched: int, spurious: int, positives: int, video_minutes: float, target_rfa: float
) -> dict:
    scores = [ScoredEvent(1.0, True) for _ in range(matched)] + [
        ScoredEvent(1.0, False) for _ in range(spurious)
    ]
    point = asdict(p_miss_at_rfa(scores, video_minutes, target_rfa, total_positives=positives))
    if point["threshold"] == float("inf"):
        point["threshold"] = None  # JSON válido; aceita nenhum evento.
    return point


def _kind_metrics(
    kind: EventKind, recording: RecordedSequence, events: EventLog, duration: float
) -> dict:
    policy = recording.manifest["evaluation"]
    truth = [event for event in recording.truth if event.kind is kind]
    eligible, short, censored = _split_truth(
        truth, kind, recording.config.custody.unattended_time_s
    )
    matched = match_events(
        events,
        eligible,
        kinds={kind},
        lag_window_s=policy["lag_window_s"],
        slack_before_s=policy["slack_before_s"],
    )
    uncertain = _unscored(
        matched.spurious, censored, policy["slack_before_s"], recording.manifest["clock"]["end_s"]
    )
    spurious = [event for event in matched.spurious if event not in uncertain]
    refusal = _p_miss_refusal(eligible, uncertain)
    operating_point = None
    if refusal is None:
        operating_point = _operating_point(
            len(matched.matched),
            len(spurious),
            len(eligible),
            duration / 60.0,
            policy["target_rfa"],
        )
    return {
        "annotated": len(truth),
        "eligible": len(eligible),
        "short": len(short),
        "censored": len(censored),
        "matched": len(matched.matched),
        "missed": len(matched.missed),
        "spurious": len(spurious),
        "unscored_predictions": len(uncertain),
        "delays_s": [event.t_start - annotation.t for annotation, event in matched.matched],
        "false_alarms_per_minute": None if uncertain else len(spurious) / (duration / 60.0),
        "operating_point": operating_point,
        "p_miss_refusal": refusal,
    }


def _status(metrics: dict) -> str:
    if any(row["operating_point"] is not None for row in metrics.values()):
        return "ok"
    if any(row["eligible"] for row in metrics.values()):
        return "incomplete_annotation"
    return "no_measurable_positives"


def evaluate_recording(recording: RecordedSequence) -> dict:
    manifest = recording.manifest
    clock = manifest["clock"]
    duration = clock["end_s"] - clock["start_s"]
    result = run_session(recording.observations(), recording.plane, recording.config)
    metrics = {
        name: _kind_metrics(EventKind(name), recording, result.events, duration)
        for name in manifest["evaluation"]["kinds"]
    }
    return {
        "schema_version": 1,
        "sequence_id": manifest["sequence_id"],
        "mode": manifest["mode"],
        "source_kind": manifest["source"]["kind"],
        "status": _status(metrics),
        "duration_s": duration,
        "video_minutes": duration / 60.0,
        "frames": recording.frame_counts,
        "manifest_sha256": recording.manifest_sha256,
        "inputs": manifest,
        "source_file_verified": recording.source_verified,
        "evaluator": _runtime(),
        "resolved_config": asdict(recording.config),
        "matching_policy": "temporal_by_kind; bag/subject identities are not scored",
        "score_policy": "binary_event_presence; this is not queue ranking evaluation",
        "metrics": metrics,
        "events": [event.to_dict() for event in result.events],
        "annotations": [asdict(event) | {"kind": event.kind.value} for event in recording.truth],
    }
