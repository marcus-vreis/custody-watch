"""Descarte controlado de quadros sobre predições gravadas (#57).

O descarte marca o quadro como ausente: o relógio original e o `dt` entre as
observações restantes são preservados, nenhuma caixa é repetida e a ausência
não vira "detector que não achou nada". O replay usa detecções congeladas e,
portanto, não reproduz como detector/tracker reagiriam a outra taxa de entrada.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, replace

from custody_watch.recorded_evaluation import evaluate_recording
from custody_watch.recorded_predictions import RecordedFrame, RecordedSequence

COST_PROXY_NOTE = (
    "proxy de custo: quadros observados que a política não entregaria ao detector; "
    "não é medida de tempo nem speedup de hardware"
)
FROZEN_REPLAY_NOTE = (
    "replay com detecções congeladas: não reproduz mudanças internas do "
    "detector/tracker sob outra taxa de entrada"
)


@dataclass(frozen=True)
class SamplingPolicy:
    kind: str  # full | uniform | window | burst
    step: int = 1
    start_s: float = 0.0
    end_s: float = 0.0
    burst_len: int = 1
    start_prob: float = 0.0
    seed: int | None = None

    @property
    def name(self) -> str:
        if self.kind == "full":
            return "full"
        if self.kind == "uniform":
            return f"uniform:{self.step}"
        if self.kind == "window":
            return f"window:{self.start_s:g}:{self.end_s:g}"
        return f"burst:{self.burst_len}:{self.start_prob:g}:{self.seed}"


def _parse_uniform(args: list[str]) -> SamplingPolicy:
    step = int(args[0])
    if step < 1:
        raise ValueError("passo deve ser >= 1")
    return SamplingPolicy("uniform", step=step)


def _parse_window(args: list[str]) -> SamplingPolicy:
    start, end = float(args[0]), float(args[1])
    if not 0.0 <= start < end:
        raise ValueError("janela exige 0 <= ini < fim")
    return SamplingPolicy("window", start_s=start, end_s=end)


def _parse_burst(args: list[str]) -> SamplingPolicy:
    length, prob, seed = int(args[0]), float(args[1]), int(args[2])
    if length < 1 or not 0.0 <= prob <= 1.0:
        raise ValueError("rajada exige LEN >= 1 e 0 <= PROB <= 1")
    return SamplingPolicy("burst", burst_len=length, start_prob=prob, seed=seed)


_POLICY_PARSERS = {
    "uniform": (1, _parse_uniform),
    "window": (2, _parse_window),
    "burst": (3, _parse_burst),
}


def parse_policy(text: str) -> SamplingPolicy:
    """`full`, `uniform:N`, `window:INI:FIM` (s) ou `burst:LEN:PROB:SEED`."""
    kind, *args = text.split(":")
    try:
        if kind == "full" and not args:
            return SamplingPolicy("full")
        arity, parser = _POLICY_PARSERS.get(kind, (None, None))
        if parser is not None and len(args) == arity:
            return parser(args)
    except ValueError as error:
        raise ValueError(f"política inválida {text!r}: {error}") from error
    raise ValueError(
        f"política inválida {text!r}: use full, uniform:N, window:INI:FIM ou burst:LEN:PROB:SEED"
    )


def _dropped_indexes(frames: list[RecordedFrame], policy: SamplingPolicy) -> set[int]:
    """Índices (de `frame_index`) dos quadros observados que a política descarta."""
    observed = [frame for frame in frames if frame.status == "observed"]
    if policy.kind == "uniform":
        return {f.frame_index for i, f in enumerate(observed) if i % policy.step}
    if policy.kind == "window":
        return {f.frame_index for f in observed if policy.start_s <= f.t < policy.end_s}
    if policy.kind == "burst":
        rng = random.Random(policy.seed)
        dropped: set[int] = set()
        remaining = 0
        for frame in observed:
            if remaining == 0 and rng.random() < policy.start_prob:
                remaining = policy.burst_len
            if remaining:
                dropped.add(frame.frame_index)
                remaining -= 1
        return dropped
    return set()


def apply_policy(recording: RecordedSequence, policy: SamplingPolicy) -> RecordedSequence:
    dropped = _dropped_indexes(list(recording.frames), policy)
    frames = tuple(
        replace(frame, status="missing", detections=()) if frame.frame_index in dropped else frame
        for frame in recording.frames
    )
    return replace(recording, frames=frames)


def _summary(metrics: dict, baseline: dict | None) -> dict:
    row = {
        key: metrics[key]
        for key in ("eligible", "matched", "missed", "spurious", "unscored_predictions")
    }
    row["delays_s"] = metrics["delays_s"]
    row["p_miss_refusal"] = metrics["p_miss_refusal"]
    if baseline is not None:
        row["matched_in_full_but_not_here"] = max(0, baseline["matched"] - metrics["matched"])
    return row


def evaluate_policies(recording: RecordedSequence, policies: list[SamplingPolicy]) -> dict:
    """Uma sequência por relatório; `full` entra sempre como linha de base pareada."""
    ordered = [SamplingPolicy("full")] + [p for p in policies if p.kind != "full"]
    full_counts = recording.frame_counts
    baseline: dict | None = None
    rows = []
    for policy in ordered:
        sampled = apply_policy(recording, policy)
        report = evaluate_recording(sampled)
        counts = sampled.frame_counts
        row = {
            "policy": policy.name,
            "seed": policy.seed,
            "frames": counts,
            "observed_retention": (
                counts["observed"] / full_counts["observed"] if full_counts["observed"] else None
            ),
            "detector_calls_avoided_proxy": full_counts["observed"] - counts["observed"],
            "status": report["status"],
            "metrics": {
                kind: _summary(metrics, None if baseline is None else baseline[kind])
                for kind, metrics in report["metrics"].items()
            },
        }
        if baseline is None:
            baseline = report["metrics"]
        rows.append(row)
    return {
        "schema_version": 1,
        "sequence_id": recording.manifest["sequence_id"],
        "mode": recording.manifest["mode"],
        "source_kind": recording.manifest["source"]["kind"],
        "manifest_sha256": recording.manifest_sha256,
        "statistical_unit": "sequence",
        "cost_note": COST_PROXY_NOTE,
        "limitation": FROZEN_REPLAY_NOTE,
        "policies": rows,
    }
