"""Ensaio CPU opt-in: prefixos determinísticos e duração real explicitamente separada."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import subprocess
import sys
import threading
import time
import tracemalloc
from dataclasses import asdict, is_dataclass, replace
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np

from custody_watch.config import Config
from custody_watch.event_journal import JournalWriter
from custody_watch.events import EventLog
from custody_watch.ground_plane import GroundPlane
from custody_watch.journal_reader import iter_journal
from custody_watch.lifecycle_probe import lifecycle_smoke
from custody_watch.orchestrator import LiveSession
from custody_watch.painel import Painel, estado
from custody_watch.reid import SIGNATURE_SIZE, Appearance
from custody_watch.resource_probe import memory_snapshot
from custody_watch.session_probe import RETENTION, SessionProbe, synthetic_frames
from custody_watch.terminal_bag_archive import TerminalBagArchive


def positive(text):
    value = float(text)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("esperado número finito positivo")
    return value


def positive_int(text):
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("esperado inteiro positivo")
    return value


def _git(*args):
    root = Path(__file__).resolve().parents[1]
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def _public_command(argv):
    """Comando sem caminho local: script e --output relativos ao repo, o resto fica fora."""
    root = Path(__file__).resolve().parents[1]

    def public(value):
        try:
            return Path(value).resolve().relative_to(root).as_posix()
        except ValueError:
            return "<fora-do-repo>"

    out = ["python", public(argv[0])]
    previous = ""
    for arg in argv[1:]:
        name, equals, value = arg.partition("=")
        if previous == "--output":
            arg = public(arg)
        elif equals and name == "--output":
            arg = f"{name}={public(value)}"
        out.append(arg)
        previous = arg
    return out


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="diretório novo")
    parser.add_argument("--frames", type=positive_int, default=800)
    parser.add_argument("--sample-every", type=positive_int, default=100)
    parser.add_argument(
        "--wall-seconds",
        type=positive,
        help="substitui limite de frames por prazo real; NÃO é câmera real",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--event-tail", type=positive_int, default=64)
    parser.add_argument(
        "--max-identities",
        type=positive_int,
        default=64,
        help="limiar diagnóstico sintético, não capacidade aprovada de produção",
    )
    parser.add_argument("--max-rss-mib", type=positive, help="orçamento opt-in deste host")
    parser.add_argument("--max-feed-ms", type=positive, help="teto opt-in do máximo feed observado")
    parser.add_argument("--profile-memory", action="store_true")
    parser.add_argument(
        "--appearance",
        action="store_true",
        help="tracks de pessoa carregam assinatura sintética de aparência (sem imagem real); "
        "só mede o custo do estado de re-ID, não muda política",
    )
    parser.add_argument(
        "--archive-terminal-bags",
        action="store_true",
        help="arquiva snapshots terminais em SQLite novo; não limita custódias ativas",
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output já existe; resultados anteriores são preservados")
    args.output.mkdir(parents=True, exist_ok=False)
    return args


# --- budgets -----------------------------------------------------------------------


def _budgets(args, config):
    budgets = {key: args.max_identities for key in RETENTION if key != "events_total"}
    budgets.update(
        events_retained=args.event_tail,
        history_samples=args.max_identities * 64,
        gate_tracks=args.max_identities * 3,
        appearance_samples=args.max_identities * config.reid.max_samples,
        pending_bag_samples=args.max_identities * 16,
        flags=args.max_identities * 8,
    )
    return budgets


def _rss_over(args, memory):
    return (
        args.max_rss_mib is not None
        and memory["rss_bytes"] is not None
        and memory["rss_bytes"] > args.max_rss_mib * 1024**2
    )


def _feed_over(args, timing):
    return args.max_feed_ms is not None and (
        timing.get("feed", {}).get("max_s", 0.0) * 1000 > args.max_feed_ms
    )


def _over_budget(args, budgets, counts, timing, memory):
    """Chaves excedidas nesta amostra: contagens (>), RSS e maior feed (>), nessa ordem."""
    over = [key for key, limit in budgets.items() if counts[key] > limit]
    if _rss_over(args, memory):
        over.append("rss_bytes")
    if _feed_over(args, timing):
        over.append("feed_max_s")
    return over


# --- metadados ---------------------------------------------------------------------


def _source_hashes(root):
    return {
        str(path.relative_to(root)).replace("\\", "/"): hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        for path in (root / "src").rglob("*.py")
    }


def _environment():
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "numpy": version("numpy"),
        "opencv": version("opencv-python"),
    }


def _metadata(args, config, budgets):
    return {
        "schema_version": 1,
        "mode": "synthetic_cpu",
        "started_utc": datetime.now(UTC).isoformat(),
        "revision": _git("rev-parse", "HEAD"),
        "dirty": bool(_git("status", "--porcelain")),
        "command": _public_command(sys.argv),
        "environment": _environment(),
        "seed": args.seed,
        "appearance": args.appearance,
        "step_s": 0.2,
        "cycle_frames": 100,
        "config": asdict(config),
        "retention": RETENTION,
        "terminal_archive": {
            "enabled": args.archive_terminal_bags,
            "file": "terminal-bags.sqlite" if args.archive_terminal_bags else None,
            "scope": "snapshots terminais/aliases em disco; não é limite total de RAM ou disco",
        },
        "budgets": budgets,
        "resource_budgets": {"rss_mib": args.max_rss_mib, "feed_max_ms": args.max_feed_ms},
        "budget_scope": "limiares diagnósticos para cena com até três tracks por frame; não SLA",
        "probe_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "source_sha256": _source_hashes(Path(__file__).resolve().parents[1]),
    }


# --- aparência sintética -----------------------------------------------------------

_APPEARANCE_STREAM = 0xA99  # separa o RNG da aparência do RNG de movimento (prefixos intactos)
_APPEARANCE_ALPHA = 0.15  # Dirichlet esparso: pessoas distintas ficam quase ortogonais
_APPEARANCE_JITTER = 0.05


def with_appearance(frames, seed):
    """Dá assinatura sintética aos tracks de pessoa que não têm uma.

    Determinística por (seed, id do track, ordem das observações do track): cada pessoa
    ganha uma base Dirichlet e cada quadro um ruído multiplicativo pequeno, de modo que
    o cosseno dentro do track fica perto de 1 e entre pessoas fica baixo. Cada quadro
    recebe objetos novos (tupla e floats), como `describe` faria; não há imagem real.
    Não toca no RNG de `synthetic_frames`: movimento, ids e quadros são idênticos.
    """
    streams = {}
    for frame in frames:
        tracked = []
        for det in frame.tracked:
            if det.cls == "person" and det.appearance is None:
                if det.track_id not in streams:
                    rng = np.random.default_rng([seed, _APPEARANCE_STREAM, det.track_id])
                    streams[det.track_id] = (
                        rng,
                        rng.dirichlet(np.full(SIGNATURE_SIZE, _APPEARANCE_ALPHA)),
                    )
                rng, base = streams[det.track_id]
                noisy = np.abs(
                    base * (1.0 + _APPEARANCE_JITTER * rng.standard_normal(SIGNATURE_SIZE))
                )
                det = replace(det, appearance=Appearance(tuple(noisy.tolist())))
            elif det.appearance is not None:
                # Objetos novos por observação, como `describe`: sem isso o soak
                # reaproveitaria uma única assinatura e subestimaria os bytes por entrada.
                copy = Appearance(tuple(np.asarray(det.appearance.signature).tolist()))
                det = replace(det, appearance=copy)
            tracked.append(det)
        yield replace(frame, tracked=tuple(tracked))


# --- coleta ------------------------------------------------------------------------

_CURVE_FIELDS = [
    "input_frames",
    "simulated_s",
    "wall_s",
    *RETENTION,
    "rss_bytes",
    "python_traced_bytes",
    "feed_total_s",
    "feed_max_s",
]
_LIMITS = [
    "uma seed; nenhuma validade estatística de população",
    "mídia virtual não é câmera real; detector substituto não mede percepção",
    "tracemalloc cobre alocações rastreadas após start, não todo heap nativo/VRAM",
    "RSS/working set inclui heap nativo e pode incluir páginas compartilhadas",
    "timings incluem instrumentação; sem meta universal de FPS",
    "arquivo opt-in afeta terminais, aliases ociosos e estado encerrado; demais coleções: #192",
]


class _Collector:
    """Estado mutável da corrida: contadores, amostras e as linhas publicadas."""

    def __init__(self, args, budgets, session, panel, started):
        self.args = args
        self.budgets = budgets
        self.session = session
        self.panel = panel
        self.started = started
        self.image = np.zeros((24, 32, 3), np.uint8)
        self.received = self.processed = self.dropped = 0
        self.exceeded = set()
        self.last = None
        self.probe = None
        self.raw = None
        self.curve = None

    def sample(self, frame):
        probe = self.probe

        def publish():
            self.panel.atualiza(self.image, estado(self.session))

        probe.measure("panel", publish)
        counts = probe.counts()
        timing = probe.timings()
        memory = memory_snapshot()
        over = _over_budget(self.args, self.budgets, counts, timing, memory)
        self.exceeded.update(over)
        row = {
            "input_frames": self.received,
            "simulated_s": frame.t,
            "wall_s": time.perf_counter() - self.started,
            "counts": counts,
            "archived_terminal": self.session._s.registry.archived_counts(),
            "memory": memory,
            "timings": timing,
            "frames": self._frames(),
            "exceeded": over,
            "threads_total": threading.active_count(),
            "owned_captures": 0,
        }
        self.raw.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        self.raw.flush()
        self.curve.writerow(_curve_row(row, counts, memory, timing))
        return row

    def _frames(self):
        return {"received": self.received, "processed": self.processed, "discarded": self.dropped}

    def step(self, frame):
        self.received += 1
        if frame.dropped:
            self.dropped += 1
        else:
            tracks = self.probe.measure("substitute_detector", list, frame.tracked)
            self.probe.feed(frame.t, tracks)
            self.processed += 1
        if self.received % self.args.sample_every == 0:
            self.last = self.sample(frame)

    def loop(self):
        args = self.args
        frame = None
        frames = synthetic_frames(None if args.wall_seconds else args.frames, seed=args.seed)
        if args.appearance:
            frames = with_appearance(frames, args.seed)
        for frame in frames:
            self.step(frame)
            if args.wall_seconds and time.perf_counter() - self.started >= args.wall_seconds:
                break
        if self.last is None or self.last["input_frames"] != self.received:
            self.last = self.sample(frame)

    def empty_snapshot(self):
        return {
            "input_frames": 0,
            "simulated_s": 0.0,
            "counts": self.probe.counts(),
            "frames": {"received": 0, "processed": 0, "discarded": 0},
            "memory": memory_snapshot(),
            "timings": self.probe.timings(),
        }


def _curve_row(row, counts, memory, timing):
    return {
        "input_frames": row["input_frames"],
        "simulated_s": row["simulated_s"],
        "wall_s": row["wall_s"],
        **counts,
        "rss_bytes": memory["rss_bytes"],
        "python_traced_bytes": memory["python_traced_bytes"],
        "feed_total_s": timing.get("feed", {}).get("total_s", 0.0),
        "feed_max_s": timing.get("feed", {}).get("max_s", 0.0),
    }


def _collect(args, collector, writer):
    """Roda o laço sintético; devolve True se foi interrompido por Ctrl+C."""
    session = collector.session
    original_sink = session.events._sink
    try:
        with SessionProbe(session) as probe:
            collector.probe = probe
            # Cronometrar o sink também: feed inclui o IO de cada evento.
            session.events._sink = lambda event: probe.measure("journal_emit", writer.emit, event)
            with (
                (args.output / "snapshots.jsonl").open("x", encoding="utf-8") as raw,
                (args.output / "curves.csv").open("x", encoding="utf-8", newline="") as curve_file,
            ):
                collector.raw = raw
                collector.curve = csv.DictWriter(curve_file, fieldnames=_CURVE_FIELDS)
                collector.curve.writeheader()
                collector.loop()
        writer.finish_segment(reason="end_of_file")
        return False
    except KeyboardInterrupt:
        return True
    finally:
        session.events._sink = original_sink
        writer.close()


# --- bytes por entrada -------------------------------------------------------------


def deep_sizeof(root):
    """Bytes de `root` e de tudo que ele alcança, cada objeto uma vez (por id).

    Soma `sys.getsizeof` de contêineres (dict, list, tuple, set), instâncias de
    dataclass (objeto, `__dict__` ou `__slots__`) e escalares (float, int, str, enum).
    Não inclui o overhead do alocador nem fragmentação, e não mede memória nativa.
    """
    seen = set()
    total = 0
    stack = [root]
    while stack:
        obj = stack.pop()
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        total += sys.getsizeof(obj)
        stack.extend(_referents(obj))
    return total


def _referents(obj):
    """Objetos que `obj` mantém vivos, só dos tipos que o estado da sessão usa."""
    if isinstance(obj, dict):
        return [*obj.keys(), *obj.values()]
    if isinstance(obj, (list, tuple, set, frozenset)):
        return list(obj)
    if is_dataclass(obj) and not isinstance(obj, type):
        found = list(getattr(obj, "__dict__", {}).values())
        slots = (s for cls in type(obj).__mro__ for s in getattr(cls, "__slots__", ()))
        return found + [getattr(obj, s) for s in slots if hasattr(obj, s)]
    return []


def _measured_collections(state):
    """Coleções medidas em bytes: nome do `counts` para (objeto, tamanho lógico)."""
    parties = state.parties._parties
    return {
        "missing": state.missing,
        "contact_flagged": state.contact_flagged,
        "history_identities": state.history,
        "groups": parties,
        "party_membership": state.parties._party_of,
        "gate_tracks": state.gate._last,
        "linker_windows": state.linker._windows,
        "linker_aliases": state.linker._canonical,
        "linker_pending": state.linker._pending,
        "linker_pending_since": state.linker._pending_since,
        "flag_people": state.flags._by_person,
    }


def collection_bytes(session):
    """Tamanho profundo por coleção na RAM, no instante da chamada.

    `group_members` fica dentro de `groups` (os membros são atributos do grupo), por
    isso não tem linha própria. Cada coleção é medida isolada: objetos compartilhados
    entre coleções contam em cada uma.
    """
    with session._trava:
        state = session._s
        out = {}
        for name, obj in _measured_collections(state).items():
            entries = len(obj)
            deep = deep_sizeof(obj)
            out[name] = {
                "entries": entries,
                "deep_bytes": deep,
                "bytes_per_entry": deep / entries if entries else None,
            }
        out["_method"] = (
            "sys.getsizeof recursivo por id (contêineres, dataclasses, floats, tuplas) "
            "no fim da sessão; sem overhead do alocador; group_members está dentro de groups"
        )
        return out


# --- veredito ----------------------------------------------------------------------


def _resources_ok(faults):
    return all(
        not f["owned_reader_alive"] and f["opened"] == f["released"] for f in faults.values()
    )


def _faults_ok(faults, interrupted):
    return not interrupted and (
        faults["recovered"]["status"]["state"] == "stopped"
        and faults["exhausted"]["status"]["state"] == "exhausted"
        and faults["blocked"]["status"]["reason"] == "cleanup_unconfirmed"
        and all(f["journal_records"] >= 2 and f["panel_readable"] for f in faults.values())
    )


def _status(interrupted, resources_ok, faults_ok, unverified, exceeded):
    """Precedência: interrupted > resource_failed > unverified_budget > budget_exceeded."""
    if interrupted:
        return "interrupted"
    if not resources_ok or not faults_ok:
        return "resource_failed"
    if unverified:
        return "unverified_budget"
    if exceeded:
        return "budget_exceeded"
    return "within_diagnostic_budgets"


def _exit_code(interrupted, exceeded, resources_ok, faults_ok, unverified):
    if interrupted:
        return 130
    return 0 if not exceeded and resources_ok and faults_ok and not unverified else 2


# --- exportação --------------------------------------------------------------------


def _export(args, result, last, resources_ok):
    (args.output / "summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        f"{result['status']}: {last['frames']['received']} frames sintéticos, "
        f"{last['simulated_s']:.1f}s simulados, "
        f"{result['wall_s']:.2f}s reais; recursos liberados: {resources_ok}"
    )


def main():
    args = _parse_args()
    config = Config()
    budgets = _budgets(args, config)
    metadata = _metadata(args, config, budgets)
    if args.profile_memory:
        tracemalloc.start()
    started = time.perf_counter()
    archive = (
        TerminalBagArchive(args.output / "terminal-bags.sqlite")
        if args.archive_terminal_bags
        else None
    )
    writer = JournalWriter(args.output / "journal")
    session = LiveSession(
        GroundPlane(np.diag([0.01, 0.01, 1.0])),
        config,
        events=EventLog(max_events=args.event_tail, sink=writer.emit),
        terminal_archive=archive,
    )
    collector = _Collector(args, budgets, session, Painel(), started)
    baseline_threads = threading.active_count()
    try:
        interrupted = _collect(args, collector, writer)
    finally:
        if args.profile_memory:
            tracemalloc.stop()
    journal_records = sum(1 for _ in iter_journal(writer.directory))
    last = collector.last if collector.last is not None else collector.empty_snapshot()
    faults = {} if interrupted else lifecycle_smoke(args.output / "faults")
    resources_ok = _resources_ok(faults)
    faults_ok = _faults_ok(faults, interrupted)
    unverified = (
        ["rss_budget"]
        if args.max_rss_mib is not None and last["memory"]["rss_bytes"] is None
        else []
    )
    exceeded = collector.exceeded
    result = metadata | {
        "wall_s": time.perf_counter() - started,
        "simulated_s": last["simulated_s"],
        "frames": last["frames"],
        "last_snapshot": last,
        "archived_terminal": session._s.registry.archived_counts(),
        "collection_bytes": collection_bytes(session),
        "exceeded": sorted(exceeded),
        "journal_records": journal_records,
        "faults": faults,
        "baseline_threads": baseline_threads,
        "final_threads": threading.active_count(),
        "resources_ok": resources_ok if not interrupted else None,
        "faults_ok": faults_ok if not interrupted else None,
        "unverified": unverified,
        "observed_panel_readable": bool(collector.panel.estado()),
        "status": _status(interrupted, resources_ok, faults_ok, unverified, exceeded),
        "limits": _LIMITS,
    }
    _export(args, result, last, resources_ok)
    return _exit_code(interrupted, exceeded, resources_ok, faults_ok, unverified)


if __name__ == "__main__":
    raise SystemExit(main())
