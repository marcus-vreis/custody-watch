"""Expurgo opcional de partes fechadas do journal e de arquivos terminais (#139).

Roda em processo à parte, sobre `<journal-dir>/<sessão>/`, e só quando uma
política é dada: sem `max_age_s` nem `max_bytes` nada é lido nem escrito.

O que nunca sai:
- a parte de maior número de cada sessão (a que o escritor pode ter aberta);
  uma parte só é fechada se a seguinte já existia quando o plano foi feito;
- partes fora de ordem: remove-se sempre um prefixo contíguo da sessão;
- `terminal-<segmento>.sqlite` de segmento aberto no fim do journal (custódia
  em andamento: tombstones e aliases dele ficam intactos), ou com arquivo
  auxiliar do SQLite (`-journal`, `-wal`, `-shm`) ao lado.
Linhas dentro de um arquivo terminal nunca são apagadas: um arquivo sai
inteiro ou fica inteiro. Aliases de track em RAM (`_by_track`) não são tocados:
quem os leva para o arquivo do segmento aberto é o próprio registro (#30).

Antes de apagar, `retention.json` na sessão registra onde o journal recomeça
(gravação atômica), e o leitor valida o trecho restante com esse marcador. Uma
execução interrompida deixa partes abaixo do marcador, que o leitor ignora e a
próxima execução remove. O log (`retention-log.jsonl`) recebe uma linha
`planned` antes de apagar e uma `completed` depois, só com contagens, faixas de
parte/sequência/mtime e bytes: nenhum conteúdo de evento, ID de track, bagagem,
pessoa ou segmento.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import stat
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

from .journal_reader import (
    RETENTION_MARKER,
    JournalFormatError,
    PurgedPrefix,
    _iter_records,
    read_retention_marker,
)

RETENTION_LOG = "retention-log.jsonl"
_SESSION = re.compile(r"[A-Za-z0-9_-]{1,64}")
_PART = re.compile(r"(\d{6})\.jsonl", re.ASCII)
_ARCHIVE = re.compile(r"terminal-([A-Za-z0-9_-]{1,64})\.sqlite")
_SIDECARS = ("-journal", "-wal", "-shm")
_ENDS = frozenset({"segment_end", "segment_interrupted"})


@dataclass(frozen=True)
class RetentionPolicy:
    """Desligada por padrão. Idade em segundos pelo mtime; tamanho em bytes.

    O tamanho conta partes `.jsonl` e arquivos terminais (com auxiliares do
    SQLite) das sessões; não conta `retention.json` nem o log do expurgo.
    """

    max_age_s: float | None = None
    max_bytes: int | None = None

    def __post_init__(self) -> None:
        age = self.max_age_s
        if age is not None and (
            type(age) not in (int, float) or not math.isfinite(age) or age <= 0
        ):
            raise ValueError("max_age_s: esperado número finito positivo")
        if self.max_bytes is not None and (type(self.max_bytes) is not int or self.max_bytes <= 0):
            raise ValueError("max_bytes: esperado inteiro positivo")

    @property
    def enabled(self) -> bool:
        return self.max_age_s is not None or self.max_bytes is not None

    def to_dict(self) -> dict:
        return {"max_age_s": self.max_age_s, "max_bytes": self.max_bytes}


@dataclass(frozen=True)
class _File:
    path: Path
    size: int
    mtime: float
    mtime_ns: int
    index: int = -1


@dataclass
class _Session:
    session_id: str
    directory: Path
    old_prefix: PurgedPrefix | None
    leftovers: list[_File]
    closed: list[_File]
    last: _File  # nunca removida: pode estar aberta
    archives: list[_File]  # elegíveis: segmento encerrado, sem auxiliar
    remove_count: int = 0
    new_prefix: PurgedPrefix | None = None


@dataclass
class PurgePlan:
    root: Path
    policy: RetentionPolicy
    clock_s: float | None
    clock_behind: bool = False
    limit_unmet: bool = False
    disk_bytes_before: int = 0
    disk_bytes_after: int = 0
    sessions: list[_Session] = field(default_factory=list)
    archives: list[_File] = field(default_factory=list)
    archives_skipped: int = 0
    errors: list[dict] = field(default_factory=list)


class _SessionError(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def _stat(path: Path, index: int = -1) -> _File:
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise _SessionError("invalid_journal")
    return _File(path, info.st_size, info.st_mtime, info.st_mtime_ns, index)


def _end_state(directory: Path, prefix: PurgedPrefix | None) -> str | None:
    """Lê o journal inteiro validando; devolve o segmento aberto no fim."""
    active = None if prefix is None else prefix.open_segment
    for record in _iter_records(directory, prefix, [], True):
        if record["kind"] == "segment_start":
            active = record["segment_id"]
        elif record["kind"] in _ENDS:
            active = None
    return active


def _list_archives(directory: Path, names: list[str]) -> list[tuple[str, _File, list[int]]]:
    """(segmento, arquivo, tamanhos dos auxiliares do SQLite) de cada arquivo terminal."""
    archives = []
    for name in names:
        match = _ARCHIVE.fullmatch(name)
        if match is None:
            continue
        info = (directory / name).lstat()
        if not stat.S_ISREG(info.st_mode):
            continue
        sidecars = [
            (directory / f"{name}{suffix}").lstat().st_size
            for suffix in _SIDECARS
            if os.path.lexists(directory / f"{name}{suffix}")
        ]
        archive = _File(directory / name, info.st_size, info.st_mtime, info.st_mtime_ns)
        archives.append((match.group(1), archive, sidecars))
    return archives


def _list_parts(directory: Path, names: list[str]) -> list[_File]:
    parts = []
    for name in names:
        if not name.lower().endswith(".jsonl"):
            continue
        match = _PART.fullmatch(name)
        if match is None:
            raise _SessionError("invalid_journal")
        parts.append(_stat(directory / name, int(match.group(1))))
    return parts


def _scan(directory: Path) -> tuple[_Session, int, int, float | None] | None:
    """(sessão, bytes em disco, arquivos ignorados por auxiliar, mtime mais novo)."""
    names = sorted(entry.name for entry in directory.iterdir())
    # Arquivos terminais são listados ANTES de ler o journal: o de um segmento
    # iniciado depois dessa leitura não pode estar nesta lista.
    archives = _list_archives(directory, names)
    parts = _list_parts(directory, names)
    if not parts:
        return None
    try:
        prefix = read_retention_marker(directory)
        open_segment = _end_state(directory, prefix)
    except JournalFormatError as error:
        raise _SessionError("invalid_journal") from error
    first = 0 if prefix is None else prefix.first_part
    leftovers = [part for part in parts if part.index < first]
    live = [part for part in parts if part.index >= first]
    disk = sum(part.size for part in parts)
    disk += sum(archive.size + sum(sidecars) for _, archive, sidecars in archives)
    closed = [(archive, sidecars) for seg, archive, sidecars in archives if seg != open_segment]
    eligible = [archive for archive, sidecars in closed if not sidecars]
    newest = max(
        [part.mtime for part in parts] + [archive.mtime for _, archive, _ in archives],
        default=None,
    )
    session = _Session(directory.name, directory, prefix, leftovers, live[:-1], live[-1], eligible)
    return session, disk, len(closed) - len(eligible), newest


def _first_record(path: Path) -> tuple[int, str, str] | None:
    try:
        with path.open("rb") as handle:
            line = handle.readline()
        if not line.endswith(b"\n"):
            return None
        record = json.loads(line.decode("utf-8"))
        sequence, kind, segment = record["sequence"], record["kind"], record["segment_id"]
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        return None
    if type(sequence) is not int or not isinstance(kind, str) or not isinstance(segment, str):
        return None
    return sequence, kind, segment


def _boundary(session: _Session) -> PurgedPrefix | None:
    """Prefixo novo para remover `remove_count` partes; None se não verificável.

    Se a parte seguinte ainda não tem um registro completo, remove-se uma a menos.
    """
    while session.remove_count:
        nxt = [*session.closed, session.last][session.remove_count]
        first = _first_record(nxt.path)
        if first is not None:
            sequence, kind, segment = first
            try:
                prefix = PurgedPrefix(
                    nxt.index, sequence, None if kind == "segment_start" else segment
                )
                _end_state(session.directory, prefix)
            except (ValueError, OSError):
                return None
            return prefix
        session.remove_count -= 1
    return None


def _scan_sessions(plan: PurgePlan) -> float | None:
    """Preenche sessões, bytes e erros do plano; devolve o mtime mais novo."""
    newest = None
    for entry in sorted(plan.root.iterdir(), key=lambda path: path.name):
        if _SESSION.fullmatch(entry.name) is None or entry.is_symlink() or not entry.is_dir():
            continue
        try:
            scanned = _scan(entry)
        except _SessionError as error:
            plan.errors.append({"session_id": entry.name, "code": error.code})
            continue
        except OSError:
            plan.errors.append({"session_id": entry.name, "code": "io_error"})
            continue
        if scanned is None:
            continue
        session, disk, skipped, session_newest = scanned
        plan.sessions.append(session)
        plan.disk_bytes_before += disk
        plan.archives_skipped += skipped
        if session_newest is not None:
            newest = session_newest if newest is None else max(newest, session_newest)
    return newest


def _select_by_age(plan: PurgePlan, chosen: set[Path]) -> int:
    """Marca o que expirou; devolve os bytes marcados."""
    freed = 0
    now, max_age = plan.clock_s, plan.policy.max_age_s
    for session in plan.sessions:
        closed = session.closed
        while session.remove_count < len(closed) and (
            now - closed[session.remove_count].mtime >= max_age
        ):
            freed += closed[session.remove_count].size
            session.remove_count += 1
        for archive in session.archives:
            if now - archive.mtime >= max_age:
                chosen.add(archive.path)
                freed += archive.size
    return freed


def _select_by_size(plan: PurgePlan, chosen: set[Path], total: int) -> int:
    """Marca o mais antigo elegível até caber; devolve o total que sobra."""
    pending = sorted(
        (a for s in plan.sessions for a in s.archives if a.path not in chosen),
        key=lambda archive: (archive.mtime, str(archive.path)),
    )
    while total > plan.policy.max_bytes:
        heads = [
            (s.closed[s.remove_count].mtime, 0, s.session_id, s)
            for s in plan.sessions
            if s.remove_count < len(s.closed)
        ]
        if pending:
            heads.append((pending[0].mtime, 1, "", None))
        if not heads:
            break
        session = min(heads, key=lambda head: head[:3])[3]
        if session is None:
            archive = pending.pop(0)
            chosen.add(archive.path)
            total -= archive.size
        else:
            total -= session.closed[session.remove_count].size
            session.remove_count += 1
    return total


def _settle_boundaries(plan: PurgePlan) -> int:
    """Fixa o prefixo de cada sessão; devolve os bytes que deixaram de sair."""
    restored = 0
    for session in plan.sessions:
        before = session.remove_count
        if not before:
            continue
        session.new_prefix = _boundary(session)
        if session.new_prefix is None:
            if session.remove_count:
                plan.errors.append(
                    {"session_id": session.session_id, "code": "verification_failed"}
                )
            session.remove_count = 0
        restored += sum(part.size for part in session.closed[session.remove_count : before])
    return restored


def plan_purge(
    root: Path | str,
    policy: RetentionPolicy,
    *,
    clock: Callable[[], float] = time.time,
) -> PurgePlan:
    """Decide o que sai sem apagar nada; `apply_purge` executa o plano."""
    root = Path(root)
    if not policy.enabled:
        return PurgePlan(root, policy, None)
    if not root.is_dir():
        raise FileNotFoundError(f"{root}: diretório do journal não encontrado")
    plan = PurgePlan(root, policy, clock())
    newest = _scan_sessions(plan)
    plan.clock_behind = newest is not None and newest > plan.clock_s
    total = plan.disk_bytes_before - sum(
        part.size for session in plan.sessions for part in session.leftovers
    )
    chosen: set[Path] = set()
    if policy.max_age_s is not None and not plan.clock_behind:
        total -= _select_by_age(plan, chosen)
    if policy.max_bytes is not None:
        total = _select_by_size(plan, chosen, total)
    total += _settle_boundaries(plan)
    plan.archives = [a for s in plan.sessions for a in s.archives if a.path in chosen]
    plan.disk_bytes_after = total
    plan.limit_unmet = policy.max_bytes is not None and total > policy.max_bytes
    return plan


def _range(values: list) -> list | None:
    return [min(values), max(values)] if values else None


def _session_entry(session: _Session, removed: list[_File], declared: bool) -> dict:
    leftovers = {part.path for part in session.leftovers}
    sequences = None
    if declared and session.new_prefix is not None:
        start = 0 if session.old_prefix is None else session.old_prefix.first_sequence
        sequences = [start, session.new_prefix.first_sequence - 1]
    return {
        "session_id": session.session_id,
        "parts_removed": len(removed),
        "parts": _range([part.index for part in removed]),
        "sequences": sequences,
        "mtime": _range([part.mtime for part in removed]),
        "bytes": sum(part.size for part in removed),
        "leftover_parts": sum(part.path in leftovers for part in removed),
    }


def _report(
    plan: PurgePlan,
    phase: str,
    run_id: str,
    sessions: list[dict],
    archives: list[_File],
    errors: list[dict],
) -> dict:
    removed = sum(entry["bytes"] for entry in sessions) + sum(a.size for a in archives)
    return {
        "schema_version": 1,
        "run_id": run_id,
        "phase": phase,
        "clock_s": plan.clock_s,
        "policy": plan.policy.to_dict(),
        "clock_behind": plan.clock_behind,
        "limit_unmet": plan.limit_unmet,
        "parts_removed": sum(entry["parts_removed"] for entry in sessions),
        "archives_removed": len(archives),
        "archives_skipped": plan.archives_skipped,
        "bytes_removed": removed,
        "disk_bytes_before": plan.disk_bytes_before,
        "disk_bytes_after": plan.disk_bytes_before - removed,
        "sessions": sessions,
        "archives": {
            "removed": len(archives),
            "bytes": sum(a.size for a in archives),
            "mtime": _range([a.mtime for a in archives]),
        },
        "errors": errors,
    }


def _planned(plan: PurgePlan, run_id: str) -> dict:
    sessions = []
    for session in plan.sessions:
        removed = session.leftovers + session.closed[: session.remove_count]
        if removed:
            sessions.append(_session_entry(session, removed, True))
    return _report(plan, "planned", run_id, sessions, plan.archives, list(plan.errors))


def _append_log(path: Path, entry: dict) -> None:
    line = json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n"
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())


def _write_marker(directory: Path, prefix: PurgedPrefix) -> None:
    temporary = directory / f"{RETENTION_MARKER}.tmp"
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(prefix.to_dict()))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, directory / RETENTION_MARKER)


def _unchanged(item: _File) -> bool:
    try:
        info = item.path.lstat()
    except OSError:
        return False
    return info.st_size == item.size and info.st_mtime_ns == item.mtime_ns


def _disabled_report(plan: PurgePlan, dry_run: bool) -> dict:
    return _report(plan, "planned", "", [], [], []) | {"enabled": False, "dry_run": dry_run}


def _remove_session(
    session: _Session, remove: Callable[[Path], None], errors: list[dict]
) -> dict | None:
    """Confere, grava o marcador e só então remove o prefixo, em ordem."""
    targets = session.leftovers + session.closed[: session.remove_count]
    if not targets:
        return None

    def fail(code: str) -> None:
        errors.append({"session_id": session.session_id, "code": code})

    try:
        current = read_retention_marker(session.directory)
    except (JournalFormatError, OSError):
        fail("changed")
        return None
    if current != session.old_prefix or not all(map(_unchanged, targets)):
        fail("changed")
        return None
    declared = False
    if session.new_prefix is not None:
        try:
            _write_marker(session.directory, session.new_prefix)
        except OSError:
            fail("marker_failed")
            return None
        declared = True
    removed: list[_File] = []
    for part in sorted(targets, key=lambda item: item.index):
        try:
            remove(part.path)
        except FileNotFoundError:
            continue
        except OSError:
            fail("remove_failed")
            break
        removed.append(part)
    return _session_entry(session, removed, declared)


def _remove_archives(
    plan: PurgePlan, remove: Callable[[Path], None], errors: list[dict]
) -> list[_File]:
    removed = []
    for archive in plan.archives:
        session_id = archive.path.parent.name
        sidecar = any(
            os.path.lexists(archive.path.parent / f"{archive.path.name}{suffix}")
            for suffix in _SIDECARS
        )
        if sidecar or not _unchanged(archive):
            errors.append({"session_id": session_id, "code": "changed"})
            continue
        try:
            remove(archive.path)
        except OSError:
            errors.append({"session_id": session_id, "code": "archive_remove_failed"})
            continue
        removed.append(archive)
    return removed


def apply_purge(
    plan: PurgePlan,
    *,
    log_path: Path | str | None = None,
    remove: Callable[[Path], None] = os.unlink,
) -> dict:
    """Executa o plano: log `planned`, marcador, remoções, log `completed`."""
    if not plan.policy.enabled:
        return _disabled_report(plan, False)
    log = Path(log_path) if log_path is not None else plan.root / RETENTION_LOG
    run_id = uuid4().hex
    _append_log(log, _planned(plan, run_id))  # sem log, nada é apagado
    errors = list(plan.errors)
    entries = []
    for session in plan.sessions:
        entry = _remove_session(session, remove, errors)
        if entry is not None:
            entries.append(entry)
    archives = _remove_archives(plan, remove, errors)
    report = _report(plan, "completed", run_id, entries, archives, errors)
    _append_log(log, report)
    return report | {"enabled": True, "dry_run": False}


def purge_journal(
    root: Path | str,
    policy: RetentionPolicy,
    *,
    clock: Callable[[], float] = time.time,
    log_path: Path | str | None = None,
    dry_run: bool = False,
) -> dict:
    """Planeja e aplica; `dry_run` devolve o plano sem escrever nada."""
    plan = plan_purge(root, policy, clock=clock)
    if not policy.enabled:
        return _disabled_report(plan, dry_run)
    if dry_run:
        return _planned(plan, "") | {"enabled": True, "dry_run": True}
    return apply_purge(plan, log_path=log_path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="custody-watch purge",
        description="Remove partes fechadas do journal e arquivos terminais de segmentos "
        "encerrados, segundo uma política explícita. Sem política, nada é removido.",
    )
    parser.add_argument("journal_dir", type=Path, help="o mesmo diretório de --journal-dir")
    parser.add_argument(
        "--max-age-days", type=float, help="remove o que tem mtime mais antigo que isto"
    )
    parser.add_argument(
        "--max-bytes", type=int, help="remove o mais antigo até o total caber neste limite"
    )
    parser.add_argument("--dry-run", action="store_true", help="só mostra o plano")
    args = parser.parse_args(argv)
    if args.max_age_days is None and args.max_bytes is None:
        parser.error("defina --max-age-days e/ou --max-bytes; sem política nada é removido")
    try:
        policy = RetentionPolicy(
            max_age_s=None if args.max_age_days is None else args.max_age_days * 86400.0,
            max_bytes=args.max_bytes,
        )
    except ValueError as error:
        parser.error(str(error))
    try:
        report = purge_journal(args.journal_dir, policy, dry_run=args.dry_run)
    except FileNotFoundError as error:
        print(f"custody-watch purge: {error}", file=sys.stderr)
        return 2
    print(json.dumps(report, ensure_ascii=False))
    return 1 if report["errors"] else 0
