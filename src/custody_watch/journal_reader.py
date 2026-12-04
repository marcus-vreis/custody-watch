"""Leitura incremental do journal, sem restaurar estado de custódia."""

from __future__ import annotations

import json
import math
import re
import warnings
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from custody_watch.events import EventKind

_ENVELOPE_FIELDS = {"schema_version", "session_id", "segment_id", "sequence", "kind", "payload"}
_EVENT_FIELDS = {"kind", "t_start", "t_end", "subject", "bag", "party", "evidence"}
_REASONS = {
    "segment_start": {"start", "reconnected"},
    "segment_end": {"user_stop", "end_of_file", "initialization_failed"},
    "segment_interrupted": {
        "read_failed",
        "capture_exception",
        "processing_exception",
        "source_stale",
    },
}
_KINDS = {*_REASONS, "event"}
_EVENT_KINDS = {kind.value for kind in EventKind}
_SLUG = re.compile(r"[A-Za-z0-9_-]{1,64}")
_PART_NAME = re.compile(r"[0-9]{6}\.jsonl")
_MAX_PART = 999999
RETENTION_MARKER = "retention.json"
_MARKER_FIELDS = {"schema_version", "first_part", "first_sequence", "open_segment"}
_MARKER_MAX_BYTES = 4096


class JournalFormatError(ValueError):
    """Corrupção ou incompatibilidade no contrato do journal."""


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"chave JSON duplicada: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> Any:
    raise ValueError(f"constante JSON não finita: {value}")


def _check_finite(value: Any) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("número JSON não finito")
    if isinstance(value, dict):
        for item in value.values():
            _check_finite(item)
    elif isinstance(value, list):
        for item in value:
            _check_finite(item)


def _validate_event(payload: dict[str, Any]) -> None:
    if not payload.keys() >= _EVENT_FIELDS:
        raise ValueError("evento sem campos obrigatórios")
    if not isinstance(payload["kind"], str) or payload["kind"] not in _EVENT_KINDS:
        raise ValueError("kind de evento desconhecido")
    for field in ("t_start", "t_end"):
        if type(payload[field]) not in (int, float):
            raise ValueError(f"{field} deve ser numérico")
    if not 0 <= payload["t_start"] <= payload["t_end"]:
        raise ValueError("tempos devem respeitar t_end >= t_start >= 0")
    for field in ("subject", "bag", "party"):
        value = payload[field]
        if value is not None and (type(value) is not int or (field != "bag" and value < 0)):
            raise ValueError(f"identificador inválido: {field}")
    if not isinstance(payload["evidence"], dict):
        raise ValueError("evidence deve ser objeto JSON")


def _validate_envelope_header(record: dict[str, Any]) -> None:
    if type(record["schema_version"]) is not int or record["schema_version"] != 1:
        raise ValueError("schema_version deve ser o inteiro 1")
    for field in ("session_id", "segment_id"):
        if not isinstance(record[field], str) or _SLUG.fullmatch(record[field]) is None:
            raise ValueError(f"slug inválido: {field}")
    if type(record["sequence"]) is not int or record["sequence"] < 0:
        raise ValueError("sequence deve ser inteiro não negativo")
    kind = record["kind"]
    if not isinstance(kind, str) or kind not in _KINDS:
        raise ValueError("kind de registro desconhecido")


def _validate_lifecycle_reason(kind: str, payload: dict[str, Any]) -> None:
    if (
        not {"reason"}
        <= payload.keys()
        <= {"reason", "local_monotonic_s", "gap_start_s", "gap_end_s"}
        or not isinstance(payload["reason"], str)
        or payload["reason"] not in _REASONS[kind]
    ):
        raise ValueError("reason incompatível com o lifecycle")


def _validate_lifecycle_times(payload: dict[str, Any]) -> None:
    for field in ("local_monotonic_s", "gap_start_s", "gap_end_s"):
        if field in payload and type(payload[field]) not in (int, float):
            raise ValueError(f"{field} deve ser numérico finito")
    if "gap_end_s" in payload and (
        "gap_start_s" not in payload or payload["gap_end_s"] < payload["gap_start_s"]
    ):
        raise ValueError("gap_end_s exige gap_start_s anterior")


def _validate_lifecycle(kind: str, payload: dict[str, Any]) -> None:
    _validate_lifecycle_reason(kind, payload)
    _validate_lifecycle_times(payload)


def _validate_envelope(record: Any) -> None:
    if not isinstance(record, dict) or record.keys() != _ENVELOPE_FIELDS:
        raise ValueError("campos do envelope incompatíveis")
    _validate_envelope_header(record)
    payload = record["payload"]
    if not isinstance(payload, dict):
        raise ValueError("payload deve ser objeto JSON")
    if record["kind"] == "event":
        _validate_event(payload)
    else:
        _validate_lifecycle(record["kind"], payload)


def validate_record(record: dict) -> None:
    """Contrato compartilhado por leitor e escritor, sem ordem entre registros."""
    _check_finite(record)
    _validate_envelope(record)


@dataclass(frozen=True)
class PurgedPrefix:
    """Onde o journal recomeça depois de um expurgo de partes fechadas.

    `open_segment` é o segmento iniciado no trecho removido e ainda aberto
    na primeira parte restante; None quando ela começa em `segment_start`.
    """

    first_part: int
    first_sequence: int
    open_segment: str | None

    def __post_init__(self) -> None:
        if type(self.first_part) is not int or not 1 <= self.first_part <= _MAX_PART:
            raise ValueError("first_part fora do intervalo")
        # Toda parte fechada tem ao menos um registro.
        if type(self.first_sequence) is not int or self.first_sequence < self.first_part:
            raise ValueError("first_sequence incompatível com first_part")
        if self.open_segment is not None and (
            not isinstance(self.open_segment, str) or _SLUG.fullmatch(self.open_segment) is None
        ):
            raise ValueError("open_segment: slug inválido")

    def to_dict(self) -> dict:
        return {
            "schema_version": 1,
            "first_part": self.first_part,
            "first_sequence": self.first_sequence,
            "open_segment": self.open_segment,
        }


def read_retention_marker(directory: Path | str) -> PurgedPrefix | None:
    """Lê `retention.json`; ausente significa journal íntegro desde a parte 0."""
    path = Path(directory) / RETENTION_MARKER
    try:
        with path.open("rb") as handle:
            raw = handle.read(_MARKER_MAX_BYTES + 1)
    except FileNotFoundError:
        return None
    try:
        if len(raw) > _MARKER_MAX_BYTES:
            raise ValueError("marcador grande demais")
        data = json.loads(
            raw.decode("utf-8"), object_pairs_hook=_unique_object, parse_constant=_reject_constant
        )
        if not isinstance(data, dict) or data.keys() != _MARKER_FIELDS:
            raise ValueError("campos do marcador incompatíveis")
        if type(data["schema_version"]) is not int or data["schema_version"] != 1:
            raise ValueError("schema_version do marcador deve ser 1")
        return PurgedPrefix(data["first_part"], data["first_sequence"], data["open_segment"])
    except (ValueError, RecursionError) as error:  # UnicodeError é ValueError
        raise JournalFormatError(f"{RETENTION_MARKER}: {error}") from error


def iter_journal(
    directory: Path | str,
    *,
    diagnostics: list[str] | None = None,
    recover_truncated_tail: bool = True,
) -> Iterator[dict]:
    """Valida envelopes sem carregar todo o conteúdo histórico em memória.

    Captura os nomes das partes no início da iteração. Somente o fragmento
    final sem LF da última parte pode ser ignorado; um segmento aberto no
    EOF mantém o prefixo válido e produz diagnóstico, quando solicitado.
    Sem coletor de diagnósticos, a recuperação de fragmento emite UserWarning.
    Com `retention.json` (expurgo), começa na parte e sequência que ele indica;
    partes abaixo dele aguardam remoção e são ignoradas.
    """
    directory = Path(directory)
    yield from _iter_records(
        directory, read_retention_marker(directory), diagnostics, recover_truncated_tail
    )


def _iter_records(
    directory: Path,
    prefix: PurgedPrefix | None,
    diagnostics: list[str] | None,
    recover_truncated_tail: bool,
) -> Iterator[dict]:
    first_part = 0 if prefix is None else prefix.first_part
    parts, leftover = _select_parts(directory, first_part)
    state = _OrderState.resume(prefix)
    if prefix is not None and diagnostics is not None:
        diagnostics.extend(_purged_prefix_diagnostics(prefix, leftover))
    location = parts[0].name
    last_index = len(parts) - 1
    for part_index, part in enumerate(parts):
        with part.open("rb") as handle:
            for line_number, line in enumerate(handle, 1):
                location = f"{part.name}:{line_number}"
                if line.endswith(b"\n"):
                    yield _accept_line(line, location, state)
                else:
                    recoverable = recover_truncated_tail and part_index == last_index
                    _skip_unterminated_tail(location, recoverable, diagnostics)
    if state.active_segment is not None and diagnostics is not None:
        diagnostics.append(f"{location}: segmento incompleto: {state.active_segment}")


def _select_parts(directory: Path, first_part: int) -> tuple[list[Path], list[Path]]:
    """(partes a ler, partes abaixo do expurgo); valida nomes e continuidade."""
    parts = sorted(path for path in directory.iterdir() if path.suffix.lower() == ".jsonl")
    for part in parts:
        if _PART_NAME.fullmatch(part.name) is None:
            raise JournalFormatError(f"{part.name}: nome de parte inválido")
    leftover = [part for part in parts if int(part.name[:6]) < first_part]
    parts = parts[len(leftover) :]
    if not parts:
        raise JournalFormatError(f"{directory}: nenhuma parte do journal encontrada")
    for index, part in enumerate(parts, first_part):
        expected_name = f"{index:06d}.jsonl"
        if part.name != expected_name:
            raise JournalFormatError(f"{part.name}: parte ausente: {expected_name}")
    return parts, leftover


def _purged_prefix_diagnostics(prefix: PurgedPrefix, leftover: list[Path]) -> list[str]:
    messages = [
        f"prefixo expurgado: partes 0-{prefix.first_part - 1}, "
        f"sequências 0-{prefix.first_sequence - 1}"
    ]
    if leftover:
        messages.append(f"{len(leftover)} parte(s) expurgada(s) aguardando remoção")
    return messages


def _skip_unterminated_tail(
    location: str, recoverable: bool, diagnostics: list[str] | None
) -> None:
    """Só o fragmento final da última parte é tolerado; o resto é corrupção."""
    if not recoverable:
        raise JournalFormatError(f"{location}: linha incompleta sem LF")
    message = f"{location}: fragmento final sem LF ignorado"
    if diagnostics is not None:
        diagnostics.append(message)
    else:
        # 3 = quem itera o journal, como antes da extração deste helper.
        warnings.warn(message, UserWarning, stacklevel=3)


def _accept_line(line: bytes, location: str, state: _OrderState) -> dict:
    try:
        record = json.loads(
            line.decode("utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
        validate_record(record)
        state.advance(record)
    except (ValueError, UnicodeError, RecursionError) as error:
        raise JournalFormatError(f"{location}: {error}") from error
    return record


class _OrderState:
    """Ordem entre registros: sequência contígua, sessão única e segmentos."""

    def __init__(self, expected_sequence: int, active_segment: str | None) -> None:
        self.expected_sequence = expected_sequence
        self.session_id: str | None = None
        self.active_segment = active_segment
        self.used_segments: set[str] = {active_segment} if active_segment is not None else set()

    @classmethod
    def resume(cls, prefix: PurgedPrefix | None) -> _OrderState:
        if prefix is None:
            return cls(0, None)
        return cls(prefix.first_sequence, prefix.open_segment)

    def advance(self, record: dict) -> None:
        if record["sequence"] != self.expected_sequence:
            raise ValueError(f"sequence esperada: {self.expected_sequence}")
        if self.session_id is not None and record["session_id"] != self.session_id:
            raise ValueError("session_id divergente")
        self._track_segment(record["kind"], record["segment_id"])
        self.session_id = record["session_id"]
        self.expected_sequence += 1

    def _track_segment(self, kind: str, segment_id: str) -> None:
        if kind == "segment_start":
            if self.active_segment is not None:
                raise ValueError("segment_start antes do fechamento anterior")
            if segment_id in self.used_segments:
                raise ValueError("segment_id reutilizado")
            self.used_segments.add(segment_id)
            self.active_segment = segment_id
        elif self.active_segment != segment_id:
            raise ValueError("registro sem segment_start compatível")
        elif kind in ("segment_end", "segment_interrupted"):
            self.active_segment = None
