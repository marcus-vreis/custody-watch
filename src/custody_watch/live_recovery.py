"""Supervisor sequencial: uma lacuna encerra toda associação, nunca a restaura."""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from functools import partial
from itertools import chain

from .aovivo import CameraAoVivo, CaptureGap, processa
from .event_journal import JournalWriter
from .events import EventLog
from .terminal_bag_archive import TerminalArchiveUnavailable

# Próximo passo do supervisor depois de cada conexão.
_DONE, _STOP, _RETRY = "done", "stop", "retry"

# Limite de abertura e de leitura da captura de rede no OpenCV/FFmpeg
# (CAP_PROP_OPEN_TIMEOUT_MSEC / CAP_PROP_READ_TIMEOUT_MSEC). Sem ele o open de uma
# fonte inalcançável levou 89,9 s e uma leitura parada 30 s (medido em 2026-12-11,
# cv2 5.0.0 / FFmpeg 61.7, Windows). 10 s cobre o handshake de RTSP/HTTP de uma
# câmera saudável com folga e mantém o pior caso de parada curto.
DEFAULT_CAPTURE_TIMEOUT_S = 10.0

# Prazo de margem sobre as chamadas nativas, fora do controle do limite acima
# (resolução de nome, fechamento do socket, agendamento da thread).
CLOSE_TIMEOUT_MARGIN_S = 10.0


def close_timeout_for(capture_timeout_s: float) -> float:
    """Prazo do release derivado do limite da captura.

    A chamada nativa que pode estar presa é um open ou um read, cada um limitado
    a `capture_timeout_s`; o release só roda quando ela volta. Dois limites cobrem
    um read que expira logo antes de o open seguinte começar, e a margem fixa
    cobre o que o limite não alcança. Quem baixar um sem o outro quebra
    `tests/test_live_recovery.py`.
    """
    return 2 * capture_timeout_s + CLOSE_TIMEOUT_MARGIN_S


# O release nativo só roda depois que o open/read nativo volta; com a captura
# presa, parar/Ctrl+C espera até este prazo. Era 120 s (pior caso de open sem
# limite, 89,9 s) antes de a fábrica de captura passar o limite ao OpenCV.
DEFAULT_CLOSE_TIMEOUT_S = close_timeout_for(DEFAULT_CAPTURE_TIMEOUT_S)


@dataclass(frozen=True)
class RecoveryPolicy:
    attempts: int = 3
    backoff_s: float = 1.0
    max_backoff_s: float = 30.0
    close_timeout_s: float = DEFAULT_CLOSE_TIMEOUT_S

    def __post_init__(self):
        if type(self.attempts) is not int or self.attempts < 0:
            raise ValueError("attempts: esperado inteiro não negativo")
        for field in ("backoff_s", "max_backoff_s", "close_timeout_s"):
            value = getattr(self, field)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{field}: esperado número finito positivo")


@dataclass(frozen=True)
class _Attempt:
    camera: CameraAoVivo
    reason: str
    fatal: str | None
    closed: bool
    archived: bool
    gap_start: float


class LiveRecovery:
    """Abre captura na thread leitora; reseta backend só após confirmar sua saída.

    As fábricas são injetadas para exercitar falhas sem RTSP nem modelo real.
    detector_factory deve construir um backend novo, sem compartilhar predictor.
    O orçamento de retries é por interrupção; publicar um novo frame o renova.
    Guarda apenas a sessão atual; o journal conserva os segmentos anteriores.
    """

    def __init__(
        self,
        *,
        capture_factory,
        detector_factory,
        session_factory,
        journal: JournalWriter,
        painel,
        health,
        stop: threading.Event,
        policy: RecoveryPolicy | None = None,
        event_tail: int = 1000,
        on_session=None,
        on_processed=None,
        escala_uniforme=False,
        clock=time.monotonic,
        wait=None,
    ):
        self.capture_factory = capture_factory
        self.detector_factory = detector_factory
        self.session_factory = session_factory
        self.journal, self.painel, self.health, self.stop = journal, painel, health, stop
        self.policy = policy if policy is not None else RecoveryPolicy()
        self.event_tail = event_tail
        self.on_session, self.on_processed = on_session, on_processed
        self.escala_uniforme, self.clock = escala_uniforme, clock
        self.wait = wait if wait is not None else stop.wait
        self.session = None
        self.camera = None
        self._lock = threading.Lock()
        self._status = {
            "state": "initializing",
            "reason": None,
            "retries": 0,
            "total_retries": 0,
            "backoff_s": None,
            "detector_load_s": None,
        }

    def snapshot(self) -> dict:
        with self._lock:
            return dict(self._status)

    def _status_update(self, **values):
        with self._lock:
            self._status.update(values)

    def _published(self):
        self._status_update(state="active", reason=None, retries=0, backoff_s=None)
        if self.on_processed is not None:
            self.on_processed()

    def _route(self, session, segment_id=None):
        if self.on_session is not None:
            self.on_session(session, segment_id)

    def _archive(self, reason, gap_start):
        if self.stop.is_set():
            return self.journal.finish_segment(reason="user_stop")
        return self.journal.finish_segment(interrupted=True, reason=reason, gap_start_s=gap_start)

    def run(self) -> None:
        gap_start = None
        try:
            while not self.stop.is_set():
                if gap_start is None:
                    gap_start = self.clock()
                attempt = self._attempt(gap_start)
                gap_start = attempt.gap_start
                step = self._next_step(attempt)
                if step == _DONE:
                    return
                if step == _STOP:
                    break
            self.health.finish("stopped", "user_stop")
            self._status_update(state="stopped", reason="user_stop", backoff_s=None)
        except KeyboardInterrupt:
            self.stop.set()
            self.health.finish("stopped", "user_stop")
            self._status_update(state="stopped", reason="user_stop")
            raise

    def _attempt(self, gap_start) -> _Attempt:
        """Uma conexão: abre a câmera, processa até a lacuna e arquiva o segmento."""
        self._status_update(state="connecting", backoff_s=None)
        self.health.restart()
        camera = self.camera = CameraAoVivo(
            None,
            capture_factory=self.capture_factory,
            relogio=self.clock,
            parar=self.stop,
            source_health=self.health,
            perfil=self.painel.perfil,
        )
        reason, fatal = "read_failed", None
        stream = iter(camera)
        try:
            first = next(stream, None)
            if first is not None and not self.stop.is_set():
                if self._segment_open(camera, first, gap_start):
                    self._process_segment(camera, first, stream)
                else:
                    fatal = "journal_failed"
            reason = self.health.snapshot()["reason"] or "read_failed"
            if camera.last_received_at is not None:
                gap_start = camera.last_received_at
        except CaptureGap as gap:
            reason, gap_start = "source_stale", gap.start_s
        except KeyboardInterrupt:
            self.stop.set()
            raise
        except Exception as error:
            reason, fatal = "processing_exception", self._processing_fatal(error)
            self.health.finish("interrupted", reason)
        finally:
            self._route(None)
            camera.close(reason=reason)
            closed = camera.wait_closed(self.policy.close_timeout_s)
            archived = self._archive(reason, gap_start)
        return _Attempt(camera, reason, fatal, closed, archived, gap_start)

    def _segment_open(self, camera, first, gap_start) -> bool:
        """Reaproveita o segmento aberto ou abre um; False se o journal recusou."""
        return (
            self.journal.segment_id is not None
            or self.journal.start_segment(
                gap_start_s=gap_start, gap_end_s=camera.received_at(first[0])
            )
            is not None
        )

    def _process_segment(self, camera, first, stream) -> None:
        segment = self.journal.segment_id
        log = EventLog(
            max_events=self.event_tail,
            sink=partial(self.journal.emit, segment_id=segment),
        )
        self.session = self.session_factory(log)
        self._status_update(state="loading_detector")
        started = self.clock()
        detector = self.detector_factory()
        self._status_update(detector_load_s=max(0.0, self.clock() - started))
        self._route(self.session, segment)
        processa(
            chain((first,), stream),
            detector,
            self.session,
            self.painel,
            parar=self.stop,
            source_health=self.health,
            capture_time=camera.received_at,
            escala_uniforme=self.escala_uniforme,
            scope={
                "session_id": self.journal.session_id,
                "segment_id": segment,
            },
            on_processed=self._published,
            propagate_capture_gap=True,
        )
        # O closure anterior precisa morrer antes de criar outro YOLO:
        # BaseTrack._count é global na versão auditada.
        del detector

    def _processing_fatal(self, error) -> str:
        if isinstance(error, TerminalArchiveUnavailable) or (
            self.session is not None and self.session.retention_status()["state"] == "failed"
        ):
            return "archive_failed"
        return "processing_failed"

    def _next_step(self, attempt: _Attempt) -> str:
        """Decide, na ordem de prioridade, entre encerrar, parar ou tentar de novo."""
        if not attempt.closed:
            self._status_update(state="failed", reason="cleanup_unconfirmed")
            return _DONE
        if not attempt.archived:
            self._status_update(state="failed", reason="journal_failed")
            return _DONE
        if self.stop.is_set():
            return _STOP
        if attempt.camera.permanent_error or attempt.fatal is not None:
            self._status_update(state="failed", reason=attempt.fatal or "permanent_source_error")
            return _DONE
        return self._backoff(attempt.reason)

    def _backoff(self, reason) -> str:
        status = self.snapshot()
        if status["retries"] >= self.policy.attempts:
            self._status_update(state="exhausted", reason=reason)
            return _DONE
        retry = status["retries"] + 1
        delay = self._backoff_delay(retry)
        self._status_update(
            state="backoff",
            reason=reason,
            retries=retry,
            total_retries=status["total_retries"] + 1,
            backoff_s=delay,
        )
        if self.wait(delay):
            return _STOP
        return _RETRY

    def _backoff_delay(self, retry) -> float:
        # Multiplicação saturada não estoura para um orçamento muito grande.
        delay = min(self.policy.backoff_s, self.policy.max_backoff_s)
        for _ in range(min(retry - 1, 1024)):
            delay = min(delay * 2.0, self.policy.max_backoff_s)
            if delay == self.policy.max_backoff_s:
                break
        return delay
