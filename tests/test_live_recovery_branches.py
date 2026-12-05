"""Caracterização de `LiveRecovery.run`: fixa o comportamento atual de cada ramo.

Sem rede, modelo nem GPU: capturas, detector e relógio são sintéticos. Os asserts
descrevem o que o operador observa (estado, motivo, tentativas, journal), não a
ordem interna das chamadas.
"""

import threading

import numpy as np
import pytest

from custody_watch.config import Config
from custody_watch.event_journal import JournalWriter
from custody_watch.journal_reader import iter_journal
from custody_watch.live_recovery import LiveRecovery, RecoveryPolicy
from custody_watch.orchestrator import LiveSession
from custody_watch.painel import Painel
from custody_watch.source_health import SourceHealth
from custody_watch.terminal_bag_archive import TerminalArchiveUnavailable
from tests.test_live_recovery import Capture
from tests.test_occlusion import PLANO

STALE = "source_stale"
USER_STOP = "user_stop"
READ_FAILED = "read_failed"
PROCESSING = "processing_exception"
KIND = "kind"
START = "segment_start"
INTERRUPTED = "segment_interrupted"
END = "segment_end"
FRAME = np.zeros((24, 32, 3), np.uint8)


class Clock:
    """Relógio manual: o tempo só anda quando o teste ou a captura mandam."""

    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class Scripted:
    """Captura que entrega um quadro por leitura, avançando o relógio compartilhado.

    `steps` é a lista de instantes; esgotada, a leitura falha. Cada leitura a
    partir da segunda espera `gate`, liberado pelo teste quando o quadro anterior
    já foi processado, para que nada seja descartado por concorrência.
    """

    def __init__(self, clock, steps, gate=None):
        self.clock, self.steps, self.gate = clock, list(steps), gate
        self.released, self.reads = False, 0

    def read(self):
        if self.reads and self.gate is not None:
            assert self.gate.wait(2)
        if self.reads >= len(self.steps):
            return False, None
        self.clock.t = self.steps[self.reads]
        self.reads += 1
        return True, FRAME

    def release(self):
        self.released = True


class FailingSession(LiveSession):
    """Sessão cuja alimentação falha e cujo arquivo terminal está em falha."""

    def feed(self, t, tracked):
        raise RuntimeError("private-detail")

    def retention_status(self):
        return {"state": "failed"}


def build(tmp_path, factory, clock=None, **kwargs):
    clock = clock if clock is not None else Clock()
    health = SourceHealth("live", clock=clock)
    writer = JournalWriter(tmp_path)
    recovery = LiveRecovery(
        capture_factory=factory,
        detector_factory=kwargs.pop("detector_factory", lambda: lambda _image: []),
        session_factory=kwargs.pop(
            "session_factory", lambda log: LiveSession(PLANO, Config(), events=log)
        ),
        journal=writer,
        painel=Painel(source_health=health),
        health=health,
        stop=kwargs.pop("stop", threading.Event()),
        policy=kwargs.pop("policy", RecoveryPolicy(attempts=0)),
        clock=clock,
        **kwargs,
    )
    return recovery, writer, clock


def lifecycle(writer):
    return [
        (r[KIND], r["payload"]["reason"])
        for r in iter_journal(writer.directory)
        if r[KIND] != "event"
    ]


def test_lacuna_de_recepcao_vira_source_stale_com_inicio_da_lacuna_no_journal(tmp_path):
    clock, gate = Clock(), threading.Event()
    captures = [Scripted(clock, [100.0, 200.0], gate), Scripted(clock, [])]
    opened, states = [], []

    def factory():
        opened.append(1)
        return captures[len(opened) - 1]

    def wait(delay):
        states.append((recovery.snapshot(), delay))
        return False

    recovery, writer, _ = build(
        tmp_path,
        factory,
        clock,
        policy=RecoveryPolicy(attempts=1, backoff_s=0.5),
        wait=wait,
        on_processed=gate.set,
    )
    try:
        recovery.run()
    finally:
        gate.set()
        writer.close()
    (backoff, delay) = states[0]
    assert (backoff["state"], backoff["reason"], backoff["retries"]) == ("backoff", STALE, 1)
    assert (backoff["total_retries"], delay) == (1, 0.5)
    rows = [r for r in iter_journal(writer.directory) if r[KIND] == INTERRUPTED]
    assert [r["payload"]["reason"] for r in rows] == [STALE]
    assert rows[0]["payload"]["gap_start_s"] == 100.0
    assert recovery.snapshot()["state"] == "exhausted"
    assert all(c.released for c in captures)


def test_orcamento_de_retries_e_renovado_quando_um_quadro_e_publicado(tmp_path):
    clock = Clock()
    captures = iter([Scripted(clock, [1.0]), Scripted(clock, [2.0]), Scripted(clock, [])])
    waits = []
    recovery, writer, _ = build(
        tmp_path,
        lambda: next(captures),
        clock,
        policy=RecoveryPolicy(attempts=1, backoff_s=0.25),
        wait=lambda delay: waits.append(delay) or False,
    )
    try:
        recovery.run()
    finally:
        writer.close()
    status = recovery.snapshot()
    assert (status["state"], status["reason"]) == ("exhausted", READ_FAILED)
    assert (status["retries"], status["total_retries"]) == (1, 2)
    assert waits == [0.25, 0.25]
    reasons = [reason for kind, reason in lifecycle(writer) if kind == START]
    assert reasons == ["start", "reconnected"]


def test_backoff_dobra_ate_o_teto_a_cada_tentativa(tmp_path):
    waits = []
    recovery, writer, _ = build(
        tmp_path,
        Capture,
        policy=RecoveryPolicy(attempts=5, backoff_s=1.0, max_backoff_s=6.0),
        wait=lambda delay: waits.append(delay) or False,
    )
    try:
        recovery.run()
    finally:
        writer.close()
    assert waits == [1.0, 2.0, 4.0, 6.0, 6.0]
    assert recovery.snapshot()["total_retries"] == 5


def test_ctrl_c_no_detector_para_tudo_fecha_o_segmento_e_repropaga(tmp_path):
    clock, stop, routed = Clock(), threading.Event(), []
    capture = Scripted(clock, [1.0])

    def detector():
        def detect(_image):
            raise KeyboardInterrupt

        return detect

    recovery, writer, _ = build(
        tmp_path,
        lambda: capture,
        clock,
        stop=stop,
        detector_factory=detector,
        on_session=lambda session, segment: routed.append((session is None, segment)),
    )
    try:
        with pytest.raises(KeyboardInterrupt):
            recovery.run()
    finally:
        writer.close()
    status = recovery.snapshot()
    assert (status["state"], status["reason"]) == ("stopped", USER_STOP)
    assert stop.is_set()
    assert capture.released
    assert lifecycle(writer) == [(START, "start"), (END, USER_STOP)]
    assert routed[-1] == (True, None)


def test_ctrl_c_no_backoff_para_tudo_e_repropaga_mantendo_o_ultimo_backoff(tmp_path):
    stop, waits = threading.Event(), []

    def wait(delay):
        waits.append(recovery.snapshot())
        raise KeyboardInterrupt

    recovery, writer, _ = build(
        tmp_path,
        lambda: Capture(1),
        stop=stop,
        policy=RecoveryPolicy(attempts=3, backoff_s=0.5),
        wait=wait,
    )
    try:
        with pytest.raises(KeyboardInterrupt):
            recovery.run()
    finally:
        writer.close()
    assert [(s["state"], s["reason"], s["retries"]) for s in waits] == [("backoff", READ_FAILED, 1)]
    status = recovery.snapshot()
    assert (status["state"], status["reason"]) == ("stopped", USER_STOP)
    # O except externo não zera backoff_s, ao contrário da saída normal do laço.
    assert (status["retries"], status["total_retries"], status["backoff_s"]) == (1, 1, 0.5)
    assert stop.is_set()
    health = recovery.health.snapshot()
    assert (health["state"], health["reason"]) == ("stopped", USER_STOP)
    assert lifecycle(writer) == [(START, "start"), (INTERRUPTED, READ_FAILED)]


def test_falha_de_sessao_com_arquivo_terminal_indisponivel_e_fatal_sem_vazar(tmp_path):
    calls = []

    def session_factory(_log):
        raise TerminalArchiveUnavailable("private-path/terminal.sqlite")

    recovery, writer, _ = build(
        tmp_path,
        lambda: calls.append(1) or Capture(1),
        session_factory=session_factory,
        policy=RecoveryPolicy(attempts=3, backoff_s=0.001),
    )
    try:
        recovery.run()
    finally:
        writer.close()
    status = recovery.snapshot()
    assert (status["state"], status["reason"]) == ("failed", "archive_failed")
    assert "private" not in str(status)
    assert calls == [1]
    assert lifecycle(writer) == [(START, "start"), (INTERRUPTED, PROCESSING)]


def test_sessao_com_retencao_em_falha_promove_erro_comum_a_archive_failed(tmp_path):
    calls = []
    recovery, writer, _ = build(
        tmp_path,
        lambda: calls.append(1) or Capture(1),
        session_factory=lambda log: FailingSession(PLANO, Config(), events=log),
        policy=RecoveryPolicy(attempts=3, backoff_s=0.001),
    )
    try:
        recovery.run()
    finally:
        writer.close()
    status = recovery.snapshot()
    assert (status["state"], status["reason"]) == ("failed", "archive_failed")
    assert "private" not in str(status)
    assert calls == [1]


def test_journal_fechado_antes_do_primeiro_quadro_falha_sem_criar_sessao(tmp_path):
    sessions, detectors, calls = [], [], []

    def session_factory(log):
        sessions.append(log)
        return LiveSession(PLANO, Config(), events=log)

    recovery, writer, _ = build(
        tmp_path,
        lambda: calls.append(Capture(1)) or calls[-1],
        session_factory=session_factory,
        detector_factory=lambda: detectors.append(1),
    )
    writer.close()
    recovery.run()
    status = recovery.snapshot()
    assert (status["state"], status["reason"]) == ("failed", "journal_failed")
    assert sessions == []
    assert detectors == []
    assert len(calls) == 1
    assert calls[0].released


def test_parada_com_leitura_travada_arquiva_user_stop_mas_falha_o_cleanup(tmp_path):
    stop, gate, reading = threading.Event(), threading.Event(), threading.Event()

    class Blocking(Capture):
        def read(self):
            reading.set()
            return super().read()

    capture = Blocking(0, gate)
    recovery, writer, _ = build(
        tmp_path, lambda: capture, stop=stop, policy=RecoveryPolicy(close_timeout_s=0.05)
    )
    worker = threading.Thread(target=recovery.run, daemon=True)
    worker.start()
    try:
        assert reading.wait(2)
        stop.set()
        worker.join(2)
        assert not worker.is_alive()
        status = recovery.snapshot()
        assert (status["state"], status["reason"]) == ("failed", "cleanup_unconfirmed")
        assert lifecycle(writer) == [(START, "start"), (END, USER_STOP)]
        assert not capture.released
    finally:
        gate.set()
        assert recovery.camera.wait_closed(2)
        writer.close()
    assert capture.released


def test_estados_intermediarios_tempo_de_carga_e_roteamento_da_sessao(tmp_path):
    clock, seen, routed = Clock(), [], []
    capture = Scripted(clock, [1.0])

    def detector_factory():
        seen.append(recovery.snapshot()["state"])
        clock.t += 2.5
        return lambda _image: []

    recovery, writer, _ = build(
        tmp_path,
        lambda: capture,
        clock,
        detector_factory=detector_factory,
        on_session=lambda session, segment: routed.append((session is None, segment)),
    )
    try:
        recovery.run()
    finally:
        writer.close()
    assert seen == ["loading_detector"]
    status = recovery.snapshot()
    assert status["detector_load_s"] == 2.5
    assert (status["state"], status["reason"]) == ("exhausted", READ_FAILED)
    segment = next(r["segment_id"] for r in iter_journal(writer.directory) if r[KIND] == START)
    assert routed == [(False, segment), (True, None)]
