"""Caracterização de `processa` e `CameraAoVivo`: um teste por ramo observável.

Câmeras, relógios e detectores são sintéticos. Onde a ordem entre threads
mudaria o resultado, a captura avança em passo travado (`Stepped`): a leitura
seguinte só acontece depois que o consumidor recebeu o quadro anterior.
"""

import threading

import numpy as np
import pytest

from custody_watch import aovivo
from custody_watch.aovivo import CameraAoVivo, CaptureGap, PermanentSourceError, processa
from custody_watch.config import Config
from custody_watch.orchestrator import LiveSession
from custody_watch.painel import Painel
from custody_watch.source_health import SourceHealth
from custody_watch.tracking import TrackedDetection
from tests.test_occlusion import PLANO

STALE = "source_stale"
USER_STOP = "user_stop"
CAPTURE_EXC = "capture_exception"
INTERRUPTED = "interrupted"
STOPPED = "stopped"
IMAGE = np.zeros((24, 32, 3), np.uint8)


def frames(count, step=0.5):
    return [(i * step, IMAGE) for i in range(count)]


def sem_deteccao(_image):
    return []


def sessao():
    return LiveSession(PLANO, Config())


def state_reason(health):
    snap = health.snapshot()
    return snap["state"], snap["reason"]


def pessoa(altura, track=1):
    return TrackedDetection(track, "person", (10.0, 10.0, 60.0, 10.0 + altura))


class Clock:
    def __init__(self, t=0.0):
        self.t = t

    def __call__(self):
        return self.t


class Stepped:
    """Entrega um quadro por leitura, esperando o consumidor entre uma e outra."""

    def __init__(self, count, fail_with=None, block_after=False):
        self.count, self.fail_with, self.block_after = count, fail_with, block_after
        self.go, self.entered, self.released = threading.Event(), threading.Event(), False
        self.go.set()
        self.reads = 0

    def read(self):
        assert self.go.wait(2)
        self.go.clear()
        if self.reads >= self.count:
            if self.fail_with is not None:
                raise self.fail_with
            if self.block_after:
                self.entered.set()
                assert self.go.wait(5)
            return False, None
        self.reads += 1
        return True, IMAGE

    def release(self):
        self.released = True


def drain(camera, stepped):
    """Consome todos os quadros liberando a próxima leitura a cada um."""
    got = []
    for item in camera:
        got.append(item)
        stepped.go.set()
    return got


# ---------------------------------------------------------------- processa


def test_fonte_live_sem_capture_time_e_recusada_antes_de_consumir_quadros():
    consumed = []

    def source():
        consumed.append(1)
        yield 0.0, IMAGE

    health, quadros, session, painel = SourceHealth("live"), source(), sessao(), Painel()
    with pytest.raises(ValueError, match="capture_time"):
        processa(quadros, sem_deteccao, session, painel, source_health=health)
    assert consumed == []
    assert health.snapshot()["received_frames"] == 0


def test_arquivo_conclui_com_end_of_file_e_publica_escopo_e_callback():
    health, calls = SourceHealth("file"), []
    painel, scope = Painel(), {"session_id": "s1", "segment_id": "g1"}

    processa(
        frames(3),
        sem_deteccao,
        sessao(),
        painel,
        source_health=health,
        scope=scope,
        on_processed=lambda: calls.append(1),
    )

    snap = health.snapshot()
    assert (snap["state"], snap["reason"]) == ("completed", "end_of_file")
    assert (snap["received_frames"], snap["processed_frames"]) == (3, 3)
    assert snap["processed_media_t"] == 1.0
    assert len(calls) == 3
    estado = painel.estado()
    assert (estado["session_id"], estado["segment_id"], estado["quadros"]) == ("s1", "g1", 3)
    assert painel.jpeg("g1") is not None
    assert painel.jpeg("outro") is None


def test_fonte_live_usa_capture_time_do_leitor_para_medir_atraso_de_processamento():
    clock = Clock(10.0)
    health = SourceHealth("live", clock=clock)

    def detect(_image):
        clock.t = 13.5
        return []

    processa(
        frames(1), detect, sessao(), Painel(), source_health=health, capture_time=lambda t: 12.0
    )

    snap = health.snapshot()
    assert snap["processing_delay_s"] == 1.5
    assert snap["image_age_s"] == 1.5
    assert snap["received_frames"] == 0
    assert snap["state"] == "initializing"


def test_excecao_do_detector_marca_processing_exception_e_repropaga():
    health, quadros, session, painel = SourceHealth("file"), frames(2), sessao(), Painel()

    def detect(_image):
        raise RuntimeError("falha")

    with pytest.raises(RuntimeError, match="falha"):
        processa(quadros, detect, session, painel, source_health=health)
    assert state_reason(health) == (INTERRUPTED, "processing_exception")


def test_ctrl_c_no_laco_marca_user_stop_e_repropaga():
    health, session, painel = SourceHealth("file"), sessao(), Painel()

    def source():
        yield 0.0, IMAGE
        raise KeyboardInterrupt

    quadros = source()
    with pytest.raises(KeyboardInterrupt):
        processa(quadros, sem_deteccao, session, painel, source_health=health)
    assert state_reason(health) == (STOPPED, USER_STOP)


def test_lacuna_so_sobe_quando_pedido_e_marca_source_stale_nos_dois_casos():
    def source():
        yield 0.0, IMAGE
        raise CaptureGap(1.0, 2.0)

    quiet = SourceHealth("file")
    processa(source(), sem_deteccao, sessao(), Painel(), source_health=quiet)
    assert state_reason(quiet) == (INTERRUPTED, STALE)

    loud, quadros, session, painel = SourceHealth("file"), source(), sessao(), Painel()
    with pytest.raises(CaptureGap) as gap:
        processa(
            quadros,
            sem_deteccao,
            session,
            painel,
            source_health=loud,
            propagate_capture_gap=True,
        )
    assert (gap.value.start_s, gap.value.end_s) == (1.0, 2.0)
    assert state_reason(loud) == (INTERRUPTED, STALE)


def test_lacuna_sem_source_health_e_engolida_ou_propagada_conforme_o_pedido():
    def source():
        yield 0.0, IMAGE
        raise CaptureGap(1.0)

    session = sessao()
    processa(source(), sem_deteccao, session, Painel())
    assert session.frames == 1
    quadros, outra, painel = source(), sessao(), Painel()
    with pytest.raises(CaptureGap):
        processa(quadros, sem_deteccao, outra, painel, propagate_capture_gap=True)


def test_parar_no_meio_encerra_como_user_stop_e_nao_como_completed():
    parar, health = threading.Event(), SourceHealth("file")
    session = sessao()

    processa(
        frames(5),
        sem_deteccao,
        session,
        Painel(),
        parar=parar,
        source_health=health,
        on_processed=parar.set,
    )

    assert session.frames == 1
    assert state_reason(health) == (STOPPED, USER_STOP)


def test_sem_source_health_o_laco_roda_e_a_excecao_do_detector_sobe_crua():
    session = sessao()
    processa(frames(2), sem_deteccao, session, Painel())
    assert session.frames == 2

    def detect(_image):
        raise RuntimeError("sem saude")

    quadros, outra, painel = frames(1), sessao(), Painel()
    with pytest.raises(RuntimeError, match="sem saude"):
        processa(quadros, detect, outra, painel)


def test_escala_uniforme_com_alturas_parecidas_nao_gera_aviso():
    painel = Painel()
    proximas = iter([[pessoa(200.0)] for _ in range(25)])

    processa(
        frames(25, 0.1),
        lambda _i: next(proximas),
        sessao(),
        painel,
        escala_uniforme=True,
    )

    assert painel.estado()["avisos"] == []


def test_escala_so_considera_pessoas_nas_alturas():
    painel = Painel()
    cena = []
    for i in range(25):
        mala = TrackedDetection(9, "suitcase", (0.0, 0.0, 5.0, 400.0 if i % 2 else 20.0))
        cena.append([pessoa(100.0), mala])
    proximas = iter(cena)

    processa(
        frames(25, 0.1),
        lambda _i: next(proximas),
        sessao(),
        painel,
        escala_uniforme=True,
    )

    assert painel.estado()["avisos"] == []


def test_amostra_de_alturas_para_no_teto_e_o_aviso_deixa_de_ser_reavaliado(monkeypatch):
    monkeypatch.setattr(aovivo, "AMOSTRA_MAX_ESCALA", 30)
    painel = Painel()
    alturas = [100.0] * 30 + [100.0 if i % 2 else 400.0 for i in range(20)]
    proximas = iter([[pessoa(h)] for h in alturas])

    processa(
        frames(50, 0.1),
        lambda _i: next(proximas),
        sessao(),
        painel,
        escala_uniforme=True,
    )

    assert painel.estado()["avisos"] == []


def test_sem_teto_as_mesmas_alturas_geram_o_aviso():
    painel = Painel()
    alturas = [100.0] * 30 + [100.0 if i % 2 else 400.0 for i in range(20)]
    proximas = iter([[pessoa(h)] for h in alturas])

    processa(
        frames(50, 0.1),
        lambda _i: next(proximas),
        sessao(),
        painel,
        escala_uniforme=True,
    )

    assert any("--calibration" in aviso for aviso in painel.estado()["avisos"])


# ----------------------------------------------------------- CameraAoVivo


@pytest.mark.parametrize("both", [True, False])
def test_camera_exige_exatamente_uma_fonte_de_captura(both):
    kwargs = {"capture_factory": lambda: Stepped(0)} if both else {}
    captura = Stepped(0) if both else None
    with pytest.raises(ValueError, match="exclusivamente"):
        CameraAoVivo(captura, **kwargs)


def test_fabrica_abre_na_thread_leitora_e_camera_libera_ao_fim():
    opened = []
    stepped = Stepped(2)

    def factory():
        opened.append(threading.current_thread().name)
        return stepped

    camera = CameraAoVivo(None, capture_factory=factory)
    assert opened == []
    got = drain(camera, stepped)

    assert opened == ["camera"]
    assert len(got) + camera.perdidos == 2
    assert camera.wait_closed(2)
    assert stepped.released
    assert not camera.permanent_error


def test_fabrica_com_erro_permanente_marca_flag_e_nao_vaza_a_mensagem():
    health = SourceHealth("live")

    def factory():
        raise PermanentSourceError("rtsp://user:segredo@cam/?token=x")

    camera = CameraAoVivo(None, capture_factory=factory, source_health=health)
    assert list(camera) == []
    assert camera.wait_closed(2)
    assert camera.permanent_error is True
    assert state_reason(health) == (INTERRUPTED, CAPTURE_EXC)
    assert "segredo" not in str(health.snapshot())


def test_erro_comum_de_leitura_nao_e_permanente_e_nao_vaza_a_mensagem():
    health, stepped = SourceHealth("live"), Stepped(1, fail_with=OSError("senha=abc"))
    camera = CameraAoVivo(stepped, source_health=health)

    got = drain(camera, stepped)

    assert len(got) == 1
    assert camera.wait_closed(2)
    assert camera.permanent_error is False
    assert state_reason(health) == (INTERRUPTED, CAPTURE_EXC)
    assert "senha" not in str(health.snapshot())


def test_leitura_que_devolve_falso_termina_como_read_failed():
    health, stepped = SourceHealth("live"), Stepped(0)
    camera = CameraAoVivo(stepped, source_health=health)

    assert list(camera) == []
    assert camera.wait_closed(2)
    assert state_reason(health) == (INTERRUPTED, "read_failed")
    assert camera.last_received_at is None


def test_release_com_erro_faz_wait_closed_falhar_e_marca_capture_exception():
    class BadRelease(Stepped):
        def release(self):
            raise OSError("release")

    health, stepped = SourceHealth("live"), BadRelease(0)
    camera = CameraAoVivo(stepped, source_health=health)

    assert list(camera) == []
    assert camera.encerrada.wait(2)
    assert camera.wait_closed(2) is False
    assert state_reason(health) == (INTERRUPTED, CAPTURE_EXC)


def test_release_com_erro_apos_parada_do_usuario_mantem_user_stop():
    class BadRelease(Stepped):
        def release(self):
            raise OSError("release")

    parar, health, stepped = threading.Event(), SourceHealth("live"), BadRelease(0)
    parar.set()
    camera = CameraAoVivo(stepped, parar=parar, source_health=health)

    assert list(camera) == []
    assert camera.encerrada.wait(2)
    assert camera.wait_closed(2) is False
    assert state_reason(health) == (STOPPED, USER_STOP)


def test_release_com_erro_sem_source_health_so_faz_wait_closed_falhar():
    class BadRelease(Stepped):
        def release(self):
            raise OSError("release")

    camera = CameraAoVivo(BadRelease(0))

    assert list(camera) == []
    assert camera.encerrada.wait(2)
    assert camera.wait_closed(2) is False
    assert camera.permanent_error is False


def test_sem_source_health_salto_de_relogio_nao_vira_lacuna_e_o_quadro_e_entregue():
    times = iter([100.0, 1000.0])
    stepped = Stepped(2)
    camera = CameraAoVivo(stepped, relogio=lambda: next(times))

    got = drain(camera, stepped)

    assert [t for t, _ in got] == [0.0, 900.0]
    assert camera.perdidos == 0
    assert camera.last_received_at == 1000.0
    assert camera.wait_closed(2)
    assert stepped.released


def test_close_antes_de_abrir_nao_chama_a_fabrica_e_registra_o_motivo_pedido():
    calls, health = [], SourceHealth("live")
    camera = CameraAoVivo(None, capture_factory=lambda: calls.append(1), source_health=health)

    camera.close(reason="read_failed")

    assert camera.wait_closed(2)
    assert calls == []
    assert state_reason(health) == (INTERRUPTED, "read_failed")


def test_close_com_captura_ja_aberta_libera_sem_ler():
    stepped = Stepped(5)
    camera = CameraAoVivo(stepped)

    camera.close()

    assert camera.wait_closed(2)
    assert stepped.released
    assert stepped.reads == 0


def test_wait_closed_sem_thread_iniciada_expira_com_falso():
    camera = CameraAoVivo(Stepped(0))
    assert camera.wait_closed(0.01) is False


def test_parar_externo_antes_do_primeiro_quadro_encerra_como_user_stop():
    parar, health = threading.Event(), SourceHealth("live")
    parar.set()
    camera = CameraAoVivo(Stepped(3), parar=parar, source_health=health)

    assert list(camera) == []
    assert camera.wait_closed(2)
    assert state_reason(health) == (STOPPED, USER_STOP)


def test_received_at_so_existe_depois_do_primeiro_quadro_e_soma_a_origem():
    times = iter([100.0, 101.5])
    stepped = Stepped(2)
    camera = CameraAoVivo(stepped, relogio=lambda: next(times))
    with pytest.raises(ValueError, match="nenhum quadro"):
        camera.received_at(0.0)

    got = drain(camera, stepped)

    assert [t for t, _ in got] == [0.0, 1.5]
    assert camera.received_at(1.5) == 101.5
    assert camera.last_received_at == 101.5


def test_lacuna_maior_que_o_prazo_sobe_capture_gap_com_inicio_e_fim_e_nao_entrega_o_quadro():
    times = iter([100.0, 200.0])
    health = SourceHealth("live", stale_after_s=5.0, clock=lambda: 100.0)
    stepped = Stepped(2)
    camera = CameraAoVivo(stepped, relogio=lambda: next(times), source_health=health)
    seen = []

    def consume():
        for item in camera:
            seen.append(item)
            stepped.go.set()

    with pytest.raises(CaptureGap) as gap:
        consume()

    assert (gap.value.start_s, gap.value.end_s) == (100.0, 200.0)
    assert len(seen) == 1
    assert camera.wait_closed(2)
    assert state_reason(health) == (INTERRUPTED, STALE)


def test_fonte_marcada_stale_durante_leitura_travada_sobe_capture_gap_do_ultimo_quadro():
    clock = Clock(10.0)
    health = SourceHealth("live", stale_after_s=5.0, clock=clock)
    stepped = Stepped(1, block_after=True)
    camera = CameraAoVivo(stepped, relogio=lambda: 10.0, source_health=health)
    iterator = iter(camera)

    assert next(iterator)[0] == 0.0
    stepped.go.set()
    assert stepped.entered.wait(2)
    clock.t = 100.0
    with pytest.raises(CaptureGap) as gap:
        next(iterator)
    stepped.go.set()

    assert (gap.value.start_s, gap.value.end_s) == (10.0, None)
    assert camera.wait_closed(2)


def test_fonte_stale_antes_do_primeiro_quadro_estima_inicio_pelo_relogio():
    clock = Clock(0.0)
    health = SourceHealth("live", stale_after_s=5.0, clock=clock)
    stepped = Stepped(1, block_after=True)
    stepped.reads = 1
    camera = CameraAoVivo(stepped, relogio=lambda: 50.0, source_health=health)
    clock.t = 100.0

    iterator = iter(camera)
    with pytest.raises(CaptureGap) as gap:
        next(iterator)
    stepped.go.set()

    assert gap.value.start_s == pytest.approx(45.0)
    assert gap.value.end_s is None
    assert camera.wait_closed(2)
