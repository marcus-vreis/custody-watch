"""O laço ao vivo: de onde vêm os quadros, quem os detecta, para onde vão.

Arquivo e câmera entram pelo mesmo laço, mas marcam o tempo de jeitos
diferentes, e a diferença é o que decide se os limiares valem:

- **Arquivo** tem relógio próprio. O instante é o índice do quadro sobre o
  fps, e nenhum quadro se perde -- se o processador for lento, a tela anda
  em câmera lenta, mas a lógica vê exatamente o que veria em lote. Para
  caber num processador fraco, `passo` pula quadros sem encolher o tempo.
- **Câmera** não espera ninguém. Processar todo quadro de uma câmera mais
  rápida que o detector é acumular atraso sem limite: em uma hora de turno o
  operador estaria vendo o passado. `CameraAoVivo` lê numa thread própria e
  entrega sempre o quadro mais novo, e o instante vem do relógio -- quadro
  perdido é tempo que passou, e contar quadros encolheria cada limiar em
  segundos na proporção dos que se perderam.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .calibration import uniform_scale_warning
from .orchestrator import LiveSession
from .painel import Painel, desenha, estado
from .perfil import PERFIL_NULO, PerfilEstagios
from .source_health import SourceHealth
from .tracking import TrackedDetection
from .types import PERSON_CLASS
from .video import (
    DEFAULT_MIN_CONFIDENCE,
    DEFAULT_TRACKER,
    DEFAULT_WEIGHTS,
    parse_result,
    raw_frames,
)

Detector = Callable[[np.ndarray], list[TrackedDetection]]
Quadros = Iterable[tuple[float, np.ndarray]]


class PermanentSourceError(Exception):
    """Erro que a fábrica declara irrecuperável; nunca expor sua mensagem."""


class CaptureGap(Exception):
    """Uma lacuna real de recepção impede continuidade de identidades."""

    def __init__(self, start_s: float, end_s: float | None = None):
        super().__init__("source_stale")
        self.start_s, self.end_s = start_s, end_s


AMOSTRA_MIN_ESCALA = 20
"""Alturas de pessoa antes de opinar sobre a escala. Com menos, o p05 e o p95
de `perspective_ratio` são a mesma meia dúzia de caixas."""

AMOSTRA_MAX_ESCALA = 5000
"""Depois disto a estimativa não muda mais, e guardar alturas para sempre numa
câmera que roda por dias seria um vazamento."""

VERIFICA_ESCALA_A_CADA = 25


class _AvisoDeEscala:
    """Amostra alturas de pessoa e reavalia o aviso de perspectiva de tempos em tempos."""

    def __init__(self, ligado: bool) -> None:
        self.ligado = ligado
        self.alturas: list[float] = []
        self.avisos: list[str] = []

    def observa(self, tracked: list[TrackedDetection], sessao: LiveSession) -> None:
        if not self.ligado or len(self.alturas) >= AMOSTRA_MAX_ESCALA:
            return
        self.alturas.extend(d.bbox[3] - d.bbox[1] for d in tracked if d.cls == PERSON_CLASS)
        if len(self.alturas) >= AMOSTRA_MIN_ESCALA and sessao.frames % VERIFICA_ESCALA_A_CADA == 0:
            aviso = uniform_scale_warning(self.alturas)
            self.avisos = [aviso] if aviso else []


@dataclass
class _Laco:
    """O que `processa` faz com cada quadro, na mesma ordem para arquivo e câmera."""

    detecta: Detector
    sessao: LiveSession
    painel: Painel
    perfil: PerfilEstagios
    escala: _AvisoDeEscala
    source_health: SourceHealth | None
    capture_time: Callable[[float], float] | None
    scope: dict | None
    on_processed: Callable[[], None] | None

    def recebido(self, t: float) -> float | None:
        if self.source_health is None:
            return None
        if self.capture_time is not None:
            return self.capture_time(t)
        return self.source_health.received(t)

    def quadro(self, t: float, imagem: np.ndarray) -> None:
        received_at = self.recebido(t)
        with self.perfil.medir("detecta"):
            tracked = self.detecta(imagem)
        with self.perfil.medir("sessao"):
            self.sessao.feed(t, tracked)
        self.escala.observa(tracked, self.sessao)
        with self.perfil.medir("painel"):
            self.publica(imagem, tracked)
        self.perfil.fim_de_quadro()
        if self.source_health is not None:
            self.source_health.processed(t, received_at=received_at)
        if self.on_processed is not None:
            self.on_processed()

    def publica(self, imagem: np.ndarray, tracked: list[TrackedDetection]) -> None:
        atual = estado(self.sessao)
        atual["avisos"] = list(self.escala.avisos)
        if self.scope is not None:
            atual.update(self.scope)
        self.painel.atualiza(desenha(imagem, tracked, self.sessao), atual)


def _encerra_saude(source_health: SourceHealth | None, state: str, reason: str) -> None:
    if source_health is not None:
        source_health.finish(state, reason)


def _encerra_saude_ao_sair(
    source_health: SourceHealth | None, parar: threading.Event | None, completed: bool
) -> None:
    if source_health is None:
        return
    if parar is not None and parar.is_set():
        source_health.finish("stopped", "user_stop")
    elif completed and source_health.kind == "file":
        source_health.finish("completed", "end_of_file")


def processa(
    quadros: Quadros,
    detecta: Detector,
    sessao: LiveSession,
    painel: Painel,
    parar: threading.Event | None = None,
    escala_uniforme: bool = False,
    source_health: SourceHealth | None = None,
    capture_time: Callable[[float], float] | None = None,
    scope: dict | None = None,
    on_processed: Callable[[], None] | None = None,
    propagate_capture_gap: bool = False,
) -> None:
    """Detecta, alimenta a sessão e publica no painel, quadro a quadro.

    `escala_uniforme` liga o aviso de perspectiva. Na página de revisão ele
    sai no terminal depois do fim; ao vivo não há fim, então o aviso vai para
    a tela, onde está quem precisa lê-lo.
    """
    if source_health is not None and source_health.kind == "live" and capture_time is None:
        raise ValueError("fonte live exige capture_time do leitor de câmera")
    laco = _Laco(
        detecta=detecta,
        sessao=sessao,
        painel=painel,
        perfil=painel.perfil if painel.perfil is not None else PERFIL_NULO,
        escala=_AvisoDeEscala(escala_uniforme),
        source_health=source_health,
        capture_time=capture_time,
        scope=scope,
        on_processed=on_processed,
    )
    completed = False
    try:
        for t, imagem in quadros:
            if parar is not None and parar.is_set():
                return
            laco.quadro(t, imagem)
        completed = True
    except CaptureGap:
        _encerra_saude(source_health, "interrupted", "source_stale")
        if propagate_capture_gap:
            raise
    except KeyboardInterrupt:
        _encerra_saude(source_health, "stopped", "user_stop")
        raise
    except Exception:
        _encerra_saude(source_health, "interrupted", "processing_exception")
        raise
    finally:
        _encerra_saude_ao_sair(source_health, parar, completed)


def quadros_de_arquivo(caminho: Path | str, passo: int = 1) -> Iterator[tuple[float, np.ndarray]]:
    """Um quadro a cada `passo`, com o instante do vídeo e não o da leitura."""
    if passo < 1:
        raise ValueError(f"passo tem que ser ao menos 1, veio {passo}")
    for indice, (t, imagem) in enumerate(raw_frames(caminho)):
        if indice % passo == 0:
            yield t, imagem


class CameraAoVivo:
    """Quadros de uma câmera, sempre o mais novo.

    `captura` é qualquer coisa com `read()` e `release()` no formato do
    `cv2.VideoCapture` -- o que deixa testar a política de descarte sem
    câmera nenhuma.
    """

    ESPERA_S = 0.1
    """De quanto em quanto o consumidor confere se pediram para parar. Uma
    leitura de RTSP pode travar por segundos quando a rede cai, e o Ctrl+C não
    pode esperar por ela."""

    def __init__(
        self,
        captura: Any,
        relogio: Callable[[], float] = time.monotonic,
        parar: threading.Event | None = None,
        source_health: SourceHealth | None = None,
        *,
        capture_factory: Callable[[], Any] | None = None,
        perfil: PerfilEstagios | None = None,
    ) -> None:
        self._perfil = perfil
        self._captura = captura
        if (captura is None) == (capture_factory is None):
            raise ValueError("forneça captura ou capture_factory, exclusivamente")
        self._factory = capture_factory
        self._relogio = relogio
        self._parar = parar if parar is not None else threading.Event()
        self._source_health = source_health
        self._origin: float | None = None
        self._cond = threading.Condition()
        self._ultimo: tuple[int, float, np.ndarray] | None = None
        self._acabou = False
        self._read_ended = False
        self._local_stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._gap: CaptureGap | None = None
        self._last_received_at: float | None = None
        self._close_reason = "user_stop"
        self._release_ok = True
        self.permanent_error = False
        self.encerrada = threading.Event()
        self.perdidos = 0
        """Quadros lidos que ninguém processou. É o preço de não atrasar, e
        fica exposto porque um número alto diz que o detector não dá conta da
        câmera."""

    def _le(self) -> None:
        indice = 0
        reason = "read_failed"
        try:
            self._abre_captura()
            while not self._stopping():
                ok, imagem = self._captura.read()
                if not ok:
                    return
                agora = self._relogio()
                if self._registra_recepcao(agora):
                    reason = "source_stale"
                    return
                self._publica_quadro(indice, agora, imagem)
                indice += 1
        except PermanentSourceError:
            self.permanent_error = True
            reason = "capture_exception"
        except Exception:
            # Não publicar str(erro): backends podem incluir uma URL com senha.
            reason = "capture_exception"
        finally:
            self._encerra_saude_da_leitura(reason)
            with self._cond:
                self._read_ended = True
                self._cond.notify_all()
            self._libera_captura()

    def _abre_captura(self) -> None:
        if self._captura is None and not self._stopping():
            self._captura = self._factory()

    def _registra_recepcao(self, agora: float) -> bool:
        """Anota a recepção; verdadeiro quando o intervalo desde a anterior é uma lacuna."""
        with self._cond:
            previous = self._last_received_at
            self._last_received_at = agora
            if (
                self._source_health is not None
                and previous is not None
                and agora - previous > self._source_health.stale_after_s
            ):
                self._gap = CaptureGap(previous, agora)
                self._cond.notify_all()
                return True
        return False

    def _publica_quadro(self, indice: int, agora: float, imagem: np.ndarray) -> None:
        if self._origin is None:
            self._origin = agora
        t = agora - self._origin
        if self._source_health is not None:
            self._source_health.received(t, received_at=agora)
        with self._cond:
            self._ultimo = (indice, t, imagem)
            self._cond.notify_all()

    def _encerra_saude_da_leitura(self, reason: str) -> None:
        if self._source_health is not None:
            self._source_health.finish(
                "stopped" if self._parar.is_set() else "interrupted",
                "user_stop"
                if self._parar.is_set()
                else self._close_reason
                if self._local_stop.is_set()
                else reason,
            )

    def _libera_captura(self) -> None:
        try:
            if self._captura is not None:
                self._captura.release()
        except Exception:
            self._release_ok = False
            if self._source_health is not None and not self._parar.is_set():
                self._source_health.finish("interrupted", "capture_exception")
        finally:
            with self._cond:
                self._acabou = True
                self._cond.notify_all()
            self.encerrada.set()

    def _stopping(self) -> bool:
        return self._parar.is_set() or self._local_stop.is_set()

    def _start(self) -> None:
        with self._cond:
            if self._thread is None:
                self._thread = threading.Thread(target=self._le, daemon=True, name="camera")
                self._thread.start()

    def close(self, reason: str = "user_stop") -> None:
        self._close_reason = reason
        self._local_stop.set()
        with self._cond:
            self._cond.notify_all()
        self._start()

    def wait_closed(self, timeout: float) -> bool:
        """Confirma saída da thread E release sem erro; nunca libera durante read."""
        deadline = time.monotonic() + timeout
        if not self.encerrada.wait(timeout):
            return False
        if self._thread is not None:
            self._thread.join(max(0.0, deadline - time.monotonic()))
        return self._release_ok and (self._thread is None or not self._thread.is_alive())

    @property
    def last_received_at(self) -> float | None:
        with self._cond:
            return self._last_received_at

    def received_at(self, media_t: float) -> float:
        """O t da câmera é monotônico desde a primeira captura, sem mapa crescente."""
        with self._cond:
            if self._origin is None:
                raise ValueError("nenhum quadro capturado")
            return self._origin + media_t

    def _tem_novo(self, entregue: int) -> bool:
        return self._ultimo is not None and self._ultimo[0] > entregue

    def _pronto(self, entregue: int) -> bool:
        return (
            self._acabou
            or self._stopping()
            or self._tem_novo(entregue)
            or (self._source_health is not None and self._read_ended)
        )

    def _espera_pronto(self, entregue: int) -> None:
        """Chamado com `_cond` adquirido; sobe `CaptureGap` se a fonte envelhecer na espera."""
        while not self._pronto(entregue):
            self._cond.wait(self.ESPERA_S)
            if (
                self._source_health is not None
                and not self._stopping()
                and self._source_health.snapshot()["state"] == "stale"
            ):
                start = self._last_received_at
                if start is None:
                    start = self._relogio() - self._source_health.stale_after_s
                raise CaptureGap(start)

    def _proximo(self, entregue: int) -> tuple[int, float, np.ndarray] | None:
        """O quadro mais novo depois de `entregue`, ou None quando a iteração termina."""
        with self._cond:
            self._espera_pronto(entregue)
            if self._stopping():
                if self._source_health is not None:
                    self._source_health.finish("stopped", "user_stop")
                return None
            if self._gap is not None:
                raise self._gap
            if not self._tem_novo(entregue):
                return None
            return self._ultimo

    def __iter__(self) -> Iterator[tuple[float, np.ndarray]]:
        self._start()
        entregue = -1

        while True:
            proximo = self._proximo(entregue)
            if proximo is None:
                return
            indice, t, imagem = proximo

            perdidos = indice - entregue - 1
            self.perdidos += perdidos
            if self._perfil is not None and perdidos:
                self._perfil.descarta(perdidos)
            entregue = indice
            yield t, imagem


def fonte_de(texto: str) -> tuple[int | str, bool]:
    """O que o operador digitou, e se é ao vivo.

    Número é índice de câmera local; qualquer coisa com esquema (`rtsp://`,
    `http://`) é fluxo de rede; o resto é arquivo.
    """
    if texto.isdigit():
        return int(texto), True
    if "://" in texto:
        return texto, True
    return texto, False


def detector_yolo(
    weights: str = DEFAULT_WEIGHTS,
    tracker: str = DEFAULT_TRACKER,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    with_appearance: bool = True,
) -> Detector:
    """O mesmo detector e o mesmo tracker de `VideoSource`, um quadro por vez.

    `persist=True` é o que faz o tracker lembrar do quadro anterior entre uma
    chamada e outra; sem ele cada quadro nasceria com ids novos e nenhuma
    custódia sobreviveria a dois quadros.
    """
    from ultralytics import YOLO  # import tardio: pesado

    modelo = YOLO(weights)

    def detecta(imagem: np.ndarray) -> list[TrackedDetection]:
        resultado = modelo.track(imagem, tracker=tracker, persist=True, verbose=False)[0]
        return parse_result(resultado, min_confidence, with_appearance)

    return detecta


__all__ = [
    "CameraAoVivo",
    "Detector",
    "detector_yolo",
    "fonte_de",
    "processa",
    "quadros_de_arquivo",
]
