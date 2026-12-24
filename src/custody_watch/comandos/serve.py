#!/usr/bin/env python3
"""Roda o sistema ao vivo e serve a tela do operador no navegador.

`watch_video.py` só mostra alguma coisa depois que o vídeo acaba. Numa câmera
não existe fim: esta é a primeira vez que a fila aparece enquanto a cena
acontece.

    uv run python scripts/serve.py gravacao.mp4 --metres-per-pixel 0.006
    uv run python scripts/serve.py 0 --calibration chao.json
    uv run python scripts/serve.py rtsp://camera/stream --calibration chao.json

e abra http://localhost:8765. Arquivo é processado quadro a quadro, sem
perda, com o tempo do próprio vídeo; câmera (índice ou URL) entrega sempre o
quadro mais novo, com o tempo do relógio. A escala é obrigatória pelo mesmo
motivo de `watch_video.py`: todo limiar é em metros.

Fora desta máquina (`--host 0.0.0.0`) só com TLS, `--cert` e `--key`: na
rede, HTTP em claro é a câmera aberta para quem estiver no mesmo segmento.

Token de acesso: defina a variável de ambiente CUSTODY_WATCH_TOKEN (32 a 256
caracteres ASCII visíveis, sem espaço), nunca um argumento. Com ela, toda rota
menos /healthz exige `Authorization: Bearer <token>`; o navegador pede o token
uma vez e recebe um cookie de sessão. Fora desta máquina o token é obrigatório.
Sem a variável, em loopback, nada muda. Um token novo:

    python -c "import secrets; print(secrets.token_urlsafe(32))"
"""

from __future__ import annotations

import argparse
import math
import os
import sqlite3
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

import cv2

from custody_watch.acesso import TOKEN_ENV, token_do_ambiente
from custody_watch.alerts import DEFAULT_QUEUE_MAX_AGE_S, QUEUE_MAX_AGE_TAUS
from custody_watch.aovivo import (
    CameraAoVivo,
    detector_yolo,
    fonte_de,
    processa,
    quadros_de_arquivo,
)
from custody_watch.bag_registry import DEFAULT_ALIAS_IDLE_S
from custody_watch.calibration import plane_from
from custody_watch.config import Config, load_config
from custody_watch.event_journal import JournalWriter
from custody_watch.events import EventLog
from custody_watch.live_recovery import (
    DEFAULT_CAPTURE_TIMEOUT_S,
    LiveRecovery,
    RecoveryPolicy,
    close_timeout_for,
)
from custody_watch.log_estruturado import desliga, emite, liga
from custody_watch.orchestrator import LiveSession, checked_queue_max_age_s
from custody_watch.painel import Painel
from custody_watch.perfil import PerfilEstagios
from custody_watch.servidor import (
    HOST_PADRAO,
    PORTA_PADRAO,
    Servidor,
    contexto_tls,
    nome_permitido,
    so_nesta_maquina,
)
from custody_watch.source_health import SourceHealth
from custody_watch.terminal_bag_archive import TerminalArchiveUnavailable, TerminalBagArchive
from custody_watch.video import DEFAULT_MIN_CONFIDENCE, DEFAULT_WEIGHTS


def _positive_timeout(value: str) -> float:
    try:
        timeout = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("timeout precisa ser número finito positivo") from error
    if not math.isfinite(timeout) or timeout <= 0:
        raise argparse.ArgumentTypeError("timeout precisa ser número finito positivo")
    return timeout


def _positive_seconds(value: str) -> float:
    try:
        seconds = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("esperado número finito positivo de segundos") from error
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("esperado número finito positivo de segundos")
    return seconds


def _positive_int(value: str) -> int:
    try:
        result = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("esperado inteiro positivo") from error
    if result <= 0:
        raise argparse.ArgumentTypeError("esperado inteiro positivo")
    return result


def _nonnegative_int(value: str) -> int:
    try:
        result = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("esperado inteiro não negativo") from error
    if result < 0:
        raise argparse.ArgumentTypeError("esperado inteiro não negativo")
    return result


def _source_label(value: str) -> str:
    if "://" not in value:
        return value
    try:
        parts = urlsplit(value)
        authority = parts.netloc.rsplit("@", 1)[-1]
        return f"{parts.scheme}://{authority}/…"
    except ValueError:
        return "fonte de rede"


def _argumentos() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("fonte", help="arquivo de vídeo, índice de câmera (0) ou URL rtsp://")
    parser.add_argument("--calibration", type=Path, help="calibração medida do chão")
    parser.add_argument(
        "--metres-per-pixel",
        type=float,
        help="escala uniforme; 1.70 dividido pela altura de uma pessoa em pixels",
    )
    parser.add_argument("--config", type=Path, help="config JSON; sem ela usa os defaults")
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS, help="pesos do detector")
    parser.add_argument(
        "--min-confidence", type=float, default=DEFAULT_MIN_CONFIDENCE, help="corte do detector"
    )
    parser.add_argument(
        "--passo",
        type=int,
        default=1,
        help="só para arquivo: processa um quadro a cada N, sem encolher o tempo",
    )
    parser.add_argument(
        "--host",
        default=HOST_PADRAO,
        help=(
            "onde escutar. O padrão é só esta máquina; fora dela exige --cert, --key "
            f"e a variável de ambiente {TOKEN_ENV}"
        ),
    )
    parser.add_argument(
        "--allowed-host",
        action="append",
        default=[],
        type=nome_permitido,
        metavar="NOME",
        help="nome de rede extra aceito no cabeçalho Host (repetível); só nome, sem porta. "
        "Com --host 0.0.0.0, só IP literal passa sem isto",
    )
    parser.add_argument("--porta", type=int, default=PORTA_PADRAO)
    parser.add_argument("--cert", type=Path, help="certificado TLS (PEM)")
    parser.add_argument("--key", type=Path, help="chave do certificado TLS (PEM)")
    parser.add_argument(
        "--source-timeout",
        type=_positive_timeout,
        default=5.0,
        help="segundos sem nova captura local para marcar a fonte como desatualizada",
    )
    parser.add_argument("--journal-dir", type=Path, help="diretório para sessões novas do journal")
    parser.add_argument(
        "--archive-terminal-bags",
        action="store_true",
        help="arquiva bagagens terminais por segmento; exige --journal-dir",
    )
    parser.add_argument(
        "--alias-idle-s",
        type=_positive_seconds,
        help=(
            "segundos sem uso até um alias de track, ou um grupo sem bagagem aberta, sair "
            f"da RAM para o arquivo terminal (default {DEFAULT_ALIAS_IDLE_S:g}); "
            "exige --archive-terminal-bags"
        ),
    )
    parser.add_argument(
        "--queue-max-age-s",
        type=_positive_seconds,
        help=(
            "segundos desde a última flag até uma pessoa fora de quadro sair da fila "
            f"(default {QUEUE_MAX_AGE_TAUS} x flags.tau_s da config, {DEFAULT_QUEUE_MAX_AGE_S:g} "
            "com o tau padrão); exige --archive-terminal-bags, "
            "sem ele a fila guarda a sessão inteira"
        ),
    )
    parser.add_argument(
        "--journal-part-records",
        type=_positive_int,
        default=10000,
        help="máximo de registros por parte; não limita retenção total em disco",
    )
    parser.add_argument(
        "--journal-fsync",
        action="store_true",
        help="solicita sincronização de cada registro; exige --journal-dir",
    )
    parser.add_argument(
        "--event-tail",
        type=_positive_int,
        default=1000,
        help="máximo de eventos recentes em RAM; não apaga o journal",
    )
    parser.add_argument(
        "--log-json",
        action="store_true",
        help="log operacional em JSON por linha no stderr (início, latência, fim); "
        "só números, sem imagem nem identificador",
    )
    parser.add_argument(
        "--log-cada",
        type=_positive_timeout,
        default=30.0,
        help="segundos entre linhas de latência do --log-json",
    )
    parser.add_argument(
        "--reconnect-attempts",
        type=_nonnegative_int,
        default=0,
        help="retries por interrupção; 0 desativa. Exige fonte live e journal",
    )
    parser.add_argument(
        "--reconnect-backoff",
        type=_positive_timeout,
        default=1.0,
        help="espera inicial entre tentativas em segundos",
    )
    parser.add_argument(
        "--reconnect-max-backoff",
        type=_positive_timeout,
        default=30.0,
        help="teto da espera exponencial em segundos",
    )
    parser.add_argument(
        "--capture-timeout",
        type=_positive_timeout,
        default=DEFAULT_CAPTURE_TIMEOUT_S,
        help="segundos máximos para abrir e para ler cada quadro de uma fonte de rede "
        "no open inicial e na reconexão (OpenCV/FFmpeg); sem isso uma fonte "
        "inalcançável prende o open por ~90 s. Não vale para arquivo nem câmera local (índice)",
    )
    parser.add_argument(
        "--reconnect-close-timeout",
        type=_positive_timeout,
        default=None,
        help="prazo em segundos para confirmar o release da captura anterior; sem "
        "confirmação não reconecta. Default: 2 x --capture-timeout + 10 s (30 s com o "
        "default); com a captura presa, Ctrl+C espera até este prazo",
    )
    args = parser.parse_args()
    if args.reconnect_close_timeout is None:
        args.reconnect_close_timeout = close_timeout_for(args.capture_timeout)
    if args.journal_fsync and args.journal_dir is None:
        parser.error("--journal-fsync exige --journal-dir")
    if args.archive_terminal_bags and args.journal_dir is None:
        parser.error("--archive-terminal-bags exige --journal-dir")
    if args.alias_idle_s is not None and not args.archive_terminal_bags:
        parser.error("--alias-idle-s exige --archive-terminal-bags")
    if args.queue_max_age_s is not None and not args.archive_terminal_bags:
        parser.error("--queue-max-age-s exige --archive-terminal-bags")
    if args.reconnect_attempts:
        if args.journal_dir is None:
            parser.error("--reconnect-attempts exige --journal-dir")
        if not fonte_de(args.fonte)[1] or args.passo != 1:
            parser.error("reconexão exige fonte live e --passo 1; arquivo nunca reconecta")
    return args


def _live_session(args, plane, config, log: EventLog, journal: JournalWriter | None) -> LiveSession:
    archive = None
    if getattr(args, "archive_terminal_bags", False):
        segment = None if journal is None else journal.segment_id
        if segment is None:
            raise ValueError("arquivo terminal exige journal com segmento ativo")
        try:
            archive = TerminalBagArchive(journal.directory / f"terminal-{segment}.sqlite")
            return LiveSession(
                plane,
                config,
                events=log,
                terminal_archive=archive,
                alias_idle_s=getattr(args, "alias_idle_s", None),
                queue_max_age_s=getattr(args, "queue_max_age_s", None),
            )
        except (OSError, ValueError, sqlite3.Error) as error:
            raise TerminalArchiveUnavailable(
                "não foi possível iniciar o arquivo terminal"
            ) from error
    return LiveSession(plane, config, events=log)


def _session(args, plane, config) -> tuple[LiveSession, JournalWriter | None]:
    if getattr(args, "archive_terminal_bags", False):
        # É erro de config: dentro de `_live_session` sairia como falha do
        # arquivo terminal e, com reconexão, só depois de abrir a câmera.
        checked_queue_max_age_s(config, getattr(args, "queue_max_age_s", None))
    journal = (
        JournalWriter(
            args.journal_dir,
            max_records_per_file=args.journal_part_records,
            fsync=args.journal_fsync,
        )
        if args.journal_dir is not None
        else None
    )
    try:
        log = EventLog(
            max_events=args.event_tail, sink=journal.emit if journal is not None else None
        )
        if getattr(args, "reconnect_attempts", 0):
            return LiveSession(plane, config, events=log), journal
        return _live_session(args, plane, config, log, journal), journal
    except Exception:
        if journal is not None:
            journal.close(reason="initialization_failed")
        raise


def _journal_status(journal: JournalWriter | None, session: LiveSession) -> dict:
    status = journal.snapshot() if journal is not None else {"state": "disabled"}
    status = status | {
        "retained_events": len(session.events),
        "total_events": session.events.total_events,
    }
    retention = session.retention_status()
    if retention["enabled"]:
        status["bag_retention"] = retention
    return status


def _recovery_detector(args):
    # Não entregar um Model ao YOLO: ele compartilha __dict__. Uma string
    # absoluta existente cria predictor novo e evita download implícito.
    weights = Path(args.weights).resolve()

    def create():
        if not weights.is_file():
            raise ValueError("reconexão exige pesos locais existentes em --weights")
        return detector_yolo(str(weights), min_confidence=args.min_confidence)

    return create


def _capture_params(target: int | str, timeout_s: float) -> list[int]:
    """Pares (propriedade, valor) de open/read para uma fonte de rede; vazio
    para índice de câmera local, que não tem handshake de rede."""
    if not isinstance(target, str):
        return []
    ms = max(1, round(timeout_s * 1000))
    return [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, ms, cv2.CAP_PROP_READ_TIMEOUT_MSEC, ms]


def _abre_captura(args, target: int | str):
    """Único ponto que abre a captura ao vivo (open inicial e reconexão), para os
    dois caminhos aplicarem o mesmo limite de rede. A CameraAoVivo é dona do
    release, inclusive de uma abertura malsucedida."""
    params = _capture_params(target, getattr(args, "capture_timeout", DEFAULT_CAPTURE_TIMEOUT_S))
    if not params:
        return cv2.VideoCapture(target)
    return cv2.VideoCapture(target, cv2.CAP_FFMPEG, params)


def _capture_factory(args):
    target, _ = fonte_de(args.fonte)
    return lambda: _abre_captura(args, target)


def _servidor(args: argparse.Namespace, painel: Painel, sessao: LiveSession) -> Servidor:
    """Validado antes de abrir câmera ou carregar modelo: uma recusa por falta
    de TLS não pode custar trinta segundos de carga para aparecer."""
    if (args.cert is None) != (args.key is None):
        raise ValueError("--cert e --key vão juntos")
    for arquivo in (args.cert, args.key):
        if arquivo is not None and not arquivo.is_file():
            raise ValueError(f"{arquivo}: arquivo TLS não encontrado")
    tls = contexto_tls(args.cert, args.key) if args.cert is not None else None
    return Servidor(
        painel,
        args.host,
        args.porta,
        tls=tls,
        sessao=sessao,
        nomes_permitidos=getattr(args, "allowed_host", ()),
        token=token_do_ambiente(os.environ),
    )


def _fonte(args: argparse.Namespace, parar: threading.Event, source_health=None, perfil=None):
    """Os quadros, e a câmera quando é ao vivo -- para contar o que se perdeu."""
    alvo, ao_vivo = fonte_de(args.fonte)
    if not ao_vivo:
        if not Path(alvo).exists():
            raise ValueError(f"vídeo não encontrado: {alvo}")
        return quadros_de_arquivo(alvo, passo=args.passo), None

    if args.passo != 1:
        raise ValueError("--passo só vale para arquivo: câmera já descarta o que não dá tempo")
    captura = _abre_captura(args, alvo)
    if not captura.isOpened():
        captura.release()
        raise ValueError(f"não foi possível abrir a câmera {_source_label(str(alvo))}")
    camera = CameraAoVivo(captura, parar=parar, source_health=source_health, perfil=perfil)
    return iter(camera), camera


def _anuncia(args: argparse.Namespace, servidor: Servidor, ao_vivo: bool) -> None:
    esquema = "https" if servidor.cifrado else "http"
    endereco = "localhost" if so_nesta_maquina(args.host) else args.host
    print(f"fonte   : {_source_label(args.fonte)} ({'ao vivo' if ao_vivo else 'arquivo'})")
    print(f"detector: {args.weights}, confiança mínima {args.min_confidence}")
    if not so_nesta_maquina(args.host):
        print(f"AVISO: escutando em {args.host} -- a tela fica acessível pela rede, cifrada")
    if servidor.exige_token:
        print(f"acesso  : exige o token de {TOKEN_ENV}; /healthz fica livre")
    print(f"\nabra {esquema}://{endereco}:{servidor.porta}   (Ctrl+C encerra)")
    sys.stdout.flush()


def _relata_fim(sessao: LiveSession, camera: CameraAoVivo | None) -> None:
    fila = sessao.queue()
    print(f"\nfonte acabou: {sessao.frames} quadros, {sessao.t:.1f}s, {len(fila)} na fila")
    if camera is not None and camera.perdidos:
        print(f"quadros descartados para não atrasar: {camera.perdidos}")
    print("a tela continua no ar com o estado final. Ctrl+C encerra.")
    sys.stdout.flush()


def _log_operacional(
    args: argparse.Namespace, perfil: PerfilEstagios, parar: threading.Event, ao_vivo: bool
):
    """Liga o log JSON e a linha periódica de latência. Só números: a fonte,
    os quadros e as pessoas não passam por aqui."""
    handler = liga()
    emite("inicio", ao_vivo=ao_vivo, reconexao=getattr(args, "reconnect_attempts", 0) > 0)

    def periodico() -> None:
        while not parar.wait(args.log_cada):
            emite("latencia", **perfil.snapshot())

    threading.Thread(target=periodico, daemon=True, name="log-latencia").start()
    return handler


class _Execucao:
    """O que `main` monta em etapas, para que cada falha libere só o que já abriu."""

    def __init__(self, args: argparse.Namespace, parar: threading.Event, health: SourceHealth):
        self.args, self.parar, self.health = args, parar, health
        self.reconnect = getattr(args, "reconnect_attempts", 0) > 0
        self.journal: JournalWriter | None = None
        self.servidor: Servidor | None = None
        self.recovery: LiveRecovery | None = None
        self.sessao: LiveSession | None = None
        self.perfil: PerfilEstagios | None = None
        self.painel: Painel | None = None
        self.quadros = None
        self.camera: CameraAoVivo | None = None

    def monta(self) -> bool:
        """Sessão, journal, painel, servidor e reconexão; False já liberou e avisou."""
        args = self.args
        try:
            config = load_config(args.config) if args.config else Config()
            plane = plane_from(args.calibration, args.metres_per_pixel)
            self.sessao, self.journal = _session(args, plane, config)
            self.perfil = PerfilEstagios()
            self.painel = Painel(
                perfil=self.perfil,
                source_health=self.health,
                journal_status=lambda: _journal_status(
                    self.journal,
                    self.recovery.session
                    if self.recovery and self.recovery.session
                    else self.sessao,
                ),
                recovery_status=lambda: self.recovery.snapshot() if self.recovery else None,
            )
            self.servidor = _servidor(args, self.painel, self.sessao)
            if self.reconnect:
                self.recovery = self._recovery(plane, config)
                self.servidor.set_session(None)
        except (ValueError, OSError) as erro:  # ssl.SSLError é OSError
            if self.servidor is not None:
                self.servidor.server_close()
            if self.journal is not None:
                self.journal.close(reason="initialization_failed")
            print(erro, file=sys.stderr)
            return False
        return True

    def _recovery(self, plane, config) -> LiveRecovery:
        args = self.args
        if not Path(args.weights).resolve().is_file():
            raise ValueError("reconexão exige pesos locais existentes em --weights")
        return LiveRecovery(
            capture_factory=_capture_factory(args),
            detector_factory=_recovery_detector(args),
            session_factory=lambda log: _live_session(args, plane, config, log, self.journal),
            journal=self.journal,
            painel=self.painel,
            health=self.health,
            stop=self.parar,
            policy=RecoveryPolicy(
                args.reconnect_attempts,
                args.reconnect_backoff,
                args.reconnect_max_backoff,
                args.reconnect_close_timeout,
            ),
            event_tail=args.event_tail,
            on_session=self.servidor.set_session,
            escala_uniforme=args.metres_per_pixel is not None,
        )

    def abre_fonte(self) -> bool:
        """Arquivo ou câmera (sem reconexão); False já liberou e avisou."""
        try:
            self.quadros, self.camera = (
                (None, None)
                if self.reconnect
                else _fonte(self.args, self.parar, source_health=self.health, perfil=self.perfil)
            )
        except ValueError as erro:
            if self.journal is not None:
                self.journal.close(reason="initialization_failed")
            print(erro, file=sys.stderr)
            self.servidor.server_close()
            return False
        return True

    def executa(self) -> None:
        """Processa até a fonte acabar e mantém a tela no ar até o Ctrl+C."""
        args, health = self.args, self.health
        if self.recovery is not None:
            self.recovery.run()
            print("fonte encerrada; estado de reconexão disponível na tela. Ctrl+C encerra.")
        else:
            processa(
                self.quadros,
                detector_yolo(args.weights, min_confidence=args.min_confidence),
                self.sessao,
                self.painel,
                parar=self.parar,
                escala_uniforme=args.metres_per_pixel is not None,
                source_health=health,
                capture_time=self.camera.received_at if self.camera is not None else None,
            )
        if self.journal is not None and self.recovery is None:
            source = health.snapshot()
            interrupted = source["state"] == "interrupted"
            self.journal.finish_segment(
                interrupted=interrupted, reason=source["reason"] if interrupted else "end_of_file"
            )
        if self.recovery is None:
            self._fecha_camera_e_relata()
        while True:
            time.sleep(1.0)  # Event.wait sem prazo não acorda com Ctrl+C no Windows

    def _fecha_camera_e_relata(self) -> None:
        camera = self.camera
        if camera is not None:
            camera.close(reason=self.health.snapshot()["reason"] or "read_failed")
            if not camera.wait_closed(1.0):
                print("liberação da captura não confirmada", file=sys.stderr)
        _relata_fim(self.sessao, camera)

    def encerra(self, log) -> None:
        self.parar.set()
        camera = self.camera
        if camera is not None:
            camera.close()
            if not camera.wait_closed(1.0):
                print("liberação da captura não confirmada", file=sys.stderr)
        self.health.finish("stopped", "user_stop")
        if log is not None:
            emite("fim", **self.perfil.snapshot())
            desliga(log)
        try:
            self.servidor.encerra()
        finally:
            if self.journal is not None:
                self.journal.close()


def main() -> int:
    args = _argumentos()
    parar = threading.Event()
    _, ao_vivo = fonte_de(args.fonte)
    health = SourceHealth("live" if ao_vivo else "file", stale_after_s=args.source_timeout)
    execucao = _Execucao(args, parar, health)
    if not execucao.monta() or not execucao.abre_fonte():
        return 1
    servidor = execucao.servidor
    threading.Thread(target=servidor.serve_forever, daemon=True, name="servidor").start()
    _anuncia(args, servidor, ao_vivo=ao_vivo)
    log = (
        _log_operacional(args, execucao.perfil, parar, ao_vivo)
        if getattr(args, "log_json", False)
        else None
    )

    try:
        execucao.executa()
    except KeyboardInterrupt:
        print("\nencerrando...")
    except Exception:
        if execucao.journal is not None:
            execucao.journal.finish_segment(interrupted=True, reason="processing_exception")
        if execucao.sessao.retention_status()["state"] == "failed":
            print("falha no arquivo terminal; processamento encerrado", file=sys.stderr)
            return 1
        raise
    finally:
        execucao.encerra(log)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
