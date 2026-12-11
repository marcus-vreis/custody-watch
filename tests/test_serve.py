"""Montagem da fonte sem abrir câmera nem instanciar detector real."""

import argparse
import secrets
import sys
import threading
from types import SimpleNamespace

import pytest

from custody_watch.acesso import TOKEN_ENV
from custody_watch.comandos import serve as comandos_serve
from custody_watch.live_recovery import (
    DEFAULT_CAPTURE_TIMEOUT_S,
    DEFAULT_CLOSE_TIMEOUT_S,
    close_timeout_for,
)
from custody_watch.painel import Painel

serve = comandos_serve


def test_anuncio_mascara_credenciais_e_query_da_fonte(capsys):
    args = argparse.Namespace(
        fonte="rtsp://usuario:senha-teste@camera.local/video?token=privado",
        weights="local.pt",
        min_confidence=0.35,
        host="127.0.0.1",
    )

    serve._anuncia(args, SimpleNamespace(cifrado=False, porta=8765, exige_token=False), True)

    output = capsys.readouterr().out
    assert "senha-teste" not in output
    assert "usuario" not in output
    assert "privado" not in output
    assert "camera.local" in output


def test_captura_que_nao_abriu_e_liberada_e_erro_nao_vaza_url(monkeypatch):
    class FailedCapture:
        released = False

        def isOpened(self):
            return False

        def release(self):
            self.released = True

    capture = FailedCapture()
    monkeypatch.setattr(serve.cv2, "VideoCapture", lambda *_: capture)
    args = argparse.Namespace(fonte="rtsp://usuario:senha-teste@camera.local/video", passo=1)

    with pytest.raises(ValueError) as error:
        serve._fonte(args, threading.Event())

    assert capture.released
    assert "senha-teste" not in str(error.value)


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf"])
def test_timeout_invalido_e_recusado_antes_de_abrir_fonte(monkeypatch, value):
    monkeypatch.setattr(sys, "argv", ["serve.py", "0", "--source-timeout", value])

    with pytest.raises(SystemExit) as error:
        serve._argumentos()

    assert error.value.code == 2


def test_timeout_valido_e_configuravel(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["serve.py", "0", "--source-timeout", "2.5"])

    assert serve._argumentos().source_timeout == 2.5


@pytest.mark.parametrize(
    "extra",
    [
        ["0", "--reconnect-attempts", "-1", "--journal-dir", "journal"],
        ["0", "--reconnect-attempts", "2"],
        ["file.mp4", "--reconnect-attempts", "2", "--journal-dir", "journal"],
        ["0", "--reconnect-attempts", "2", "--journal-dir", "journal", "--passo", "2"],
        ["0", "--reconnect-backoff", "nan"],
        ["0", "--reconnect-close-timeout", "0"],
    ],
)
def test_reconnect_recusa_configuracao_invalida_antes_de_abrir_fonte(monkeypatch, extra):
    monkeypatch.setattr(sys, "argv", ["serve.py", *extra])
    with pytest.raises(SystemExit) as error:
        serve._argumentos()
    assert error.value.code == 2


def test_allowed_host_e_repetivel_e_vazio_por_padrao(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["serve.py", "0"])
    assert serve._argumentos().allowed_host == []

    monkeypatch.setattr(
        sys, "argv", ["serve.py", "0", "--allowed-host", "a.local", "--allowed-host", "B.local"]
    )
    assert serve._argumentos().allowed_host == ["a.local", "B.local"]


@pytest.mark.parametrize("nome", ["", "a b", "a/b", "u@a.local", "a.local:8765", "https://a.local"])
def test_allowed_host_recusa_nome_invalido(monkeypatch, nome):
    monkeypatch.setattr(sys, "argv", ["serve.py", "0", "--allowed-host", nome])
    with pytest.raises(SystemExit) as error:
        serve._argumentos()
    assert error.value.code == 2


def test_allowed_host_chega_ao_servidor():
    args = argparse.Namespace(
        cert=None, key=None, host="127.0.0.1", porta=0, allowed_host=["Tela.Local"]
    )
    servidor = serve._servidor(args, Painel(), None)
    try:
        assert servidor.aceita_host(f"tela.local:{servidor.porta}")
        assert not servidor.aceita_host(f"outra.local:{servidor.porta}")
    finally:
        servidor.server_close()


def _args_servidor(host="127.0.0.1"):
    return argparse.Namespace(cert=None, key=None, host=host, porta=0, allowed_host=[])


def test_sem_variavel_de_token_o_servidor_nao_exige(monkeypatch):
    monkeypatch.delenv(TOKEN_ENV, raising=False)
    servidor = serve._servidor(_args_servidor(), Painel(), None)
    try:
        assert not servidor.exige_token
    finally:
        servidor.server_close()


def test_token_vem_da_variavel_de_ambiente(monkeypatch):
    monkeypatch.setenv(TOKEN_ENV, secrets.token_urlsafe(32))
    servidor = serve._servidor(_args_servidor(), Painel(), None)
    try:
        assert servidor.exige_token
    finally:
        servidor.server_close()


@pytest.mark.parametrize("ruim", ["", "curto-demais", "z" * 64])
def test_token_fraco_na_variavel_recusa_a_subida_sem_ecoar(monkeypatch, ruim):
    monkeypatch.setenv(TOKEN_ENV, ruim)
    with pytest.raises(ValueError) as erro:
        serve._servidor(_args_servidor(), Painel(), None)
    assert TOKEN_ENV in str(erro.value)
    if ruim:
        assert ruim not in str(erro.value)


def test_token_nao_e_argumento_de_linha_de_comando(monkeypatch, capsys):
    """Argumento de CLI aparece na lista de processos e no histórico do shell."""
    monkeypatch.setattr(sys, "argv", ["serve.py", "0", "--token", "qualquer"])
    with pytest.raises(SystemExit) as erro:
        serve._argumentos()
    assert erro.value.code == 2
    capsys.readouterr()


def test_ajuda_explica_a_variavel_de_token(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["serve.py", "--help"])
    with pytest.raises(SystemExit):
        serve._argumentos()
    assert TOKEN_ENV in capsys.readouterr().out


def test_anuncio_com_token_diz_que_exige_e_nao_mostra_o_valor(monkeypatch, capsys):
    token = secrets.token_urlsafe(32)
    monkeypatch.setenv(TOKEN_ENV, token)
    args = argparse.Namespace(fonte="0", weights="local.pt", min_confidence=0.35, host="127.0.0.1")
    serve._anuncia(args, SimpleNamespace(cifrado=False, porta=8765, exige_token=True), True)
    saida = capsys.readouterr()
    assert TOKEN_ENV in saida.out
    assert token not in saida.out + saida.err


def test_reconnect_e_opt_in_e_exige_pesos_locais_a_cada_reset(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["serve.py", "0"])
    assert serve._argumentos().reconnect_attempts == 0
    args = argparse.Namespace(weights=str(tmp_path / "missing.pt"), min_confidence=0.35)
    with pytest.raises(ValueError, match="pesos locais"):
        serve._recovery_detector(args)()
    weights = tmp_path / "local.pt"
    weights.write_bytes(b"not-a-real-model")
    args.weights = str(weights)
    seen = []
    monkeypatch.setattr(serve, "detector_yolo", lambda path, **kw: seen.append(path) or object())
    factory = serve._recovery_detector(args)
    assert factory() is not factory()
    assert seen == [str(weights.resolve())] * 2
    weights.rename(tmp_path / "moved.pt")
    with pytest.raises(ValueError, match="pesos locais"):
        factory()


def test_montagem_do_serve_liga_assertivas_humanas_ao_journal(tmp_path):
    from custody_watch.config import Config
    from custody_watch.journal_reader import iter_journal
    from tests.test_occlusion import PLANO

    args = argparse.Namespace(
        journal_dir=tmp_path, journal_part_records=2, journal_fsync=False, event_tail=2
    )
    session, writer = serve._session(args, PLANO, Config())
    try:
        for x in (100.0, 500.0, 900.0):
            session.aponta_bagagem(x, 100.0)
        state = serve._journal_status(writer, session)
        assert state["retained_events"] == 2
        assert state["total_events"] == 3
        assert state["written_events"] == 3
    finally:
        writer.close()
    assert len([r for r in iter_journal(writer.directory) if r["kind"] == "event"]) == 3


def test_sem_journal_a_tela_declara_historico_apenas_em_ram():
    from custody_watch.config import Config
    from tests.test_occlusion import PLANO

    args = argparse.Namespace(
        journal_dir=None, journal_part_records=10, journal_fsync=False, event_tail=2
    )
    session, writer = serve._session(args, PLANO, Config())

    assert writer is None
    assert serve._journal_status(writer, session) == {
        "state": "disabled",
        "retained_events": 0,
        "total_events": 0,
    }


def test_main_fecha_segmento_de_arquivo_e_journal_sem_gpu(tmp_path, monkeypatch):
    import numpy as np

    from custody_watch.journal_reader import iter_journal

    args = argparse.Namespace(
        fonte="synthetic.mp4",
        source_timeout=5.0,
        config=None,
        calibration=None,
        metres_per_pixel=0.01,
        journal_dir=tmp_path,
        journal_part_records=10,
        journal_fsync=False,
        event_tail=10,
        cert=None,
        key=None,
        host="127.0.0.1",
        porta=0,
        weights="unused.pt",
        min_confidence=0.35,
    )
    monkeypatch.setattr(serve, "_argumentos", lambda: args)
    monkeypatch.setattr(
        serve,
        "_fonte",
        lambda *_args, **_kw: (
            [(0.0, np.zeros((24, 32, 3), np.uint8))],
            None,
        ),
    )
    monkeypatch.setattr(serve, "detector_yolo", lambda *_args, **_kw: lambda _image: [])

    def interrupt(_seconds):
        raise KeyboardInterrupt

    monkeypatch.setattr(serve.time, "sleep", interrupt)

    assert serve.main() == 0
    directory = next(tmp_path.iterdir())
    records = list(iter_journal(directory))
    assert [record["kind"] for record in records] == ["segment_start", "segment_end"]
    assert records[-1]["payload"]["reason"] == "end_of_file"


def test_log_json_e_opt_in_e_log_cada_valida(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["serve.py", "0"])
    padrao = serve._argumentos()
    assert padrao.log_json is False and padrao.log_cada == 30.0

    monkeypatch.setattr(sys, "argv", ["serve.py", "0", "--log-json", "--log-cada", "5"])
    ligado = serve._argumentos()
    assert ligado.log_json is True and ligado.log_cada == 5.0

    monkeypatch.setattr(sys, "argv", ["serve.py", "0", "--log-cada", "0"])
    with pytest.raises(SystemExit) as erro:
        serve._argumentos()
    assert erro.value.code == 2


def test_log_operacional_emite_inicio_latencia_e_so_numeros(monkeypatch):
    import io
    import json

    from custody_watch import log_estruturado
    from custody_watch.perfil import PerfilEstagios

    saida = io.StringIO()
    monkeypatch.setattr(serve, "liga", lambda: log_estruturado.liga(saida))
    fonte = "rtsp://usuario:senha@10.0.0.5/cam"
    monkeypatch.setattr(sys, "argv", ["serve.py", fonte, "--log-cada", "0.01"])
    args = serve._argumentos()
    perfil = PerfilEstagios()
    with perfil.medir("detecta"):
        pass
    perfil.fim_de_quadro()
    parar = threading.Event()

    handler = serve._log_operacional(args, perfil, parar, ao_vivo=True)
    for _ in range(200):
        if "latencia" in saida.getvalue():
            break
        parar.wait(0.01)
    parar.set()
    log_estruturado.desliga(handler)

    linhas = [json.loads(x) for x in saida.getvalue().splitlines()]
    assert linhas[0]["evento"] == "inicio" and linhas[0]["ao_vivo"] is True
    assert any(x["evento"] == "latencia" and x["janela_quadros"] == 1 for x in linhas)
    assert "rtsp" not in saida.getvalue() and "senha" not in saida.getvalue()


def test_reconnect_close_timeout_default_e_o_da_politica_e_flag_explicita_vence(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["serve.py", "0"])
    assert serve._argumentos().reconnect_close_timeout == DEFAULT_CLOSE_TIMEOUT_S
    monkeypatch.setattr(sys, "argv", ["serve.py", "0", "--reconnect-close-timeout", "2.5"])
    assert serve._argumentos().reconnect_close_timeout == 2.5


def test_capture_timeout_default_e_close_timeout_derivado(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["serve.py", "0"])
    args = serve._argumentos()
    assert args.capture_timeout == DEFAULT_CAPTURE_TIMEOUT_S
    assert args.reconnect_close_timeout == DEFAULT_CLOSE_TIMEOUT_S
    monkeypatch.setattr(sys, "argv", ["serve.py", "0", "--capture-timeout", "4"])
    args = serve._argumentos()
    assert args.capture_timeout == 4.0
    assert args.reconnect_close_timeout == close_timeout_for(4.0)
    monkeypatch.setattr(
        sys, "argv", ["serve.py", "0", "--capture-timeout", "4", "--reconnect-close-timeout", "7"]
    )
    assert serve._argumentos().reconnect_close_timeout == 7.0


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf", "x"])
def test_capture_timeout_invalido_e_recusado(monkeypatch, value):
    monkeypatch.setattr(sys, "argv", ["serve.py", "0", "--capture-timeout", value])
    with pytest.raises(SystemExit) as error:
        serve._argumentos()
    assert error.value.code == 2


def test_fabrica_de_rede_passa_os_timeouts_ao_opencv(monkeypatch):
    calls = []
    monkeypatch.setattr(serve.cv2, "VideoCapture", lambda *a: calls.append(a) or object())
    args = argparse.Namespace(fonte="rtsp://camera.local/video", capture_timeout=2.5)

    serve._capture_factory(args)()

    assert calls == [
        (
            "rtsp://camera.local/video",
            serve.cv2.CAP_FFMPEG,
            [
                serve.cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
                2500,
                serve.cv2.CAP_PROP_READ_TIMEOUT_MSEC,
                2500,
            ],
        )
    ]


def test_fabrica_de_camera_local_nao_recebe_timeout(monkeypatch):
    calls = []
    monkeypatch.setattr(serve.cv2, "VideoCapture", lambda *a: calls.append(a) or object())

    serve._capture_factory(argparse.Namespace(fonte="0", capture_timeout=2.5))()

    assert calls == [(0,)]


def test_fabrica_de_rede_usa_o_default_sem_capture_timeout_no_namespace(monkeypatch):
    calls = []
    monkeypatch.setattr(serve.cv2, "VideoCapture", lambda *a: calls.append(a) or object())

    serve._capture_factory(argparse.Namespace(fonte="http://camera.local/x"))()

    ms = round(DEFAULT_CAPTURE_TIMEOUT_S * 1000)
    assert calls[0][2] == [
        serve.cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
        ms,
        serve.cv2.CAP_PROP_READ_TIMEOUT_MSEC,
        ms,
    ]


def test_params_de_timeout_nao_atrapalham_arquivo_de_video_real(tmp_path):
    # OpenCV real, arquivo local: os mesmos parâmetros abrem e leem todos os quadros.
    import cv2
    import numpy as np

    path = tmp_path / "t.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    for i in range(5):
        writer.write(np.full((48, 64, 3), i * 20, np.uint8))
    writer.release()

    params = [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 3000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 3000]
    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, params)
    frames = 0
    while capture.read()[0]:
        frames += 1
    capture.release()
    assert frames == 5


class _CapturaFalsa:
    def isOpened(self):
        return True

    def read(self):
        return False, None

    def release(self):
        pass


def test_open_inicial_de_rede_recebe_os_mesmos_timeouts_da_reconexao(monkeypatch):
    calls = []
    monkeypatch.setattr(serve.cv2, "VideoCapture", lambda *a: calls.append(a) or _CapturaFalsa())
    args = argparse.Namespace(fonte="rtsp://camera.local/video", passo=1, capture_timeout=2.5)

    serve._fonte(args, threading.Event())[1].close()
    serve._capture_factory(args)()

    assert len(calls) == 2
    assert calls[0] == calls[1]
    assert calls[0][1] == serve.cv2.CAP_FFMPEG
    assert calls[0][2] == [
        serve.cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
        2500,
        serve.cv2.CAP_PROP_READ_TIMEOUT_MSEC,
        2500,
    ]


def test_open_inicial_de_camera_local_nao_recebe_timeout(monkeypatch):
    calls = []
    monkeypatch.setattr(serve.cv2, "VideoCapture", lambda *a: calls.append(a) or _CapturaFalsa())
    args = argparse.Namespace(fonte="0", passo=1, capture_timeout=2.5)

    serve._fonte(args, threading.Event())[1].close()

    assert calls == [(0,)]


def test_open_inicial_de_arquivo_nao_abre_captura_de_rede(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(serve.cv2, "VideoCapture", lambda *a: calls.append(a) or _CapturaFalsa())
    video = tmp_path / "v.mp4"
    video.write_bytes(b"")
    args = argparse.Namespace(fonte=str(video), passo=1, capture_timeout=2.5)

    quadros, camera = serve._fonte(args, threading.Event())

    assert camera is None
    assert calls == []
    assert hasattr(quadros, "__next__")
