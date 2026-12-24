"""Caracterização de `comandos.serve.main`: cada saída e cada limpeza observáveis.

Sem câmera, GPU nem pesos: `_argumentos`, `_fonte` e `detector_yolo` são
substituídos por fontes e detectores sintéticos; servidor, journal, painel e
sessão são os reais (porta 0, `tmp_path`). O laço final dorme em `time.sleep`;
o teste o interrompe com Ctrl+C, que é como o operador encerra.
"""

import argparse
import json

import numpy as np
import pytest

from custody_watch.config import load_config
from custody_watch.journal_reader import iter_journal
from tests.test_live_recovery import Capture
from tests.test_occlusion import PLANO
from tests.test_serve import serve

FRAME = np.zeros((24, 32, 3), np.uint8)
KIND = "kind"
START = "segment_start"
END = "segment_end"
INTERRUPTED = "segment_interrupted"
INIT_FAILED = "initialization_failed"
USER_STOP = "user_stop"
NOT_CONFIRMED = "liberação da captura não confirmada"


def make_args(tmp_path, **overrides):
    values = {
        "fonte": "synthetic.mp4",
        "source_timeout": 5.0,
        "config": None,
        "calibration": None,
        "metres_per_pixel": 0.01,
        "journal_dir": tmp_path,
        "journal_part_records": 10,
        "journal_fsync": False,
        "event_tail": 10,
        "archive_terminal_bags": False,
        "cert": None,
        "key": None,
        "host": "127.0.0.1",
        "porta": 0,
        "allowed_host": [],
        "weights": "unused.pt",
        "min_confidence": 0.35,
        "passo": 1,
        "log_json": False,
        "log_cada": 30.0,
        "reconnect_attempts": 0,
        "reconnect_backoff": 0.001,
        "reconnect_max_backoff": 0.01,
        "reconnect_close_timeout": 1.0,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


@pytest.fixture
def ctrl_c(monkeypatch):
    def interrupt(_seconds):
        raise KeyboardInterrupt

    monkeypatch.setattr(serve.time, "sleep", interrupt)


def tau_enorme(tmp_path):
    justificativa = "ensaio de bancada com decaimento extremo"
    caminho = tmp_path / "tau.json"
    caminho.write_text(
        json.dumps({"flags": {"tau_s": {"value": 1e308, "unsafe_override": justificativa}}}),
        encoding="utf-8",
    )
    return caminho


def patch_main(monkeypatch, args, source=None, camera=None):
    monkeypatch.setattr(serve, "_argumentos", lambda: args)
    frames = source if source is not None else [(0.0, FRAME)]
    monkeypatch.setattr(serve, "_fonte", lambda *_a, **_k: (frames, camera))
    monkeypatch.setattr(serve, "detector_yolo", lambda *_a, **_k: lambda _image: [])


def journal_rows(tmp_path):
    (folder,) = tmp_path.iterdir()
    return [(r[KIND], r["payload"]["reason"]) for r in iter_journal(folder) if r[KIND] != "event"]


class FakeCamera:
    """Dublê da câmera: registra o fechamento e controla a confirmação de release."""

    def __init__(self, confirmed=True, lost=0):
        self.confirmed, self.perdidos, self.closed = confirmed, lost, []

    def close(self, reason=USER_STOP):
        self.closed.append(reason)

    def wait_closed(self, _timeout):
        return self.confirmed

    @staticmethod
    def received_at(media_t):
        return media_t


# --------------------------------------------------------- falhas de montagem


def test_config_inexistente_retorna_1_antes_de_criar_journal(tmp_path, monkeypatch, capsys):
    args = make_args(tmp_path / "journal", config=tmp_path / "ausente.json")
    monkeypatch.setattr(serve, "_argumentos", lambda: args)

    assert serve.main() == 1

    assert "ausente.json" in capsys.readouterr().err
    assert not (tmp_path / "journal").exists()


def test_tls_incompleto_retorna_1_e_fecha_o_journal_como_initialization_failed(
    tmp_path, monkeypatch, capsys
):
    args = make_args(tmp_path, cert=tmp_path / "cert.pem")
    monkeypatch.setattr(serve, "_argumentos", lambda: args)

    assert serve.main() == 1

    assert "--cert e --key" in capsys.readouterr().err
    assert journal_rows(tmp_path) == [(START, "start"), (END, INIT_FAILED)]


def test_reconexao_sem_pesos_locais_fecha_servidor_e_journal(tmp_path, monkeypatch, capsys):
    args = make_args(tmp_path, fonte="0", reconnect_attempts=2, weights=str(tmp_path / "x.pt"))
    monkeypatch.setattr(serve, "_argumentos", lambda: args)

    assert serve.main() == 1

    assert "pesos locais" in capsys.readouterr().err
    assert journal_rows(tmp_path) == [(START, "start"), (END, INIT_FAILED)]


def test_video_inexistente_retorna_1_com_a_mensagem_e_fecha_o_journal(
    tmp_path, monkeypatch, capsys
):
    args = make_args(tmp_path, fonte=str(tmp_path / "nao-existe.mp4"))
    monkeypatch.setattr(serve, "_argumentos", lambda: args)

    assert serve.main() == 1

    assert "vídeo não encontrado" in capsys.readouterr().err
    assert journal_rows(tmp_path) == [(START, "start"), (END, INIT_FAILED)]


def test_sem_plano_do_chao_retorna_1_sem_abrir_servidor(tmp_path, monkeypatch, capsys):
    args = make_args(tmp_path / "journal", metres_per_pixel=None)
    monkeypatch.setattr(serve, "_argumentos", lambda: args)

    assert serve.main() == 1

    assert "sem plano do chão" in capsys.readouterr().err
    assert not (tmp_path / "journal").exists()


def test_falha_da_sessao_com_journal_aberto_retorna_1_e_fecha_o_journal_uma_vez(
    tmp_path, monkeypatch, capsys
):
    """`_session` fecha o próprio journal; `main` não o recebe e não fecha de novo."""
    args = make_args(tmp_path, archive_terminal_bags=True)
    monkeypatch.setattr(serve, "_argumentos", lambda: args)
    servers = []
    monkeypatch.setattr(serve, "_servidor", lambda *a: servers.append(a))

    def fail(*_a, **_k):
        raise OSError("secret-path-in-error")

    monkeypatch.setattr(serve, "TerminalBagArchive", fail)

    assert serve.main() == 1

    err = capsys.readouterr().err
    assert "não foi possível iniciar o arquivo terminal" in err
    assert "secret-path" not in err
    assert servers == []
    assert journal_rows(tmp_path) == [(START, "start"), (END, INIT_FAILED)]


def test_prazo_derivado_infinito_com_arquivo_diz_a_causa_e_nao_cria_journal(
    tmp_path, monkeypatch, capsys
):
    """`tau_s` de 1e308 passa pela config, e só o prazo da fila (4 x) estoura.

    É erro de config, não do arquivo terminal: a mensagem cita o campo a corrigir.
    """
    args = make_args(tmp_path / "journal", config=tau_enorme(tmp_path), archive_terminal_bags=True)
    monkeypatch.setattr(serve, "_argumentos", lambda: args)

    assert serve.main() == 1

    err = capsys.readouterr().err
    assert "flags.tau_s" in err
    assert "não foi possível iniciar o arquivo terminal" not in err
    assert not (tmp_path / "journal").exists()


def test_prazo_derivado_infinito_e_recusado_na_montagem_tambem_com_reconexao(tmp_path):
    """Com reconexão o arquivo só abre no primeiro quadro: tarde para recusar config."""
    args = make_args(tmp_path / "journal", archive_terminal_bags=True, reconnect_attempts=2)

    config = load_config(tau_enorme(tmp_path))

    with pytest.raises(ValueError, match=r"flags\.tau_s"):
        serve._session(args, PLANO, config)

    assert not (tmp_path / "journal").exists()


def test_tau_enorme_abre_sem_arquivo_ou_com_prazo_pedido(tmp_path):
    config = load_config(tau_enorme(tmp_path))
    for nome, opcoes in (
        ("sem-arquivo", {}),
        ("com-prazo", {"archive_terminal_bags": True, "queue_max_age_s": 600.0}),
    ):
        _, journal = serve._session(make_args(tmp_path / nome, **opcoes), PLANO, config)
        journal.close()


# ------------------------------------------------------------- fonte de arquivo


def test_arquivo_sem_journal_relata_fim_e_encerra_com_zero(monkeypatch, capsys, ctrl_c, tmp_path):
    args = make_args(tmp_path, journal_dir=None)
    patch_main(monkeypatch, args)

    assert serve.main() == 0

    out = capsys.readouterr().out
    assert "fonte   : synthetic.mp4 (arquivo)" in out
    assert "fonte acabou: 1 quadros, 0.0s, 0 na fila" in out
    assert "quadros descartados" not in out
    assert out.rstrip().endswith("encerrando...")
    assert list(tmp_path.iterdir()) == []


def test_fonte_interrompida_grava_segment_interrupted_com_o_motivo_da_saude(
    tmp_path, monkeypatch, ctrl_c
):
    args = make_args(tmp_path)
    patch_main(monkeypatch, args)

    def interrupted(_frames, _detector, _session, _panel, **kwargs):
        kwargs["source_health"].finish("interrupted", "read_failed")

    monkeypatch.setattr(serve, "processa", interrupted)

    assert serve.main() == 0

    assert journal_rows(tmp_path) == [(START, "start"), (INTERRUPTED, "read_failed")]


def test_ctrl_c_durante_o_processamento_fecha_o_journal_como_user_stop(
    tmp_path, monkeypatch, capsys
):
    args = make_args(tmp_path)
    patch_main(monkeypatch, args)

    def interrupted(*_a, **_k):
        raise KeyboardInterrupt

    monkeypatch.setattr(serve, "processa", interrupted)

    assert serve.main() == 0

    assert "encerrando..." in capsys.readouterr().out
    assert journal_rows(tmp_path) == [(START, "start"), (END, USER_STOP)]


def test_excecao_inesperada_marca_processing_exception_e_repropaga(tmp_path, monkeypatch):
    args = make_args(tmp_path)
    patch_main(monkeypatch, args)

    def broken(*_a, **_k):
        raise RuntimeError("falha no detector")

    monkeypatch.setattr(serve, "processa", broken)

    with pytest.raises(RuntimeError, match="falha no detector"):
        serve.main()

    assert journal_rows(tmp_path) == [(START, "start"), (INTERRUPTED, "processing_exception")]


def test_log_json_emite_inicio_e_fim_no_stderr_so_com_numeros(
    tmp_path, monkeypatch, capsys, ctrl_c
):
    args = make_args(tmp_path, journal_dir=None, log_json=True)
    patch_main(monkeypatch, args)

    assert serve.main() == 0

    lines = [json.loads(x) for x in capsys.readouterr().err.splitlines() if x.startswith("{")]
    assert [x["evento"] for x in lines] == ["inicio", "fim"]
    assert lines[0]["ao_vivo"] is False
    assert lines[0]["reconexao"] is False
    assert "synthetic" not in json.dumps(lines)


# -------------------------------------------------------------- fonte de câmera


def test_camera_fecha_com_motivo_da_saude_e_relata_descartes(tmp_path, monkeypatch, capsys, ctrl_c):
    camera = FakeCamera(confirmed=True, lost=7)
    args = make_args(tmp_path, fonte="0", journal_dir=None)
    patch_main(monkeypatch, args, camera=camera)

    assert serve.main() == 0

    captured = capsys.readouterr()
    assert "quadros descartados para não atrasar: 7" in captured.out
    assert "(ao vivo)" in captured.out
    assert camera.closed == ["read_failed", USER_STOP]
    assert NOT_CONFIRMED not in captured.err


def test_camera_com_release_nao_confirmado_avisa_nas_duas_tentativas_de_fechar(
    tmp_path, monkeypatch, capsys, ctrl_c
):
    camera = FakeCamera(confirmed=False)
    args = make_args(tmp_path, fonte="0", journal_dir=None)
    patch_main(monkeypatch, args, camera=camera)

    assert serve.main() == 0

    assert capsys.readouterr().err.count(NOT_CONFIRMED) == 2


# --------------------------------------------------------------- reconexão


def test_reconexao_esgotada_deixa_a_tela_no_ar_e_o_journal_registra_a_interrupcao(
    tmp_path, monkeypatch, capsys, ctrl_c
):
    weights = tmp_path / "local.pt"
    weights.write_bytes(b"x")
    args = make_args(
        tmp_path / "journal",
        fonte="0",
        reconnect_attempts=1,
        weights=str(weights),
    )
    monkeypatch.setattr(serve, "_argumentos", lambda: args)
    monkeypatch.setattr(serve, "_capture_factory", lambda _args: Capture)

    assert serve.main() == 0

    out = capsys.readouterr().out
    assert "fonte encerrada; estado de reconexão disponível na tela" in out
    assert "fonte acabou" not in out
    assert journal_rows(tmp_path / "journal") == [(START, "start"), (INTERRUPTED, "read_failed")]
