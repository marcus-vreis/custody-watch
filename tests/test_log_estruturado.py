"""Log operacional em JSON por linha: lista fechada de eventos, só números."""

import io
import json
import logging

import pytest

from custody_watch import log_estruturado as log


@pytest.fixture
def saida():
    buffer = io.StringIO()
    handler = log.liga(buffer)
    yield buffer
    log.desliga(handler)


def _linhas(buffer):
    return [json.loads(x) for x in buffer.getvalue().splitlines()]


def test_desligado_por_padrao_nao_escreve_nada(capsys):
    log.emite("inicio", ao_vivo=True)
    log.emite("latencia", fps_efetivo=9.5)
    captura = capsys.readouterr()
    assert captura.out == "" and captura.err == ""


def test_uma_linha_json_por_evento_com_ts_nivel_e_evento(saida):
    log.emite("inicio", ao_vivo=True, reconexao=False)
    log.emite("latencia", fps_efetivo=9.5, estagios={"detecta": {"p95_ms": 41.2, "n": 300}})
    linhas = _linhas(saida)
    assert [x["evento"] for x in linhas] == ["inicio", "latencia"]
    assert all(x["nivel"] == "INFO" and x["ts"].endswith("+00:00") for x in linhas)
    assert linhas[0]["ao_vivo"] is True
    assert linhas[1]["estagios"]["detecta"]["p95_ms"] == 41.2
    assert saida.getvalue().count("\n") == 2


def test_texto_livre_objeto_e_bytes_sao_descartados_dos_campos(saida):
    log.emite(
        "latencia",
        fonte="rtsp://usuario:senha@10.0.0.5/cam",
        caminho="C:/Users/fulano/video.mp4",
        erro="falha em pessoa 3",
        quadro=b"\xff\xd8jpeg",
        imagem=[[1, 2], [3, 4]],
        objeto=object(),
        fps_efetivo=10.0,
        aninhado={"pessoa": "Fulano", "p95_ms": 3.0},
    )
    (linha,) = _linhas(saida)
    assert linha["fps_efetivo"] == 10.0
    assert linha["aninhado"] == {"p95_ms": 3.0}
    bruto = saida.getvalue()
    for proibido in ("rtsp", "senha", "Users", "fulano", "Fulano", "pessoa", "jpeg", "objeto"):
        assert proibido not in bruto


def test_evento_fora_da_lista_nao_leva_conteudo(saida):
    log.emite("pessoa_rastreada", track_id=7, fps_efetivo=1.0)
    (linha,) = _linhas(saida)
    assert linha["evento"] == "evento_descartado"
    assert set(linha) == {"ts", "nivel", "evento"}


def test_nan_e_infinito_nao_viram_json_invalido(saida):
    log.emite("latencia", a=float("nan"), b=float("inf"), c=1.5)
    (linha,) = _linhas(saida)
    assert linha["c"] == 1.5 and "a" not in linha and "b" not in linha


def test_campos_nao_sobrescrevem_ts_nivel_evento(saida):
    log.emite("fim", ts=1, nivel=2, evento=3, quadros=4)
    (linha,) = _linhas(saida)
    assert linha["evento"] == "fim" and linha["nivel"] == "INFO" and linha["quadros"] == 4
    assert isinstance(linha["ts"], str)


def test_desliga_remove_o_handler_e_cala_o_log():
    buffer = io.StringIO()
    handler = log.liga(buffer)
    log.desliga(handler)
    log.emite("inicio")
    assert buffer.getvalue() == ""
    assert handler not in logging.getLogger(log.NOME).handlers


def test_log_nao_propaga_para_o_root(saida):
    visto = []
    espia = logging.Handler()
    espia.emit = visto.append
    raiz = logging.getLogger()
    raiz.addHandler(espia)
    try:
        log.emite("inicio")
    finally:
        raiz.removeHandler(espia)
    assert visto == []
    assert len(saida.getvalue().splitlines()) == 1


def test_latencia_leva_os_quadros_descartados_como_numero(saida):
    from custody_watch.perfil import PerfilEstagios

    perfil = PerfilEstagios()
    perfil.descarta(4)
    perfil.fim_de_quadro()
    log.emite("latencia", **perfil.snapshot())

    (linha,) = _linhas(saida)
    assert linha["quadros_descartados_total"] == 4
    assert linha["quadros_descartados_janela"] == 4
