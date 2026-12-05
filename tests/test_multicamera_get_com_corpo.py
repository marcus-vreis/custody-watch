"""GET/HEAD/OPTIONS com corpo pendente não perdem a resposta no multicâmera (Windows).

Mesma corrida de `test_get_com_corpo.py`, no servidor do laboratório: o
manipulador respondia sem ler o corpo anunciado, a conexão fecha depois da
resposta e, no Windows, fechar com bytes não lidos vira RST. O teste fixa a
ordem (o cliente manda o corpo depois dos cabeçalhos lidos) e confere a causa
sem depender de sorte: no fechamento, o socket do servidor não pode ter byte
não lido.
"""

import http.client
import select
import threading

import pytest

from custody_watch import multicamera_server
from custody_watch.camera_registry import load_camera_registry
from custody_watch.multicamera_media import FrameImages
from custody_watch.multicamera_server import ReplayServer
from custody_watch.multicamera_view import ReplayView
from tests.multicamera_fixture import make_registry

ESPERA_S = 5.0
CORPO = b"{}"


@pytest.fixture
def servidor_em_ordem(tmp_path, monkeypatch):
    cabecalhos_lidos = threading.Event()
    fechada = threading.Event()
    sobra_no_fechamento = []
    le_cabecalhos = multicamera_server._Handler.parse_request

    def le_e_espera_o_corpo(atendente):
        aceito = le_cabecalhos(atendente)
        cabecalhos_lidos.set()
        select.select([atendente.connection], [], [], ESPERA_S)
        return aceito

    monkeypatch.setattr(multicamera_server._Handler, "parse_request", le_e_espera_o_corpo)

    registry = load_camera_registry(make_registry(tmp_path))
    servidor = ReplayServer(ReplayView(registry), FrameImages(registry), port=0)
    fecha = servidor.shutdown_request

    def fecha_e_avisa(pedido):
        sobra_no_fechamento.append(bool(select.select([pedido], [], [], 0)[0]))
        fecha(pedido)
        fechada.set()

    servidor.shutdown_request = fecha_e_avisa
    thread = threading.Thread(target=servidor.serve_forever, args=(0.05,), daemon=True)
    thread.start()
    try:
        yield servidor, cabecalhos_lidos, fechada, sobra_no_fechamento
    finally:
        servidor.shutdown()
        servidor.server_close()
        thread.join(5.0)


@pytest.mark.parametrize(
    ("metodo", "rota", "esperado"),
    [
        ("GET", "/healthz", 200),
        ("GET", "/api/config", 200),
        ("GET", "/nao-existe", 404),
        ("HEAD", "/healthz", 200),
        ("OPTIONS", "/healthz", 501),
    ],
)
def test_pedido_com_corpo_entrega_a_resposta_depois_do_fechamento(
    servidor_em_ordem, metodo, rota, esperado
):
    servidor, cabecalhos_lidos, fechada, sobra_no_fechamento = servidor_em_ordem
    conexao = http.client.HTTPConnection("127.0.0.1", servidor.server_port, timeout=ESPERA_S)
    try:
        conexao.putrequest(metodo, rota)
        conexao.putheader("Content-Length", str(len(CORPO)))
        conexao.endheaders()
        assert cabecalhos_lidos.wait(ESPERA_S)
        conexao.send(CORPO)
        assert fechada.wait(ESPERA_S)
        resposta = conexao.getresponse()
        resposta.read()
        assert resposta.status == esperado
        assert sobra_no_fechamento == [False]
    finally:
        conexao.close()
