"""GET atendido com corpo pendente não perde a resposta no Windows.

`do_GET` respondia sem ler o corpo que o pedido anunciou. A conexão fecha
depois da resposta, e no Windows fechar com bytes não lidos no socket vira
RST: o cliente perde a resposta já enviada (`ConnectionAbortedError`,
WinError 10053). Era a falha intermitente de
`test_token_nunca_aparece_em_resposta_nem_no_terminal`, que manda `b"{}"` em
todos os pedidos; nenhum token vazava, a resposta é que sumia.

A corrida tem duas metades. Primeiro, o corpo só fica no socket quando chega
depois que o servidor leu os cabeçalhos; junto com eles, vai para o buffer de
leitura e não sobra nada. Depois, o RST só apaga a resposta se ela ainda não
saiu do buffer de envio. O teste fixa a primeira (o cliente manda o corpo
depois dos cabeçalhos lidos, o servidor só segue com o corpo no socket) e
confere a causa da segunda sem depender de sorte: no fechamento, o socket do
servidor não pode ter byte não lido.
"""

import http.client
import select
import threading

import numpy as np
import pytest

from custody_watch import servidor as modulo_servidor
from custody_watch.painel import Painel
from custody_watch.servidor import Servidor
from tests.test_servidor import _sessao_viva
from tests.test_servidor_token import _bearer, _token

ESPERA_S = 5.0
CORPO = b"{}"


@pytest.fixture
def servidor_em_ordem(request, monkeypatch):
    token = request.param
    cabecalhos_lidos = threading.Event()
    fechada = threading.Event()
    sobra_no_fechamento = []
    le_cabecalhos = modulo_servidor._Atendente.parse_request

    def le_e_espera_o_corpo(atendente):
        aceito = le_cabecalhos(atendente)
        cabecalhos_lidos.set()
        select.select([atendente.connection], [], [], ESPERA_S)
        return aceito

    monkeypatch.setattr(modulo_servidor._Atendente, "parse_request", le_e_espera_o_corpo)

    painel = Painel()
    painel.atualiza(np.zeros((8, 8, 3), np.uint8), {"t": 3.0})
    servidor = Servidor(painel, "127.0.0.1", 0, sessao=_sessao_viva(), token=token)
    fecha = servidor.shutdown_request

    def fecha_e_avisa(pedido):
        sobra_no_fechamento.append(bool(select.select([pedido], [], [], 0)[0]))
        fecha(pedido)
        fechada.set()

    servidor.shutdown_request = fecha_e_avisa
    thread = threading.Thread(target=servidor.serve_forever, args=(0.05,), daemon=True)
    thread.start()
    try:
        yield servidor, token, cabecalhos_lidos, fechada, sobra_no_fechamento
    finally:
        servidor.encerra()
        thread.join(5.0)


@pytest.mark.parametrize(
    "servidor_em_ordem", [None, _token()], ids=["sem_token", "com_token"], indirect=True
)
@pytest.mark.parametrize(
    ("rota", "esperado"),
    [("/estado", 200), ("/healthz", 200), ("/nao-existe", 404)],
)
def test_get_com_corpo_entrega_a_resposta_depois_do_fechamento(servidor_em_ordem, rota, esperado):
    servidor, token, cabecalhos_lidos, fechada, sobra_no_fechamento = servidor_em_ordem
    conexao = http.client.HTTPConnection("127.0.0.1", servidor.porta, timeout=ESPERA_S)
    try:
        conexao.putrequest("GET", rota)
        for nome, valor in (_bearer(token) if token else {}).items():
            conexao.putheader(nome, valor)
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


@pytest.mark.parametrize(
    "servidor_em_ordem", [None, _token()], ids=["sem_token", "com_token"], indirect=True
)
@pytest.mark.parametrize("metodo", ["HEAD", "OPTIONS"])
def test_metodo_sem_rota_com_corpo_entrega_o_501_depois_do_fechamento(servidor_em_ordem, metodo):
    servidor, token, cabecalhos_lidos, fechada, sobra_no_fechamento = servidor_em_ordem
    conexao = http.client.HTTPConnection("127.0.0.1", servidor.porta, timeout=ESPERA_S)
    try:
        conexao.putrequest(metodo, "/estado")
        for nome, valor in (_bearer(token) if token else {}).items():
            conexao.putheader(nome, valor)
        conexao.putheader("Content-Length", str(len(CORPO)))
        conexao.endheaders()
        assert cabecalhos_lidos.wait(ESPERA_S)
        conexao.send(CORPO)
        assert fechada.wait(ESPERA_S)
        resposta = conexao.getresponse()
        resposta.read()
        assert resposta.status == 501
        assert sobra_no_fechamento == [False]
    finally:
        conexao.close()


@pytest.mark.parametrize("metodo", ["GET", "HEAD", "OPTIONS"])
def test_metodo_sem_credencial_responde_401_em_qualquer_metodo(metodo):
    """A checagem de token fica em `parse_request`, antes de qualquer `do_*`."""
    painel = Painel()
    servidor = Servidor(painel, "127.0.0.1", 0, sessao=_sessao_viva(), token=_token())
    thread = threading.Thread(target=servidor.serve_forever, args=(0.05,), daemon=True)
    thread.start()
    conexao = http.client.HTTPConnection("127.0.0.1", servidor.porta, timeout=ESPERA_S)
    try:
        conexao.request(metodo, "/estado")
        resposta = conexao.getresponse()
        resposta.read()
        assert resposta.status == 401
    finally:
        conexao.close()
        servidor.encerra()
        thread.join(5.0)
