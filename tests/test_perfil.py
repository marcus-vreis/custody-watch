"""Latência por estágio e FPS efetivo: janela limitada, só números, relógio injetado."""

import json
import threading

import pytest

from custody_watch.perfil import ESTAGIOS, PERFIL_NULO, TOTAL, PerfilEstagios


class Relogio:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def _quadro(perfil, relogio, detecta=0.0, sessao=0.0, painel=0.0, passo=0.1):
    for nome, duracao in (("detecta", detecta), ("sessao", sessao), ("painel", painel)):
        with perfil.medir(nome):
            relogio.t += duracao
    perfil.fim_de_quadro()
    relogio.t += passo


def test_sem_quadros_nao_inventa_numero():
    snap = PerfilEstagios().snapshot()
    assert snap["janela_quadros"] == 0
    assert snap["fps_efetivo"] is None
    assert snap["estagios"] == {}


def test_um_quadro_tem_latencia_mas_nao_fps():
    relogio = Relogio()
    perfil = PerfilEstagios(relogio=relogio)
    _quadro(perfil, relogio, detecta=0.05)
    snap = perfil.snapshot()
    assert snap["fps_efetivo"] is None
    assert snap["estagios"]["detecta"]["max_ms"] == 50.0


def test_latencia_por_estagio_soma_no_quadro_e_fps_vem_do_intervalo():
    relogio = Relogio()
    perfil = PerfilEstagios(relogio=relogio)
    for _ in range(11):
        _quadro(perfil, relogio, detecta=0.03, sessao=0.01, painel=0.02, passo=0.04)

    snap = perfil.snapshot()
    assert snap["janela_quadros"] == 11
    # 10 intervalos de 0.1 s entre 11 quadros terminados
    assert snap["fps_efetivo"] == pytest.approx(10.0, abs=1e-6)
    est = snap["estagios"]
    assert set(est) == {*ESTAGIOS, TOTAL}
    assert est["detecta"]["p50_ms"] == pytest.approx(30.0)
    assert est["sessao"]["media_ms"] == pytest.approx(10.0)
    assert est[TOTAL]["p95_ms"] == pytest.approx(60.0)
    assert all(e["n"] == 11 for e in est.values())


def test_percentil_p95_pega_a_cauda_e_max_o_pior_quadro():
    relogio = Relogio()
    perfil = PerfilEstagios(relogio=relogio)
    for i in range(100):
        _quadro(perfil, relogio, detecta=0.5 if i == 99 else 0.01)
    detecta = perfil.snapshot()["estagios"]["detecta"]
    assert detecta["p50_ms"] == pytest.approx(10.0)
    assert detecta["p95_ms"] == pytest.approx(10.0)  # 1 em 100 fica acima do p95
    assert detecta["max_ms"] == pytest.approx(500.0)


def test_janela_e_limitada_e_esquece_o_passado():
    relogio = Relogio()
    perfil = PerfilEstagios(janela=5, relogio=relogio)
    for _ in range(20):
        _quadro(perfil, relogio, detecta=1.0)  # lento, no começo
    for _ in range(5):
        _quadro(perfil, relogio, detecta=0.01)
    snap = perfil.snapshot()
    assert snap["janela_quadros"] == 5
    assert snap["estagios"]["detecta"]["max_ms"] == pytest.approx(10.0)
    assert snap["estagios"]["detecta"]["n"] == 5


@pytest.mark.parametrize("janela", [0, 1, -3, 2.5, "10", True])
def test_janela_invalida_e_recusada(janela):
    with pytest.raises(ValueError):
        PerfilEstagios(janela=janela)


def test_estagio_desconhecido_e_recusado():
    perfil = PerfilEstagios()
    with pytest.raises(ValueError):
        perfil.medir("rosto")
    with pytest.raises(ValueError):
        perfil.registra("rosto", 0.1)


def test_duracao_negativa_do_relogio_vira_zero():
    perfil = PerfilEstagios()
    perfil.registra("detecta", -5.0)
    perfil.fim_de_quadro()
    assert perfil.snapshot()["estagios"]["detecta"]["max_ms"] == 0.0


def test_snapshot_e_so_numero_e_serializa():
    relogio = Relogio()
    perfil = PerfilEstagios(relogio=relogio)
    for _ in range(3):
        _quadro(perfil, relogio, detecta=0.02)
    texto = json.dumps(perfil.snapshot(), allow_nan=False)

    def folhas(valor):
        if isinstance(valor, dict):
            for item in valor.values():
                yield from folhas(item)
        else:
            yield valor

    assert all(v is None or isinstance(v, (int, float)) for v in folhas(json.loads(texto)))


def test_perfil_nulo_nao_guarda_nada_e_aceita_o_mesmo_uso():
    with PERFIL_NULO.medir("detecta"):
        pass
    PERFIL_NULO.fim_de_quadro()
    assert not hasattr(PERFIL_NULO, "snapshot")


def test_leitura_concorrente_nao_quebra_a_escrita():
    perfil = PerfilEstagios(janela=50)
    parar = threading.Event()
    erros = []

    def le():
        while not parar.is_set():
            try:
                perfil.snapshot()
            except Exception as erro:  # pragma: no cover - só falha se houver corrida
                erros.append(erro)

    leitor = threading.Thread(target=le)
    leitor.start()
    for _ in range(2000):
        with perfil.medir("detecta"):
            pass
        perfil.fim_de_quadro()
    parar.set()
    leitor.join(5.0)
    assert erros == []
    assert perfil.snapshot()["janela_quadros"] == 50


def test_descartes_somam_no_total_e_a_janela_so_lembra_dos_ultimos_quadros():
    relogio = Relogio()
    perfil = PerfilEstagios(janela=3, relogio=relogio)
    snap = perfil.snapshot()
    assert snap["quadros_descartados_total"] == 0 and snap["quadros_descartados_janela"] == 0

    perfil.descarta(5)
    _quadro(perfil, relogio)
    for _ in range(3):
        _quadro(perfil, relogio)

    snap = perfil.snapshot()
    assert snap["quadros_descartados_total"] == 5
    assert snap["quadros_descartados_janela"] == 0  # o quadro com perdas saiu da janela de 3

    perfil.descarta(2)
    perfil.descarta(1)
    _quadro(perfil, relogio)
    snap = perfil.snapshot()
    assert snap["quadros_descartados_total"] == 8
    assert snap["quadros_descartados_janela"] == 3


@pytest.mark.parametrize("n", [-1, 1.5, "2", True, None])
def test_descartes_invalidos_sao_recusados_sem_alterar_a_contagem(n):
    perfil = PerfilEstagios()
    with pytest.raises(ValueError):
        perfil.descarta(n)
    assert perfil.snapshot()["quadros_descartados_total"] == 0


def test_perfil_nulo_aceita_descarte_sem_guardar():
    PERFIL_NULO.descarta(3)
