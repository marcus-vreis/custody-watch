"""#192: assinatura de aparência sai da RAM quando não serve mais à religação.

PRIVACY.md diz que a assinatura fica só na memória do processo, então ela não
pode ir ao arquivo terminal como o resto do estado ocioso. Com o arquivo
opt-in, a janela de re-ID fora do alcance de `reid.max_gap_s` e o pendente que
sumiu antes de fechar o perfil **perdem** a assinatura: a janela segue para o
disco sem ela, o pendente é esquecido. Quem não volta com o mesmo id não muda
religação nenhuma; quem volta mantém a identidade e recomeça o perfil.
"""

import sqlite3
from dataclasses import replace

import numpy as np
import pytest

from custody_watch.config import ReidConfig
from custody_watch.reid import SIGNATURE_SIZE, Appearance, TrackLinker
from custody_watch.terminal_bag_archive import TerminalBagArchive
from custody_watch.types import Point
from tests.sessoes_192 import (
    CICLOS,
    JANELA_S,
    observavel,
    pessoas_que_voltam,
    plano_sintetico,
    quadros_e_plano,
    roda,
    sintetico,
)

LONGE = Point(500.0, 500.0)


def _aparencia(eixo):
    return Appearance(tuple(float(i == eixo) for i in range(SIGNATURE_SIZE)))


def _religador(tmp_path, **config):
    archive = TerminalBagArchive(tmp_path / "t.sqlite")
    linker = TrackLinker(
        ReidConfig(**config), archive_call=lambda nome, *a: getattr(archive, nome)(*a)
    )
    return linker, archive


def _com_aparencia(quadros):
    """Assinatura por pessoa, estável no track e distinta entre ids."""
    for t, tracked in quadros:
        yield (
            t,
            [
                replace(
                    d,
                    appearance=Appearance(
                        tuple(
                            np.random.default_rng(d.track_id)
                            .dirichlet(np.full(SIGNATURE_SIZE, 0.15))
                            .tolist()
                        )
                    ),
                )
                if d.cls == "person"
                else d
                for d in tracked
            ],
        )


def _amostras(sessao):
    linker = sessao._s.linker
    return sum(len(w.samples) for w in linker._windows.values()) + sum(
        len(p) for p in linker._pending.values()
    )


# --- crescimento -------------------------------------------------------------


def test_sem_arquivo_a_sessao_guarda_tudo_como_antes():
    s = roda(_com_aparencia(sintetico()), plano_sintetico())._s
    assert sum(1 for w in s.linker._windows.values() if w.samples) >= CICLOS
    assert len(s.linker._pending) >= CICLOS - 1


def test_com_arquivo_pendentes_e_janelas_com_amostra_tem_teto(tmp_path):
    archive = TerminalBagArchive(tmp_path / "terminal.sqlite")
    sessao = roda(_com_aparencia(sintetico()), plano_sintetico(), archive)
    s = sessao._s
    reid = s.config.reid
    # Pendente: ociosidade mais o prazo de fechar o perfil. Janela: um pendente
    # ainda guardado a segura por mais `max_gap_s`.
    prazo_pendente = s.registry.idle_s + reid.max_settle_s
    prazo_janela = prazo_pendente + reid.max_gap_s
    assert all(s.t - nasceu <= prazo_pendente for nasceu in s.linker._pending_since.values())
    assert set(s.linker._pending_since) == set(s.linker._pending)
    assert all(s.t - w.last_t <= prazo_janela for w in s.linker._windows.values())
    # Um pendente e uma pessoa novos por ciclo de 20 s.
    assert len(s.linker._pending) <= prazo_pendente / 20.0 + 1
    assert len(s.linker._windows) <= prazo_janela / 20.0 + 1
    assert set(s.linker._canonical) == set(s.linker._windows)


# --- equivalência ------------------------------------------------------------


@pytest.mark.parametrize("cena", ["sintetico", "cenarios"])
def test_quem_nao_volta_com_o_mesmo_id_nao_muda_nada(tmp_path, cena):
    quadros, plano = quadros_e_plano(cena)
    quadros = list(_com_aparencia(quadros))
    base = roda(quadros, plano)
    arquivada = roda(
        quadros, plano, TerminalBagArchive(tmp_path / "t.sqlite"), alias_idle_s=JANELA_S
    )
    assert observavel(arquivada) == observavel(base)
    assert _amostras(arquivada) < _amostras(base)


def test_quem_volta_com_o_mesmo_id_mantem_identidade_e_custodia(tmp_path):
    _, plano = quadros_e_plano("pessoas_que_voltam")
    quadros = list(_com_aparencia(pessoas_que_voltam()))
    base = roda(quadros, plano)
    arquivada = roda(
        quadros, plano, TerminalBagArchive(tmp_path / "t.sqlite"), alias_idle_s=JANELA_S
    )
    assert observavel(arquivada) == observavel(base)


# --- religador isolado -------------------------------------------------------


def test_janela_no_alcance_da_religacao_guarda_a_assinatura(tmp_path):
    """Ociosa por `idle_s` curto, mas ainda candidata: a dona volta aos 30 s."""
    linker, _ = _religador(tmp_path, min_samples=1)
    linker.observe(1, 0.0, Point(0.0, 0.0), _aparencia(0))
    assert linker.esquece_aparencia(30.0, 5.0) == 0
    volta = linker.observe(2, 30.0, Point(0.0, 0.0), _aparencia(0))
    assert volta.linked_from == 1


def test_janela_fora_do_alcance_vai_ao_arquivo_sem_assinatura(tmp_path):
    linker, archive = _religador(tmp_path, min_samples=1)
    linker.observe(1, 0.0, Point(1.0, 2.0), _aparencia(0))
    assert linker.esquece_aparencia(30.1, 5.0) == 1
    assert linker._windows == {} and linker._canonical == {}
    assert archive.idle_reid_window(1) == (0.0, 0.0, Point(1.0, 2.0), 0)
    with sqlite3.connect(archive.path) as conexao:
        assert "signature" not in "".join(conexao.iterdump())

    # Volta com o mesmo id: mesma identidade, perfil só com o que veio depois.
    volta = linker.observe(1, 40.0, Point(1.0, 2.0), _aparencia(3))
    assert volta.canonical_id == 1 and volta.settled
    assert linker._windows[1].samples == [_aparencia(3)]
    assert archive.idle_reid_window(1) is None


def test_ociosidade_maior_que_o_alcance_prevalece(tmp_path):
    linker, _ = _religador(tmp_path, min_samples=1)
    linker.observe(1, 0.0, Point(0.0, 0.0), _aparencia(0))
    assert linker.esquece_aparencia(60.0, 60.0) == 0
    assert linker.esquece_aparencia(60.1, 60.0) == 1


def test_pendente_que_ainda_alcanca_a_janela_a_segura(tmp_path):
    """O perfil fecha depois do nascimento, e a religação conta do nascimento."""
    linker, _ = _religador(tmp_path, min_samples=2, max_settle_s=10.0)
    linker.observe(1, 0.0, Point(0.0, 0.0), _aparencia(0))
    linker.observe(1, 0.1, Point(0.0, 0.0), _aparencia(0))
    assert not linker.observe(2, 30.0, Point(0.0, 0.0), _aparencia(0)).settled
    assert linker.esquece_aparencia(35.0, 5.0) == 0
    assert linker.observe(2, 35.1, Point(0.0, 0.0), _aparencia(0)).linked_from == 1


def test_track_religado_volta_a_identidade_que_saiu_da_ram(tmp_path):
    linker, _ = _religador(tmp_path, min_samples=1)
    linker.observe(1, 0.0, Point(0.0, 0.0), _aparencia(0))
    assert linker.observe(2, 5.0, Point(0.0, 0.0), _aparencia(0)).linked_from == 1
    assert linker.esquece_aparencia(100.0, 5.0) == 1
    assert linker.links() == {2: 1}
    volta = linker.observe(2, 100.0, Point(0.0, 0.0), None)
    assert volta.canonical_id == 1 and volta.settled
    # A identidade própria também responde, e as duas são a mesma janela.
    assert linker.observe(1, 101.0, Point(0.0, 0.0), None).canonical_id == 1
    assert list(linker._windows) == [1]


def test_pendente_que_sumiu_e_esquecido_e_recomeca_se_voltar(tmp_path):
    linker, _ = _religador(tmp_path)
    assert not linker.observe(9, 0.0, LONGE, _aparencia(0)).settled
    linker.esquece_aparencia(60.5, 60.0)  # 0 + max_settle_s ainda dentro da ociosidade
    assert list(linker._pending) == [9]
    linker.esquece_aparencia(60.6, 60.0)
    assert linker._pending == {} and linker._pending_since == {}
    # Recomeça: um quadro só não fecha perfil, como em qualquer track novo.
    assert not linker.observe(9, 70.0, LONGE, _aparencia(0)).settled
    assert linker._pending_since == {9: 70.0}


def test_sem_arquivo_e_operacao_nula():
    linker = TrackLinker(ReidConfig(min_samples=1))
    linker.observe(1, 0.0, Point(0.0, 0.0), _aparencia(0))
    assert linker.esquece_aparencia(1e6, 1.0) == 0
    assert linker._windows[1].samples == [_aparencia(0)]


def test_falha_de_disco_preserva_a_janela_com_assinatura(tmp_path, monkeypatch):
    linker, archive = _religador(tmp_path, min_samples=1)
    linker.observe(1, 0.0, Point(0.0, 0.0), _aparencia(0))

    def falha(*_args):
        raise OSError("falha de disco simulada")

    monkeypatch.setattr(archive, "spill_reid_windows", falha)
    with pytest.raises(OSError, match="falha de disco"):
        linker.esquece_aparencia(1000.0, 5.0)
    assert linker._windows[1].samples == [_aparencia(0)]
    assert linker._canonical == {1: 1}
