"""#192: a última observação de cada track no portão de plausibilidade.

`PlausibilityGate._last` guarda, por track bruto, a última observação aceita, e
fica com uma entrada por track da sessão (`gate_tracks`). Esquecer a entrada
mudaria a decisão: o track que volta depois de muito tempo, longe demais para
a velocidade, seria aceito em vez de descartado. Com o arquivo terminal opt-in,
a entrada sem uso há mais que `alias_idle_s` vai para o mesmo SQLite (id,
classe, posição no chão e instante) e volta na primeira observação daquele
track. Sem arquivo nada muda.
"""

import sqlite3

import pytest

from custody_watch.config import Config
from custody_watch.events import EventLog
from custody_watch.orchestrator import LiveSession
from custody_watch.scenario_model import identity_plane
from custody_watch.terminal_bag_archive import TerminalBagArchive
from custody_watch.tracking import PlausibilityGate, TrackedDetection
from custody_watch.types import Observation, Point
from tests.sessoes_192 import (
    CENAS,
    CICLOS,
    identidades,
    observavel,
    plano_sintetico,
    roda,
    sintetico,
)


def test_sem_arquivo_portao_cresce_como_antes():
    s = roda(sintetico(), plano_sintetico())._s
    assert len(s.gate._last) >= 2 * CICLOS


def test_com_arquivo_portao_tem_teto(tmp_path):
    archive = TerminalBagArchive(tmp_path / "terminal.sqlite")
    s = roda(sintetico(), plano_sintetico(), archive)._s
    corte = s.t - s.registry.idle_s
    assert all(o.t >= corte for o in s.gate._last.values())
    # Três tracks por ciclo de 20 s: só os ciclos dentro da janela ficam.
    assert len(s.gate._last) <= 3 * (s.registry.idle_s / 20.0 + 1)
    with sqlite3.connect(s.registry._archive.path) as conexao:
        guardados = conexao.execute("SELECT COUNT(*) FROM idle_gate").fetchone()[0]
    assert guardados + len(s.gate._last) >= 2 * CICLOS


@pytest.mark.parametrize("cena", CENAS)
def test_com_arquivo_eventos_e_identidades_identicos(sessoes_192, cena):
    base, arquivada = sessoes_192.base(cena), sessoes_192.arquivada(cena)

    # `observavel` inclui as rejeições do portão.
    assert observavel(arquivada) == observavel(base)
    assert len(arquivada._s.gate._last) < len(base._s.gate._last)


def test_pessoas_que_voltam_trazem_a_observacao_do_disco(sessoes_192):
    arquivada = sessoes_192.arquivada("pessoas_que_voltam")
    assert arquivada._s.registry._archive.observacoes_restauradas > 0


def _salto(sessao, longe_m):
    """Track 1 visto no zero; volta 100 s depois a `longe_m` metros."""
    sessao.feed(0.0, [TrackedDetection(1, "person", (-0.4, -1.7, 0.4, 0.0))])
    for i in range(1, 100):
        sessao.feed(float(i), [])
    sessao.feed(100.0, [TrackedDetection(1, "person", (longe_m - 0.4, -1.7, longe_m + 0.4, 0.0))])


@pytest.mark.parametrize("longe_m", [100.0, 5000.0])
def test_track_que_volta_longe_demais_tem_a_mesma_decisao(tmp_path, longe_m):
    """100 m em 100 s passa (1 m/s); 5 km em 100 s é salto impossível e cai.
    Sem a entrada guardada, os dois passariam."""

    def sessao(archive=None):
        return LiveSession(
            identity_plane(),
            Config(),
            events=EventLog(max_events=1000),
            terminal_archive=archive,
            alias_idle_s=None if archive is None else 5.0,
        )

    base = sessao()
    arquivada = sessao(TerminalBagArchive(tmp_path / "t.sqlite"))
    _salto(base, longe_m)
    _salto(arquivada, longe_m)
    assert arquivada._s.gate.rejected == base._s.gate.rejected == int(longe_m > 2500)
    # Mesmas identidades no religador, na RAM ou no arquivo (#192).
    assert identidades(arquivada) == identidades(base)


def _chamada(archive):
    return lambda nome, *args: getattr(archive, nome)(*args)


def test_portao_isolado_guarda_e_devolve_a_mesma_observacao(tmp_path):
    archive = TerminalBagArchive(tmp_path / "t.sqlite")
    gate = PlausibilityGate(25.0, archive_call=_chamada(archive))
    a = Observation(7, "suitcase", Point(1.25, -3.5), 0.1)
    assert gate.accept(a)
    assert gate.expire(0.1) == 0  # visto no corte não sai
    assert gate.expire(0.2) == 1
    assert gate._last == {}
    assert archive.idle_observation(7) == a
    # Volta na próxima observação, e a decisão usa a guardada: 100 m em 1 s cai.
    assert not gate.accept(Observation(7, "suitcase", Point(101.25, -3.5), 1.1))
    assert gate._last == {7: a}
    assert archive.idle_observation(7) is None
    assert gate.accept(Observation(7, "suitcase", Point(2.0, -3.5), 1.2))


def test_falha_ao_guardar_preserva_ram(tmp_path, monkeypatch):
    archive = TerminalBagArchive(tmp_path / "t.sqlite")
    gate = PlausibilityGate(25.0, archive_call=_chamada(archive))
    gate.accept(Observation(7, "person", Point(0.0, 0.0), 0.0))

    def falha(*_args):
        raise OSError("falha de disco simulada")

    monkeypatch.setattr(archive, "spill_observations", falha)
    with pytest.raises(OSError, match="falha de disco"):
        gate.expire(10.0)
    assert list(gate._last) == [7]
