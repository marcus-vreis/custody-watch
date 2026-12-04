"""#192: estado do lado pessoa que nenhuma decisão volta a ler sai da RAM.

Três coleções crescem uma entrada por bagagem ou por identidade da sessão,
mesmo depois que a entrada deixou de influir em qualquer decisão:

- `missing`: ausência de cada bagagem; só `resolve_removals` lê, e só para
  custódia aberta (nem terminal nem AMBIGUA, as duas sem volta);
- `contact_flagged`: deduplicação do N2 de contato; só `relational_flags` lê,
  com a mesma guarda, e `esquece_contatos_do_dono` só filtra a bagagem cuja
  posse acabou de mudar;
- `history`: janela de cada identidade; quem ficou fora de quadro por mais que
  `history_window_s` volta com a janela zerada, e `esquece_proximidade_
  interrompida` já o lê como sumido depois de `party.max_gap_s`.

Com o arquivo terminal opt-in (mesmo gatilho do #191) essas entradas saem; sem
arquivo nada muda. O contrato é o de sempre: eventos, fila, flags, grupos e
identidades saem idênticos aos da sessão que guarda tudo.
"""

import pytest

from custody_watch.config import Config
from custody_watch.events import EventLog
from custody_watch.orchestrator import LiveSession
from custody_watch.terminal_bag_archive import TerminalBagArchive
from tests.sessoes_192 import (
    CENAS,
    CICLOS,
    identidade_viva,
    observavel,
    plano_sintetico,
    roda,
    sintetico,
)


def test_sem_arquivo_estado_encerrado_cresce_como_antes():
    """Sem arquivo nada expira (mesmo gatilho do #191)."""
    sessao = roda(sintetico(), plano_sintetico())
    s = sessao._s
    assert len(s.missing) >= CICLOS - 2
    assert len(s.contact_flagged) >= CICLOS - 2
    assert len(s.history) >= CICLOS - 2


def test_com_arquivo_estado_encerrado_tem_teto(tmp_path):
    archive = TerminalBagArchive(tmp_path / "terminal.sqlite")
    sessao = roda(sintetico(), plano_sintetico(), archive)
    s = sessao._s
    abertas = {b.bag_id for b in sessao.anchors()}
    # Só custódia aberta mantém ausência e deduplicação de contato.
    assert set(s.missing) <= abertas
    assert {bag for _, bag in s.contact_flagged} <= abertas
    # Só quem foi visto dentro da janela de histórico (ou da tolerância) fica.
    assert all(identidade_viva(sessao, janela) for janela in s.history.values())
    assert len(s.history) <= 2
    # Sem crescimento por ciclo: o teto não depende da duração.
    assert len(s.missing) <= 2 and len(s.contact_flagged) <= 2


@pytest.mark.parametrize("cena", CENAS)
def test_com_arquivo_eventos_e_identidades_identicos(sessoes_192, cena):
    base, arquivada = sessoes_192.base(cena), sessoes_192.arquivada(cena)

    assert observavel(arquivada) == observavel(base)

    b, a = base._s, arquivada._s
    # O que ficou na RAM é exatamente o que ainda decide alguma coisa.
    abertas = {bag.bag_id for bag in b.registry.unresolved()} - {
        bag.bag_id for bag in b.registry.unresolved() if bag.state.name == "AMBIGUA"
    }
    assert a.missing == {k: v for k, v in b.missing.items() if k in abertas}
    assert a.contact_flagged == {c for c in b.contact_flagged if c[1] in abertas}
    assert a.history == {
        p: janela for p, janela in b.history.items() if identidade_viva(base, janela)
    }
    # E alguma coisa saiu de fato: o teste não passa por omissão.
    assert len(a.missing) < len(b.missing)
    assert len(a.contact_flagged) < len(b.contact_flagged)
    assert len(a.history) < len(b.history)


def test_equivalencia_quadro_a_quadro_no_sintetico(tmp_path):
    """Não só no fim: a fila e os eventos coincidem a cada quadro."""
    base = LiveSession(plano_sintetico(), Config(), events=EventLog(max_events=100_000))
    arquivada = LiveSession(
        plano_sintetico(),
        Config(),
        events=EventLog(max_events=100_000),
        terminal_archive=TerminalBagArchive(tmp_path / "terminal.sqlite"),
    )
    for t, tracked in sintetico(100 * 8):
        base.feed(t, tracked)
        arquivada.feed(t, tracked)
        assert arquivada.events.total_events == base.events.total_events
        assert arquivada.queue() == base.queue()
    assert [e.to_dict() for e in arquivada.events] == [e.to_dict() for e in base.events]
