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

from dataclasses import asdict, replace

import numpy as np
import pytest

from custody_watch.config import Config
from custody_watch.events import EventLog
from custody_watch.ground_plane import GroundPlane
from custody_watch.orchestrator import LiveSession
from custody_watch.party import TIME_EPSILON_S
from custody_watch.scenario_model import identity_plane
from custody_watch.scenarios import build_scenarios
from custody_watch.session_probe import synthetic_frames
from custody_watch.terminal_bag_archive import TerminalBagArchive

CICLOS = 20


def _sintetico(frames=100 * CICLOS):
    for frame in synthetic_frames(frames, seed=7):
        if not frame.dropped:
            yield frame.t, list(frame.tracked)


def _cenas_encadeadas(fps=10.0, folga_s=40.0):
    """Os onze cenários um depois do outro, ids disjuntos: grupos, vínculo
    fraco, re-ID por posição, AMBIGUA e acusação na mesma sessão longa."""
    inicio, deslocamento = 0.0, 0
    for cena in build_scenarios():
        ultimo = inicio
        for t, tracked in cena.frames(fps):
            ultimo = round(inicio + t, 9)
            yield ultimo, [replace(d, track_id=d.track_id + deslocamento) for d in tracked]
        inicio, deslocamento = round(ultimo + folga_s, 9), deslocamento + 1000


def _roda(quadros, plano, tmp_path=None, **kwargs):
    archive = None if tmp_path is None else TerminalBagArchive(tmp_path / "terminal.sqlite")
    sessao = LiveSession(
        plano,
        Config(),
        events=EventLog(max_events=1_000_000),
        terminal_archive=archive,
        **kwargs,
    )
    for t, tracked in quadros:
        sessao.feed(t, tracked)
    return sessao


def _plano_sintetico():
    return GroundPlane(np.diag([0.01, 0.01, 1.0]))


def _identidade_viva(sessao, janela):
    s = sessao._s
    corte = s.t - s.config.pipeline.history_window_s
    tolerancia = s.config.party.max_gap_s + TIME_EPSILON_S
    return janela[-1].t >= corte or s.t - janela[-1].t <= tolerancia


def _observavel(sessao):
    s = sessao._s
    # Toda identidade da sessão, não só as que têm grupo na RAM.
    pessoas = sorted(set(s.linker._windows) | set(s.flags.people()))
    return {
        "eventos": [e.to_dict() for e in sessao.events],
        "fila": sessao.queue(),
        "flags": {p: s.flags.for_person(p) for p in sorted(s.flags.people())},
        "grupos": {p: sessao.party_of(p) for p in pessoas},
        "links": sessao.result().links,
        "bag_links": sessao.result().bag_links,
        "bagagens": sorted((asdict(b) for b in s.registry.all()), key=lambda bag: bag["bag_id"]),
        "near_since": dict(s.near_since),
        "together_since": dict(s.together_since),
        "proximity_flagged": set(s.proximity_flagged),
    }


def test_sem_arquivo_estado_encerrado_cresce_como_antes():
    """Sem arquivo nada expira (mesmo gatilho do #191)."""
    sessao = _roda(_sintetico(), _plano_sintetico())
    s = sessao._s
    assert len(s.missing) >= CICLOS - 2
    assert len(s.contact_flagged) >= CICLOS - 2
    assert len(s.history) >= CICLOS - 2


def test_com_arquivo_estado_encerrado_tem_teto(tmp_path):
    sessao = _roda(_sintetico(), _plano_sintetico(), tmp_path)
    s = sessao._s
    abertas = {b.bag_id for b in sessao.anchors()}
    # Só custódia aberta mantém ausência e deduplicação de contato.
    assert set(s.missing) <= abertas
    assert {bag for _, bag in s.contact_flagged} <= abertas
    # Só quem foi visto dentro da janela de histórico (ou da tolerância) fica.
    assert all(_identidade_viva(sessao, janela) for janela in s.history.values())
    assert len(s.history) <= 2
    # Sem crescimento por ciclo: o teto não depende da duração.
    assert len(s.missing) <= 2 and len(s.contact_flagged) <= 2


@pytest.mark.parametrize("cena", ["sintetico", "cenarios"])
def test_com_arquivo_eventos_e_identidades_identicos(tmp_path, cena):
    if cena == "sintetico":
        quadros, plano = list(_sintetico(100 * 30)), _plano_sintetico()
    else:
        quadros, plano = list(_cenas_encadeadas()), identity_plane()
    base = _roda(quadros, plano)
    arquivada = _roda(quadros, plano, tmp_path, alias_idle_s=5.0)

    assert _observavel(arquivada) == _observavel(base)

    b, a = base._s, arquivada._s
    # O que ficou na RAM é exatamente o que ainda decide alguma coisa.
    abertas = {bag.bag_id for bag in b.registry.unresolved()} - {
        bag.bag_id for bag in b.registry.unresolved() if bag.state.name == "AMBIGUA"
    }
    assert a.missing == {k: v for k, v in b.missing.items() if k in abertas}
    assert a.contact_flagged == {c for c in b.contact_flagged if c[1] in abertas}
    assert a.history == {
        p: janela for p, janela in b.history.items() if _identidade_viva(base, janela)
    }
    # E alguma coisa saiu de fato: o teste não passa por omissão.
    assert len(a.missing) < len(b.missing)
    assert len(a.contact_flagged) < len(b.contact_flagged)
    assert len(a.history) < len(b.history)


def test_equivalencia_quadro_a_quadro_no_sintetico(tmp_path):
    """Não só no fim: a fila e os eventos coincidem a cada quadro."""
    base = LiveSession(_plano_sintetico(), Config(), events=EventLog(max_events=100_000))
    arquivada = LiveSession(
        _plano_sintetico(),
        Config(),
        events=EventLog(max_events=100_000),
        terminal_archive=TerminalBagArchive(tmp_path / "terminal.sqlite"),
    )
    for t, tracked in _sintetico(100 * 8):
        base.feed(t, tracked)
        arquivada.feed(t, tracked)
        assert arquivada.events.total_events == base.events.total_events
        assert arquivada.queue() == base.queue()
    assert [e.to_dict() for e in arquivada.events] == [e.to_dict() for e in base.events]
