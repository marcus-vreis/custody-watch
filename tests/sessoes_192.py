"""Sessões longas da #192, compartilhadas pelos testes de retenção do lado pessoa.

Cada cena roda uma vez por processo de teste em dois modos: a sessão que guarda
tudo (sem arquivo) e a sessão com arquivo terminal e janela de ociosidade
curta (`JANELA_S`), em que todas as políticas da #192 agem. O arquivo conta as
restaurações, para que um teste prove que a cena exercita a volta do disco.
"""

from __future__ import annotations

import sqlite3
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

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
JANELA_S = 5.0
CENAS = ("sintetico", "cenarios", "pessoas_que_voltam")


def sintetico(frames=100 * CICLOS):
    for frame in synthetic_frames(frames, seed=7):
        if not frame.dropped:
            yield frame.t, list(frame.tracked)


def cenas_encadeadas(fps=10.0, folga_s=40.0):
    """Os onze cenários um depois do outro, ids disjuntos: grupos, vínculo
    fraco, re-ID por posição, AMBIGUA e acusação na mesma sessão longa."""
    inicio, deslocamento = 0.0, 0
    for cena in build_scenarios():
        ultimo = inicio
        for t, tracked in cena.frames(fps):
            ultimo = round(inicio + t, 9)
            yield ultimo, [replace(d, track_id=d.track_id + deslocamento) for d in tracked]
        inicio, deslocamento = round(ultimo + folga_s, 9), deslocamento + 1000


def pessoas_que_voltam(fps=10.0, folga_s=40.0, voltas=2):
    """Os cenários repetidos com os MESMOS ids de pessoa e bagagens novas: cada
    dono, acompanhante e estranho volta à cena depois de ficar ocioso."""
    inicio, volta_bag = 0.0, 0
    for _ in range(voltas):
        for cena in build_scenarios():
            ultimo = inicio
            for t, tracked in cena.frames(fps):
                ultimo = round(inicio + t, 9)
                yield (
                    ultimo,
                    [
                        d if d.cls == "person" else replace(d, track_id=d.track_id + volta_bag)
                        for d in tracked
                    ],
                )
            inicio, volta_bag = round(ultimo + folga_s, 9), volta_bag + 1000


def plano_sintetico():
    return GroundPlane(np.diag([0.01, 0.01, 1.0]))


def quadros_e_plano(cena):
    return {
        "sintetico": lambda: (list(sintetico(100 * 30)), plano_sintetico()),
        "cenarios": lambda: (list(cenas_encadeadas()), identity_plane()),
        "pessoas_que_voltam": lambda: (list(pessoas_que_voltam()), identity_plane()),
    }[cena]()


class ArquivoContado(TerminalBagArchive):
    """Arquivo terminal que conta quantas leituras acharam algo guardado."""

    def __init__(self, path):
        super().__init__(path)
        self.grupos_restaurados = 0
        self.observacoes_restauradas = 0
        self.janelas_restauradas = 0

    def idle_party_of(self, track_id):
        grupo = super().idle_party_of(track_id)
        self.grupos_restaurados += grupo is not None
        return grupo

    def idle_reid_window(self, track_id):
        janela = super().idle_reid_window(track_id)
        self.janelas_restauradas += janela is not None
        return janela

    def idle_observation(self, track_id):
        observacao = super().idle_observation(track_id)
        self.observacoes_restauradas += observacao is not None
        return observacao


def roda(quadros, plano, archive=None, **kwargs):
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


class SessoesLongas:
    """Cache por cena; leitores não devem alimentar as sessões devolvidas."""

    def __init__(self, diretorio: Path) -> None:
        self._diretorio = diretorio
        self._base = {}
        self._arquivada = {}

    def base(self, cena):
        if cena not in self._base:
            self._base[cena] = roda(*quadros_e_plano(cena))
        return self._base[cena]

    def arquivada(self, cena):
        if cena not in self._arquivada:
            archive = ArquivoContado(self._diretorio / f"{cena}.sqlite")
            self._arquivada[cena] = roda(*quadros_e_plano(cena), archive, alias_idle_s=JANELA_S)
        return self._arquivada[cena]


def identidade_viva(sessao, janela):
    s = sessao._s
    corte = s.t - s.config.pipeline.history_window_s
    tolerancia = s.config.party.max_gap_s + TIME_EPSILON_S
    return janela[-1].t >= corte or s.t - janela[-1].t <= tolerancia


def janelas_guardadas(sessao):
    """Ids das janelas de re-ID que estão no arquivo, não na RAM."""
    archive = sessao._s.registry._archive
    if archive is None:
        return set()
    with sqlite3.connect(archive.path) as conexao:
        return {int(t) for (t,) in conexao.execute("SELECT track_id FROM idle_reid")}


def identidades(sessao):
    """Toda identidade do religador, na RAM ou no arquivo."""
    return set(sessao._s.linker._windows) | janelas_guardadas(sessao)


def observavel(sessao):
    """Tudo que sai da sessão: eventos, fila, flags, grupos, identidades."""
    s = sessao._s
    # Toda identidade da sessão, não só as que têm grupo ou janela na RAM.
    pessoas = sorted(identidades(sessao) | set(s.flags.people()))
    return {
        "identidades": sorted(identidades(sessao)),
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
        "rejeitadas_no_portao": s.gate.rejected,
    }
