"""Baseline de dono por menor distância média: só muda a escolha do dono."""

import ast
from pathlib import Path

import pytest

from custody_watch import scenario_baseline_mean
from custody_watch.config import Config
from custody_watch.scenario_baseline import NaiveBaseline, run_baseline
from custody_watch.scenario_baseline_mean import (
    DEFAULT_WINDOW_S,
    SOURCE,
    MeanDistanceBaseline,
    run_mean_distance_baseline,
)
from custody_watch.scenario_scoring import Category
from custody_watch.scenarios import build_scenarios, identity_plane
from custody_watch.types import Observation, Point

CONFIG = Config()
CENARIOS = {s.name: s for s in build_scenarios(CONFIG)}
FPS = 10.0


def _obs(track: int, cls: str, x: float, t: float) -> Observation:
    return Observation(track_id=track, cls=cls, position=Point(x, 0.0), t=t)


def _roda(baseline, quadros):
    for t, observacoes in quadros:
        baseline.feed(t, [_obs(*o, t) for o in observacoes])
    return [(e.category, e.person, e.bag) for e in baseline.emissions]


def _quadros_vizinho_de_ultima_hora():
    """Pessoa 2 fica a 1 m da mala o tempo todo; a pessoa 1 só chega encostada no
    quadro em que a mala é dada como parada. Depois a pessoa 1 leva a mala."""
    quadros = []
    for k in range(5):  # t = 0 .. 2 s, passo de 0,5 s
        t = k * 0.5
        um = 0.4 if k == 4 else 2.9
        quadros.append((t, [(9, "suitcase", 0.0), (2, "person", 1.0), (1, "person", um)]))
    # a mala se move 1,2 m com a pessoa 1 ao lado; a pessoa 2 fica onde estava
    quadros.append((3.0, [(9, "suitcase", 1.2), (2, "person", 1.0), (1, "person", 1.1)]))
    return quadros


def test_dono_e_quem_tem_menor_distancia_media_e_nao_quem_chegou_por_ultimo():
    quadros = _quadros_vizinho_de_ultima_hora()

    media = _roda(MeanDistanceBaseline(CONFIG), quadros)
    ingenua = _roda(NaiveBaseline(CONFIG), quadros)

    # média: dono = 2, então quem leva a mala (1) é acusado
    assert media == [(Category.ACCUSATION, 1, 9)]
    # ingênua: dono = 1 (o mais perto no instante), então levar é trânsito
    assert ingenua == []


def test_acusacao_carrega_a_fonte_da_baseline_de_media():
    baseline = MeanDistanceBaseline(CONFIG)
    _roda(baseline, _quadros_vizinho_de_ultima_hora())

    assert {e.source for e in baseline.emissions} == {SOURCE} == {"baseline_dist_media"}
    assert NaiveBaseline.source != SOURCE


def _quadros_dono_que_se_afasta():
    """A pessoa 1 carrega a mala por 8 s (a 0,3 m) e a deixa em x = 9,6; a pessoa 2
    espera ali perto (1 m) desde t = 5. Quando a mala para (t = 10), a pessoa 1
    já está a 2 m."""
    quadros = []
    for k in range(21):  # t = 0 .. 10 s, passo de 0,5 s
        t = k * 0.5
        mala = min(t, 8.0) * 1.2
        um = mala - 0.3 if t < 8.0 else mala + 2.0
        pessoas = [(1, "person", um)]
        if t >= 5.0:
            pessoas.append((2, "person", 9.6 + 1.0))
        quadros.append((t, [(9, "suitcase", mala), *pessoas]))
    return quadros


def _dono(baseline, quadros) -> int | None:
    """Quem a baseline guarda como dono depois de repassar os quadros."""
    _roda(baseline, quadros)
    estados = baseline._bags
    return estados[9].owner


def test_janela_longa_prefere_quem_carregou_e_janela_curta_quem_esta_perto_agora():
    quadros = _quadros_dono_que_se_afasta()

    assert _dono(MeanDistanceBaseline(CONFIG, window_s=10.0), quadros) == 1
    assert _dono(MeanDistanceBaseline(CONFIG, window_s=2.0), quadros) == 2
    assert DEFAULT_WINDOW_S == 2.0  # a janela do artigo de origem
    assert _dono(MeanDistanceBaseline(CONFIG), quadros) == 2


def test_so_e_dono_quem_tem_media_dentro_do_raio_de_busca():
    longe = Config().pipeline.owner_search_radius_m + 1.0
    quadros = [(k * 0.5, [(9, "suitcase", 0.0), (1, "person", longe)]) for k in range(6)]

    assert _dono(MeanDistanceBaseline(CONFIG), quadros) is None


def test_empate_de_media_vai_para_o_menor_track_id():
    quadros = [
        (k * 0.5, [(9, "suitcase", 0.0), (7, "person", 1.0), (3, "person", -1.0)]) for k in range(6)
    ]

    assert _dono(MeanDistanceBaseline(CONFIG), quadros) == 3


def test_janela_invalida_e_recusada():
    with pytest.raises(ValueError):
        MeanDistanceBaseline(CONFIG, window_s=0.0)


@pytest.mark.parametrize("nome", ["stranger_takes", "owner_returns", "owner_leaves_weak_stays"])
def test_abandono_e_retirada_isolada_coincidem_com_a_baseline_ingenua(nome):
    """Com uma pessoa só junto da mala, as duas regras de dono escolhem o mesmo."""
    cena = CENARIOS[nome]
    plane = identity_plane()

    media = run_mean_distance_baseline(cena.frames(FPS), plane, CONFIG)
    ingenua = run_baseline(cena.frames(FPS), plane, CONFIG)

    assert [(e.category, e.person, e.bag, e.t) for e in media] == [
        (e.category, e.person, e.bag, e.t) for e in ingenua
    ]


def test_baseline_de_media_usa_so_posicoes_e_tempo():
    """Sem acesso a estado interno: o módulo não importa orchestrator, registro,
    grupos, vínculos nem flags."""
    arvore = ast.parse(Path(scenario_baseline_mean.__file__).read_text(encoding="utf-8"))
    importados = {
        n.module.split(".")[0] if n.level == 0 else n.module
        for n in ast.walk(arvore)
        if isinstance(n, ast.ImportFrom) and n.module
    }
    proibidos = {
        "orchestrator",
        "bag_registry",
        "party",
        "flags",
        "custody",
        "events",
        "reid",
        "alerts",
    }
    assert not importados & proibidos
    assert importados >= {"scenario_baseline", "config", "tracking", "types"}
