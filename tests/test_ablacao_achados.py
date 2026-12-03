"""Os três achados da ablação por princípio (#159), travados por teste.

1. `sem_p1` sob ruído `forte` tem queda exatamente 0: o interruptor não tem o
   que desligar, porque nesse regime o vínculo fraco nunca se forma.
2. `sem_p3` depende da regra de palpite: as variantes `sem_p3_*` fixam cada
   regra (ver `tests/test_ablation.py` e o resultado de 2026-12-03).
3. `sem_p2` muda `new_track_between_occluded` (balde P3): a abstenção de P3
   nesse cenário só é alcançada pela pergunta de P2.

Os números citados nos testes saem de `validation/cenarios-ablacao-2026-12-03.json`
(seeds 0 a 9, 11 cenários, fps 3/10/25; commit 2273923). Nesse arquivo as regras
por id (`sem_p3_menor_id`, `sem_p3_maior_id`) têm a mesma taxa por seed de
`sem_p3` em todas as 72 células; `sem_p3_no_raio` difere em 21, todas com ruído.
O desempate não muda nada: o que muda é palpitar sem ninguém no raio.
"""

import importlib.util
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from custody_watch.ablation import Ablation
from custody_watch.config import Config
from custody_watch.events import EventKind
from custody_watch.noise import degrade
from custody_watch.orchestrator import run_session
from custody_watch.scenario_scoring import score, system_emissions
from custody_watch.scenarios import build_scenarios, identity_plane

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_scenarios.py"
_spec = importlib.util.spec_from_file_location("benchmark_scenarios_achados", SCRIPT)
benchmark = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = benchmark
_spec.loader.exec_module(benchmark)

CONFIG = Config()
CENARIOS = {s.name: s for s in build_scenarios(CONFIG)}
SEEDS = range(10)
"""As seeds do resultado versionado (0 a 9)."""
VINCULO_FRACO = ("sit_beside_then_take", "owner_leaves_weak_stays")
"""Os cenários de P1 cuja resposta depende de o estranho virar vínculo fraco."""


def _sessao(scn, fps, ruido, seed, ablations=frozenset()):
    pessoa, bagagem = ruido
    quadros = degrade(scn.frames(fps), person=pessoa, bag=bagagem, seed=seed)
    return run_session(quadros, identity_plane(), CONFIG, ablations=ablations)


def _formou_vinculo_fraco(resultado) -> bool:
    return any(e.kind is EventKind.PARTY_JOINED_WEAK for e in resultado.events)


def _eventos(resultado):
    return [e.to_dict() for e in resultado.events]


# --- achado 1: sem_p1 sob ruído forte -----------------------------------------


@pytest.mark.parametrize("fps", [3.0, 10.0, 25.0])
@pytest.mark.parametrize("nome", VINCULO_FRACO)
def test_sob_ruido_forte_o_vinculo_fraco_nunca_se_forma_e_sem_p1_e_identica(nome, fps):
    """Queda 0 em todas as seeds não é P1 sem efeito: é a variante igual ao sistema.

    `NO_P1` só troca o vínculo que `_maybe_weak_bond` concede. Sob `forte`, o
    cronômetro de `party.weak_bond_s` nunca completa, nada é concedido, e as
    duas sessões produzem o mesmo log de eventos quadro a quadro.
    """
    scn = CENARIOS[nome]
    ruido = benchmark.NOISE_LEVELS["forte"]
    for seed in SEEDS:
        cheio = _sessao(scn, fps, ruido, seed)
        sem_p1 = _sessao(scn, fps, ruido, seed, frozenset({Ablation.NO_P1}))
        assert not _formou_vinculo_fraco(cheio), seed
        assert _eventos(sem_p1) == _eventos(cheio), seed


@pytest.mark.parametrize("nome", VINCULO_FRACO)
def test_controle_sob_ruido_leve_o_vinculo_se_forma_e_sem_p1_muda_o_log(nome):
    """Controle positivo: o mesmo teste não é vazio. Com ruído leve o vínculo se
    forma em toda seed e a variante diverge do sistema."""
    scn = CENARIOS[nome]
    ruido = benchmark.NOISE_LEVELS["leve"]
    for seed in SEEDS:
        cheio = _sessao(scn, 10.0, ruido, seed)
        sem_p1 = _sessao(scn, 10.0, ruido, seed, frozenset({Ablation.NO_P1}))
        assert _formou_vinculo_fraco(cheio), seed
        assert _eventos(sem_p1) != _eventos(cheio), seed


def test_o_tremor_de_posicao_sozinho_impede_o_vinculo_e_as_falhas_sozinhas_nao():
    """Qual eixo do ruído forte zera o vínculo, separando os dois.

    O estranho senta a 0,8 x `party.proximity_m` do dono (folga de 0,4 m com o
    padrão); com sigma 0,30 por pessoa e por eixo, algum quadro passa de
    `proximity_m` antes dos 60 s e o cronômetro recomeça. Só as falhas (rajada
    de 8 quadros) não bastam a 25 fps: a rajada dura 0,32 s, abaixo de
    `party.max_gap_s`.
    """
    pessoa, bagagem = benchmark.NOISE_LEVELS["forte"]
    so_tremor = (replace(pessoa, drop_rate=0.0), replace(bagagem, drop_rate=0.0))
    so_falha = (replace(pessoa, position_sigma_px=0.0), replace(bagagem, position_sigma_px=0.0))
    scn = CENARIOS["sit_beside_then_take"]

    com_tremor = [_formou_vinculo_fraco(_sessao(scn, 25.0, so_tremor, s)) for s in SEEDS]
    com_falha = [_formou_vinculo_fraco(_sessao(scn, 25.0, so_falha, s)) for s in SEEDS]

    assert not any(com_tremor)
    assert all(com_falha)


# --- achado 2: o palpite de sem_p3 é uma escolha ------------------------------

PALPITES_P3 = (
    Ablation.NO_P3,
    Ablation.NO_P3_LOWEST_ID,
    Ablation.NO_P3_HIGHEST_ID,
    Ablation.NO_P3_WITHIN_RADIUS,
)


def test_as_variantes_de_p3_sao_todas_do_principio_p3_e_so_uma_por_vez():
    assert {Ablation.principle(a) for a in PALPITES_P3} == {"P3"}
    assert Ablation.principle(Ablation.NO_P1) == "P1"
    assert Ablation.principle(Ablation.NO_P2) == "P2"
    with pytest.raises(ValueError, match="palpite"):
        run_session(
            CENARIOS["owner_returns"].frames(3.0),
            identity_plane(),
            CONFIG,
            ablations=frozenset({Ablation.NO_P3, Ablation.NO_P3_HIGHEST_ID}),
        )


def _religada(ablation) -> int:
    """Bagagem que o track novo do meio passa a ser, sob o palpite dado."""
    scn = CENARIOS["new_track_between_occluded"]
    r = run_session(scn.frames(10.0), identity_plane(), CONFIG, ablations=frozenset({ablation}))
    (religacao,) = [e for e in r.events if e.kind is EventKind.TRACK_RELINKED]
    assert religacao.evidence["from_track"] == 120
    return religacao.bag


def test_cada_regra_de_palpite_escolhe_a_ancora_como_declarado():
    """O meio fica à mesma distância das duas âncoras na geometria; em ponto
    flutuante a de 102 sai 1e-16 m mais perto, e é isso que decide a regra
    `proxima` (a de 2026-12-02). As regras por id escolhem sem depender disso."""
    assert _religada(Ablation.NO_P3) == 102
    assert _religada(Ablation.NO_P3_WITHIN_RADIUS) == 102
    assert _religada(Ablation.NO_P3_LOWEST_ID) == 101
    assert _religada(Ablation.NO_P3_HIGHEST_ID) == 102


def _timeout_com_dois_candidatos(ablation):
    """Sessão com uma bagagem órfã ocluída além do prazo, com dois candidatos."""
    from custody_watch.orchestrator import LiveSession
    from custody_watch.types import Bag, Point

    sessao = LiveSession(identity_plane(), CONFIG, ablations=frozenset({ablation}))
    interna = sessao._s
    interna.t = CONFIG.custody.max_occlusion_s + 1.0
    bag = Bag(bag_id=900, anchor=Point(0.0, 0.0))
    bag.occluded_since = 0.0
    bag.occlusion_candidates = {3, 7}
    interna.resolve_occlusion_timeout(bag)
    (retirada,) = [e for e in interna.events if e.kind is EventKind.BAG_REMOVED_BY_STRANGER]
    return retirada.subject


def _mala_anda_sozinha(fps: float = 10.0):
    """Dono larga a mala aos 4 s e sai de quadro aos 14 s; aos 40 s a mala anda
    sozinha 10 m. A única pessoa em cena fica parada a 6 m da âncora, fora de
    `owner_search_radius_m` (3 m) o tempo todo. Plano de 1 px = 1 cm."""
    import numpy as np

    from custody_watch.ground_plane import GroundPlane
    from custody_watch.tracking import TrackedDetection

    plano = GroundPlane(np.diag([0.01, 0.01, 1.0]))

    def caixa(x, y, altura):
        return (x * 100 - altura / 4, y * 100 - altura, x * 100 + altura / 4, y * 100)

    def quadros():
        for i in range(int(60 * fps)):
            t = i / fps
            det = [TrackedDetection(2, "person", caixa(10.0, 16.0, 170))]
            if t < 14.0:
                dono = 6.0 + t if t < 4.0 else (10.0 if t < 6.0 else 10.0 - (t - 6.0) * 1.5)
                det.append(TrackedDetection(1, "person", caixa(dono, 11.0, 170)))
            mala = 6.0 + t if t < 4.0 else (10.0 if t < 40.0 else min(t - 30.0, 20.0))
            det.append(TrackedDetection(900, "suitcase", caixa(mala, 10.0, 55)))
            yield t, det

    return quadros(), plano


def test_sem_ninguem_no_raio_so_no_raio_mantem_a_abstencao():
    """`sem_p3` acusa quem estiver mais perto, mesmo a 6 m; o sistema e
    `sem_p3_no_raio` não têm candidato e marcam AMBIGUA."""

    def desfecho(ablations):
        quadros, plano = _mala_anda_sozinha()
        r = run_session(quadros, plano, CONFIG, ablations=ablations)
        estranho = [e.subject for e in r.events if e.kind is EventKind.BAG_REMOVED_BY_STRANGER]
        ambigua = [e for e in r.events if e.kind is EventKind.BAG_AMBIGUOUS]
        return estranho, len(ambigua)

    assert desfecho(frozenset()) == ([], 1)
    assert desfecho(frozenset({Ablation.NO_P3_WITHIN_RADIUS})) == ([], 1)
    assert desfecho(frozenset({Ablation.NO_P3})) == ([2], 0)
    assert desfecho(frozenset({Ablation.NO_P3_LOWEST_ID})) == ([2], 0)


def test_no_timeout_de_oclusao_o_palpite_segue_a_regra():
    assert _timeout_com_dois_candidatos(Ablation.NO_P3) == 3
    assert _timeout_com_dois_candidatos(Ablation.NO_P3_WITHIN_RADIUS) == 3
    assert _timeout_com_dois_candidatos(Ablation.NO_P3_LOWEST_ID) == 3
    assert _timeout_com_dois_candidatos(Ablation.NO_P3_HIGHEST_ID) == 7


# --- achado 3: sem_p2 muda um cenário do balde P3 -----------------------------


def _ambiguas_por_readocao(resultado) -> set[int]:
    """Bagagens marcadas AMBIGUA por `mark_ambiguous_candidates`, a origem que
    leva `radius_m` na evidência (readoção de track sobre âncora ocluída)."""
    return {
        e.bag
        for e in resultado.events
        if e.kind is EventKind.BAG_AMBIGUOUS and "radius_m" in e.evidence
    }


@pytest.mark.parametrize("fps", [3.0, 10.0, 25.0])
def test_sem_p2_tira_a_pergunta_cuja_resposta_e_a_abstencao_de_p3(fps):
    """Acoplamento real, não erro de classificação.

    No sistema, o track novo do meio pergunta "de qual âncora ocluída você é?"
    (P2, `adopt_occluded`); há duas no raio, e a resposta é AMBIGUA (P3). Sem
    P2 a pergunta não é feita: o track vira bagagem nova, as duas malas vão ao
    timeout de oclusão com um candidato só, o funcionário, e ele é acusado.
    """
    scn = CENARIOS["new_track_between_occluded"]
    assert scn.invariant == "P3"
    funcionario, malas, meio = 5, {101, 102}, 120

    cheio = run_session(scn.frames(fps), identity_plane(), CONFIG)
    sem_p2 = run_session(
        scn.frames(fps), identity_plane(), CONFIG, ablations=frozenset({Ablation.NO_P2})
    )

    assert _ambiguas_por_readocao(cheio) == malas
    assert score(scn.expected, system_emissions(cheio.flags, cheio.events)).verdict.value == (
        "mudo_correto"
    )

    assert _ambiguas_por_readocao(sem_p2) == set()
    assert not any(e.kind is EventKind.BAG_AMBIGUOUS for e in sem_p2.events)
    assert any(e.kind is EventKind.BAG_APPEARED and e.bag == meio for e in sem_p2.events)
    retiradas = [e for e in sem_p2.events if e.kind is EventKind.BAG_REMOVED_BY_STRANGER]
    assert {e.bag for e in retiradas} == malas
    assert {e.evidence["carrier"] for e in retiradas} == {funcionario}
    emissoes = system_emissions(sem_p2.flags, sem_p2.events)
    assert score(scn.expected, emissoes).verdict.value == "acusacao_indevida"


def test_sem_a_ambiguidade_da_readocao_o_timeout_teria_um_candidato_so():
    """O timeout que acusa sem P2 é o mesmo do sistema, com um candidato: P3 no
    timeout só cala com vários. Por isso a abstenção do cenário depende de a
    readoção (P2) marcar as duas malas antes."""
    scn = CENARIOS["new_track_between_occluded"]
    sem_p2 = run_session(
        scn.frames(10.0), identity_plane(), CONFIG, ablations=frozenset({Ablation.NO_P2})
    )
    ocluidas = [e for e in sem_p2.events if e.kind is EventKind.BAG_REMOVED_BY_STRANGER]
    assert ocluidas
    for e in ocluidas:
        # sem âncora movida: a retirada saiu do timeout de oclusão, não de carry_away
        assert e.t_start >= dict(scn.marks)["oclusao"] + CONFIG.custody.max_occlusion_s
