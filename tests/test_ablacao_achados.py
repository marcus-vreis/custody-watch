"""Os três achados da ablação por princípio (#159), travados por teste.

1. `sem_p1` sob ruído `forte` tem queda exatamente 0: o interruptor não tem o
   que desligar, porque nesse regime o vínculo fraco nunca se forma.
2. `sem_p3` depende da regra de palpite (tratado à parte).
3. `sem_p2` muda `new_track_between_occluded` (balde P3): a abstenção de P3
   nesse cenário só é alcançada pela pergunta de P2.

Explicação completa em `docs/ablacao-achados.md`.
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


@pytest.mark.parametrize("nome", VINCULO_FRACO)
def test_sob_ruido_forte_o_vinculo_fraco_nunca_se_forma_e_sem_p1_e_identica(nome):
    """Queda 0 em todas as seeds não é P1 sem efeito: é a variante igual ao sistema.

    `NO_P1` só troca o vínculo que `_maybe_weak_bond` concede. Sob `forte`, o
    cronômetro de `party.weak_bond_s` nunca completa, nada é concedido, e as
    duas sessões produzem o mesmo log de eventos quadro a quadro.
    """
    scn = CENARIOS[nome]
    ruido = benchmark.NOISE_LEVELS["forte"]
    for seed in SEEDS:
        cheio = _sessao(scn, 10.0, ruido, seed)
        sem_p1 = _sessao(scn, 10.0, ruido, seed, frozenset({Ablation.NO_P1}))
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
