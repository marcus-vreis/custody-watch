"""Ablação por princípio (issue #132): só no benchmark, uma regra por vez."""

import ast
import inspect
import json
from pathlib import Path

import pytest

from custody_watch.ablation import Ablation
from custody_watch.config import Config, load_config
from custody_watch.noise import NoiseModel, degrade
from custody_watch.orchestrator import LiveSession, run_session
from custody_watch.party import PartyManager
from custody_watch.scenario_scoring import Verdict, score, system_emissions
from custody_watch.scenarios import build_scenarios, identity_plane
from custody_watch.types import Bond

ROOT = Path(__file__).resolve().parents[1]
RESULTADO_158 = ROOT / "validation" / "cenarios-baseline-dist-media-2026-12-01.json"
FPS = (3.0, 10.0, 25.0)
CONFIG = Config()
CENARIOS = build_scenarios(CONFIG)
CORRETOS = {Verdict.CORRECT.value, Verdict.SILENT_CORRECT.value}


def _veredito(scn, fps, ablations=frozenset()):
    r = run_session(scn.frames(fps), identity_plane(), CONFIG, ablations=ablations)
    return score(scn.expected, system_emissions(r.flags, r.events)).verdict.value


def _assinatura(r):
    eventos = [(e.kind, e.t_start, e.t_end, e.subject, e.bag, e.party) for e in r.events]
    flags = [(p, f) for p in r.flags.people() for f in r.flags.for_person(p)]
    return eventos, flags, r.frames


def test_sem_ablacao_reproduz_o_sistema_completo_em_todos_os_cenarios():
    ruido = NoiseModel(drop_rate=0.10, drop_burst_frames=8, position_sigma_px=0.30)
    for scn in CENARIOS:
        for fps in (3.0, 10.0):
            for seed in (None, 3):

                def frames(scn=scn, fps=fps, seed=seed):
                    clean = scn.frames(fps)
                    if seed is None:
                        return clean
                    return degrade(clean, person=ruido, bag=ruido, seed=seed)

                padrao = run_session(frames(), identity_plane(), CONFIG)
                vazio = run_session(frames(), identity_plane(), CONFIG, ablations=frozenset())
                assert _assinatura(vazio) == _assinatura(padrao), (scn.name, fps, seed)


def test_sistema_completo_reproduz_o_resultado_publicado_no_158():
    publicado = json.loads(RESULTADO_158.read_text(encoding="utf-8"))
    esperado = publicado["agregados"]["limpo"]["total"]["sistema"]["corretas"]

    corretas = sum(_veredito(s, fps) in CORRETOS for s in CENARIOS for fps in FPS)

    assert corretas == esperado == 33


# Cenários cujo veredito muda ao desligar cada princípio (sem ruído, 3 fps),
# medido ao escrever esta issue; qualquer outro cenário tem de ficar igual.
MUDAM = {
    Ablation.NO_P1: {
        "sit_beside_then_take": "perdeu",
        "owner_leaves_weak_stays": "perdeu",
    },
    Ablation.NO_P2: {
        "twin_bags_swapped_ids": "acusacao_indevida",
        "new_track_between_occluded": "acusacao_indevida",
    },
    Ablation.NO_P3: {
        "new_track_between_occluded": "acusacao_indevida",
    },
    # Sem ruído as quatro regras de palpite de P3 mudam o mesmo cenário, do mesmo
    # jeito (medido no achado 2, docs/ablacao-achados.md).
    Ablation.NO_P3_LOWEST_ID: {
        "new_track_between_occluded": "acusacao_indevida",
    },
    Ablation.NO_P3_HIGHEST_ID: {
        "new_track_between_occluded": "acusacao_indevida",
    },
    Ablation.NO_P3_WITHIN_RADIUS: {
        "new_track_between_occluded": "acusacao_indevida",
    },
}


@pytest.mark.parametrize("ablation", list(Ablation))
def test_cada_variante_muda_so_os_cenarios_esperados(ablation):
    mudou = {}
    for scn in CENARIOS:
        cheio = _veredito(scn, 3.0)
        desligado = _veredito(scn, 3.0, frozenset({ablation}))
        if desligado != cheio:
            mudou[scn.name] = desligado
    assert mudou == MUDAM[ablation]


def test_join_weak_so_concede_vinculo_forte_quando_pedido():
    gerente = PartyManager()
    grupo = gerente.form_on_arrival([1]).party_id
    assert gerente.join_weak(grupo, 2)
    assert gerente.join_weak(grupo, 3, bond=Bond.STRONG)
    assert not gerente.owns(grupo, 2)
    assert gerente.owns(grupo, 3)


# --- a ablação não é alcançável em produção ---------------------------------


def test_config_nao_tem_campo_nem_secao_de_ablacao(tmp_path):
    for secao in vars(CONFIG):
        assert "ablat" not in secao.lower() and "ablac" not in secao.lower()
        interno = getattr(CONFIG, secao)
        for campo in getattr(interno, "__dataclass_fields__", {}):
            assert "ablat" not in campo.lower() and "ablac" not in campo.lower()

    for chave in ("ablation", "ablations", "ablacao"):
        arquivo = tmp_path / f"{chave}.json"
        arquivo.write_text(json.dumps({chave: {"sem_p1": True}}), encoding="utf-8")
        with pytest.raises(ValueError):
            load_config(arquivo)
    arquivo = tmp_path / "campo.json"
    arquivo.write_text(json.dumps({"party": {"ablations": 1}}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(arquivo)


def test_configs_do_repositorio_nao_mencionam_ablacao():
    for arquivo in (ROOT / "config").glob("*.json"):
        texto = arquivo.read_text(encoding="utf-8").lower()
        assert "ablat" not in texto and "ablac" not in texto, arquivo.name


def test_so_o_orquestrador_usa_a_ablacao_em_producao():
    """Nenhum outro módulo de src (servidor, `watch`, CLIs) importa nem passa `ablations`."""
    permitidos = {"ablation.py", "orchestrator.py"}
    achados = []
    for arquivo in (ROOT / "src").rglob("*.py"):
        if arquivo.name in permitidos:
            continue
        for no in ast.walk(ast.parse(arquivo.read_text(encoding="utf-8"))):
            if isinstance(no, ast.ImportFrom) and (
                "ablation" in (no.module or "") or any(a.name == "ablation" for a in no.names)
            ):
                achados.append(arquivo.name)
            if isinstance(no, ast.Import) and any("ablation" in a.name for a in no.names):
                achados.append(arquivo.name)
            if isinstance(no, ast.keyword) and no.arg == "ablations":
                achados.append(arquivo.name)
    assert achados == []


def test_o_padrao_de_producao_e_vazio():
    for alvo in (LiveSession.__init__, run_session):
        assert inspect.signature(alvo).parameters["ablations"].default == frozenset()
