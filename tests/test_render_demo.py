"""Demonstração visual (`scripts/render_demo.py`): o que se desenha é o que o sistema emitiu."""

import importlib.util
import sys
from pathlib import Path

import cv2
from PIL import Image, ImageSequence

from custody_watch.config import Config
from custody_watch.orchestrator import run_session
from custody_watch.scenario_baseline import run_baseline
from custody_watch.scenario_scoring import Category, system_emissions
from custody_watch.scenarios import build_scenarios, identity_plane

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "render_demo.py"
_spec = importlib.util.spec_from_file_location("render_demo_teste", SCRIPT)
demo_mod = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = demo_mod
_spec.loader.exec_module(demo_mod)

CONFIG = Config()
CENARIOS = {s.name: s for s in build_scenarios(CONFIG)}
CURTO = "owner_pulls_neighbour_closer"
"""O cenário mais curto (58 s): o sistema emite sinal de contato e a baseline acusa."""
RAPIDO = 30.0
"""Aceleração dos testes: poucos quadros desenhados, a sessão inteira roda igual."""
FPS = 10.0


def _referencia(seed):
    """Sessão e baseline rodadas à parte, sobre o fluxo de quadros do benchmark."""
    scn = CENARIOS[CURTO]
    nivel = "leve" if seed is not None else demo_mod.benchmark.CLEAN_LEVEL
    quadros = list(demo_mod.benchmark._frames(scn, FPS, seed, nivel))
    resultado = run_session(iter(quadros), identity_plane(), CONFIG)
    baseline = run_baseline(iter(quadros), identity_plane(), CONFIG)
    return resultado, baseline


def _confere(seed):
    demo = demo_mod.simulate(CENARIOS[CURTO], CONFIG, FPS, seed, RAPIDO)
    resultado, baseline = _referencia(seed)
    esperados = [e.to_dict() for e in resultado.events]

    assert esperados, "o cenário de teste precisa emitir eventos"
    assert [e.to_dict() for e in demo_mod.drawn_events(demo)] == esperados
    assert [e.to_dict() for e in demo.eventos] == esperados
    final = demo.estados[-1]
    assert final.sistema == system_emissions(resultado.flags, resultado.events)
    assert final.baseline == baseline
    assert any(e.category is Category.ACCUSATION for e in baseline)
    # Causalidade: cada quadro mostra só o que já tinha saído naquele instante.
    for estado in demo.estados:
        mostrados = [e.to_dict() for _, e in estado.eventos]
        assert mostrados == esperados[: len(mostrados)]
        assert all(t_emit <= estado.t and e.t_end <= estado.t for t_emit, e in estado.eventos)
        assert all(e.t <= estado.t for e in (*estado.sistema, *estado.baseline))


def test_eventos_e_alertas_desenhados_sao_os_emitidos_sem_ruido():
    _confere(None)


def test_eventos_e_alertas_desenhados_sao_os_emitidos_com_ruido():
    _confere(0)


def test_mesma_seed_gera_o_mesmo_gif(tmp_path):
    args = ["--scenario", CURTO, "--speed", str(RAPIDO), "--seed", "0"]
    a, b = tmp_path / "a.gif", tmp_path / "b.gif"

    assert demo_mod.main([*args, "--gif", str(a)]) == 0
    assert demo_mod.main([*args, "--gif", str(b)]) == 0

    assert a.read_bytes() == b.read_bytes()
    with Image.open(a) as gif:
        assert 800 <= gif.width <= 960
        duracao = sum(q.info["duration"] for q in ImageSequence.Iterator(gif))
    demo = demo_mod.simulate(CENARIOS[CURTO], CONFIG, FPS, 0, RAPIDO)
    assert duracao == sum(demo.duracoes_ms)


def test_cenario_padrao_cabe_no_alvo_e_mostra_o_contraste():
    """O GIF do README: até 12 s; a baseline acusa o acompanhante, o sistema não."""
    scn = CENARIOS[demo_mod.DEFAULT_SCENARIO]
    demo = demo_mod.simulate(scn, CONFIG)

    assert sum(demo.duracoes_ms) <= 12_000
    final = demo.estados[-1]
    acompanhante = scn.role("acompanhante")
    assert [(e.category, e.person) for e in final.baseline] == [(Category.ACCUSATION, acompanhante)]
    assert final.sistema == ()


def test_mp4_tem_os_quadros_e_as_pausas(tmp_path):
    demo = demo_mod.simulate(CENARIOS[CURTO], CONFIG, FPS, None, RAPIDO)
    imagens = demo_mod.render(demo)
    saida = tmp_path / "demo.mp4"

    codec = demo_mod.save_mp4(imagens, demo.duracoes_ms, saida)

    assert codec in ("avc1", "mp4v")
    video = cv2.VideoCapture(str(saida))
    esperado = sum(max(1, round(ms / demo_mod.FRAME_MS)) for ms in demo.duracoes_ms)
    assert int(video.get(cv2.CAP_PROP_FRAME_COUNT)) == esperado
    assert int(video.get(cv2.CAP_PROP_FRAME_WIDTH)) == demo_mod.WIDTH
    video.release()
