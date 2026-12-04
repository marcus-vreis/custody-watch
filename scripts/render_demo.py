#!/usr/bin/env python3
"""Demonstração visual de um cenário sintético do benchmark, quadro a quadro.

Roda um cenário de `custody_watch.scenarios` -- os mesmos de
`scripts/benchmark_scenarios.py`, com o mesmo fluxo de quadros (`_frames`:
limpo, ou ruído `leve` com `--seed`) -- numa `LiveSession` e na baseline
ingênua (`NaiveBaseline`), e desenha a cada quadro uma vista de cima com o que
as duas sabem NAQUELE quadro: posições observadas, estado de cada bagagem,
vínculo forte ou fraco de cada pessoa com o grupo dono, o raio de busca de
dono, os eventos e os alertas já emitidos. Nada é animado à mão: se o sistema
não emitiu, a tela não mostra.

**Alcance**: posições sintéticas por construção, no plano identidade. Não
demonstra detector, rastreador nem desempenho em vídeo real. Os rótulos de
papel ("owner", "companion") vêm do roteiro do cenário, não do sistema.

Texto da imagem em inglês, porque o README é em inglês.

    .venv\\Scripts\\python.exe scripts/render_demo.py --gif assets/demo/companion_takes.gif
    .venv\\Scripts\\python.exe scripts/render_demo.py --scenario stranger_takes \\
        --gif outputs/s.gif --mp4 outputs/s.mp4
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType

from PIL import Image, ImageDraw, ImageFont

from custody_watch.config import Config
from custody_watch.events import Event, EventKind
from custody_watch.orchestrator import LiveSession
from custody_watch.scenario_baseline import NaiveBaseline
from custody_watch.scenario_scoring import Category, Emission, system_emissions
from custody_watch.scenarios import Scenario, build_scenarios, identity_plane
from custody_watch.tracking import TrackedDetection, to_observations
from custody_watch.types import BAG_CLASSES, TERMINAL_BAG_STATES, Bag, BagState, Bond, FlagLevel


def _load_benchmark() -> ModuleType:
    """O script do benchmark, para usar o MESMO gerador de quadros (`_frames`)."""
    path = Path(__file__).resolve().with_name("benchmark_scenarios.py")
    spec = importlib.util.spec_from_file_location("benchmark_scenarios_demo", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


benchmark = _load_benchmark()

DEFAULT_SCENARIO = "companion_takes"
"""P1: a baseline ingênua e a de distância média acusam o acompanhante, o
sistema fica calado (validation/cenarios-baseline-dist-media-2026-12-01.json,
`agregados.limpo`; reproduzido sem ruído a 3, 10 e 25 fps)."""
DEFAULT_FPS = 10.0
"""Taxa da sessão: uma das do benchmark (`DEFAULT_FPS` de lá)."""
NOISE_LEVEL = "leve"
"""Nível de ruído do benchmark aplicado com `--seed`; sem seed, quadros limpos."""
DEFAULT_SPEED = 10.0
"""Segundos de cena por segundo de animação."""
FRAME_MS = 60
HOLD_MS = 1200
"""Pausa no quadro em que sai um alerta, uma retirada ou uma abstenção."""
END_HOLD_MS = 2000

WIDTH = 880
HEADER_H = 84
MAP_H = 440
LEGEND_H = 44
PANEL_H = 206
MAP_TOP = HEADER_H
HEIGHT = HEADER_H + MAP_H + LEGEND_H + PANEL_H
PAD = 20
MAP_MARGIN = 24
SS = 2
"""Supersampling: desenha em 2x e reduz, para bordas suaves."""
PERSON_R = 11 * SS
BAG_R = 10 * SS
EVENT_LINES = 3
"""Linhas do registro de eventos no painel: as mais recentes."""
HIGHLIGHT_S = 1.0
"""Segundos de animação em que um alerta novo fica realçado."""
RAMP_STEPS = 6

BG = (250, 250, 247)
MAP_BG = (255, 255, 255)
GRID = (236, 236, 232)
INK = (33, 37, 41)
MUTED = (110, 116, 124)
PERSON = (88, 99, 115)
STRONG = (0, 128, 117)
WEAK = (214, 116, 0)
ALERT = (200, 30, 45)
AMBIGUOUS = (118, 70, 175)
PENDING = (160, 164, 170)
HIGHLIGHT = (255, 243, 205)

BAG_COLORS = {
    BagState.NOVA: INK,
    BagState.ACOMPANHADA: STRONG,
    BagState.DESACOMPANHADA: WEAK,
    BagState.AMBIGUA: AMBIGUOUS,
    BagState.RETIRADA_DONO: STRONG,
    BagState.RETIRADA_ESTRANHO: ALERT,
}
BAG_STATE_TEXT = {
    BagState.NOVA: "new",
    BagState.ACOMPANHADA: "attended",
    BagState.DESACOMPANHADA: "unattended",
    BagState.AMBIGUA: "AMBIGUOUS",
    BagState.RETIRADA_DONO: "taken by owner group",
    BagState.RETIRADA_ESTRANHO: "taken by non-owner",
}

TITLES = {
    "owner_returns": "The owner leaves the bag past the unattended limit, returns and takes it.",
    "companion_takes": "A companion who arrived with the owner takes the bag.",
    "stranger_takes": "The owner leaves; later a stranger takes the bag.",
    "sit_beside_then_take": "A stranger sits by the owner until a weak bond forms, then takes it.",
    "owner_leaves_weak_stays": "The owner leaves; only a weakly bonded stranger stays by the bag.",
    "twin_bags_new_ids": "Two identical bags are hidden and return with new track ids.",
    "twin_bags_swapped_ids": "Two identical bags are hidden and return with swapped track ids.",
    "new_track_between_occluded": "Two bags are hidden; one box comes back between them.",
    "owner_pulls_neighbour_closer": "In a queue, the owner pulls the bag; the neighbour is closer.",
    "passerby_no_luggage": "A passer-by without luggage walks past three bags.",
    "detection_gap_near_bag": "A person near someone else's bag drops out of detection, returns.",
}
ROLES = {
    "dono": "owner",
    "acompanhante": "companion",
    "estranho": "stranger",
    "vizinho": "neighbour",
    "passante": "passer-by",
    "funcionario": "staff",
    "pessoa": "person",
    "bagagem": "bag",
    "novo_track": "new track",
    "track_do_meio": "middle track",
}


def role_label(role: str) -> str:
    """Papel do roteiro em inglês: `dono_a` -> `owner A`, `bagagem_2` -> `bag 2`."""
    if role in ROLES:
        return ROLES[role]
    for pt, en in sorted(ROLES.items(), key=lambda kv: -len(kv[0])):
        if role.startswith(pt + "_"):
            rest = role[len(pt) + 1 :]
            if rest.startswith("a_novo_track") or rest.startswith("b_novo_track"):
                return f"{en} {rest[0].upper()}, new track"
            return f"{en} {rest.upper() if len(rest) == 1 else rest}"
    return role


def event_text(event: Event) -> str:
    """Uma linha curta por evento, em inglês, só com o que o evento carrega."""
    bag, who, party = event.bag, event.subject, event.party
    kind = event.kind
    texts = {
        EventKind.BAG_APPEARED: f"bag {bag} at rest: anchored",
        EventKind.BAG_OWNED: f"bag {bag} owned by group {party}",
        EventKind.BAG_UNATTENDED: f"bag {bag} unattended",
        EventKind.BAG_REATTENDED: f"bag {bag} attended again",
        EventKind.BAG_OCCLUDED: f"bag {bag} hidden {event.duration_s:.1f} s",
        EventKind.BAG_REMOVED_BY_OWNER: f"bag {bag} taken by its owner group",
        EventKind.BAG_REMOVED_BY_STRANGER: f"bag {bag} taken by #{who}, not in owner group",
        EventKind.PARTY_FORMED: f"group {party} formed",
        EventKind.PARTY_JOINED_STRONG: f"#{who} joins group {party} (strong bond)",
        EventKind.PARTY_JOINED_WEAK: f"#{who} joins group {party} (weak bond)",
        EventKind.TRACK_RELINKED: f"bag {bag}: track relinked by position",
    }
    if kind is EventKind.BAG_AMBIGUOUS:
        return f"bag {bag} marked AMBIGUOUS: no accusation"
    return texts.get(kind, f"{kind.value} bag {bag}")


def emission_text(emission: Emission, compact: bool = False) -> str:
    """Um alerta em inglês; `compact` quando há mais de um na mesma linha."""
    who, bag = emission.person, emission.bag
    if emission.category is Category.ACCUSATION:
        return f"accuses #{who} (bag {bag})" if compact else f"accuses #{who} of taking bag {bag}"
    if emission.category is Category.PERSON_SIGNAL:
        return f"contact #{who} (bag {bag})" if compact else f"contact signal: #{who} at bag {bag}"
    return f"bag {bag} unattended"


def alerts_text(emissoes: Sequence[Emission]) -> str:
    if not emissoes:
        return "no alert"
    compact = len(emissoes) > 1
    return "; ".join(emission_text(e, compact) for e in emissoes)


KEY_EVENTS = frozenset(
    {
        EventKind.BAG_AMBIGUOUS,
        EventKind.BAG_REMOVED_BY_OWNER,
        EventKind.BAG_REMOVED_BY_STRANGER,
        EventKind.BAG_UNATTENDED,
    }
)


# --- simulação --------------------------------------------------------------


@dataclass(frozen=True)
class Pessoa:
    track: int
    canon: int
    """Id canônico na sessão (`LiveSession.canonical_person`)."""
    x: float
    y: float
    bond: Bond | None
    """Vínculo com o grupo dono de alguma bagagem em custódia, se houver."""
    level: FlagLevel | None


@dataclass(frozen=True)
class Mala:
    track: int | None
    """Track visto neste quadro; `None` se a bagagem registrada não foi vista."""
    bag_id: int | None
    """`None`: o sistema ainda não registrou a bagagem (não parou)."""
    x: float
    y: float
    state: BagState | None
    anchor: tuple[float, float] | None
    hidden_s: float | None
    """Segundos sem ser vista desde que a oclusão foi aberta, se aberta."""
    owner_members: tuple[tuple[int, Bond], ...]


@dataclass(frozen=True)
class Estado:
    """O que o sistema e a baseline sabem ao fim de um quadro da sessão."""

    t: float
    pessoas: tuple[Pessoa, ...]
    malas: tuple[Mala, ...]
    eventos: tuple[tuple[float, Event], ...]
    """Cada evento do log com o instante do quadro em que entrou nele."""
    sistema: tuple[Emission, ...]
    baseline: tuple[Emission, ...]


@dataclass
class Demo:
    scenario: Scenario
    config: Config
    speed: float
    estados: list[Estado]
    """Os estados desenhados, um por quadro da animação."""
    duracoes_ms: list[int]
    eventos: list[Event] = field(default_factory=list)
    """O log completo da sessão, na ordem de emissão."""


def scenario_frames(
    scn: Scenario, fps: float, seed: int | None
) -> list[tuple[float, list[TrackedDetection]]]:
    """O fluxo de quadros do benchmark: limpo, ou ruído `leve` com `seed`."""
    level = NOISE_LEVEL if seed is not None else benchmark.CLEAN_LEVEL
    return list(benchmark._frames(scn, fps, seed, level))


def _internal(sessao: LiveSession):
    """Estado interno da sessão, só para LEITURA: grupos e registro de bagagem.

    `LiveSession` expõe dono e grupo por track, mas não a força do vínculo de
    cada membro nem bagagens fora de custódia aberta (AMBIGUA, retiradas), que
    é justamente o que a demonstração precisa mostrar.
    """
    return sessao._s


def _mala(s, bag: Bag, track: int | None, pos: tuple[float, float], t: float) -> Mala:
    members: tuple[tuple[int, Bond], ...] = ()
    party = s.parties.get(bag.owner_party) if bag.owner_party is not None else None
    if party is not None and bag.state not in TERMINAL_BAG_STATES:
        members = tuple(sorted(party.members.items()))
    hidden = None
    if bag.occluded_since is not None and track is None:
        hidden = min(t - bag.occluded_since, s.config.custody.max_occlusion_s)
    anchor = (bag.anchor.x, bag.anchor.y)
    return Mala(track, bag.bag_id, *pos, bag.state, anchor, hidden, members)


def _snapshot_bags(
    sessao: LiveSession, observed: dict[int, tuple[float, float]], t: float
) -> tuple[Mala, ...]:
    """Bagagens vistas no quadro, mais as registradas que não foram vistas."""
    s = _internal(sessao)
    malas: list[Mala] = []
    drawn: set[int] = set()
    for track, pos in sorted(observed.items()):
        bag = sessao.bag_for_track(track)
        if bag is None:
            malas.append(Mala(track, None, *pos, None, None, None, ()))
            continue
        drawn.add(bag.bag_id)
        malas.append(_mala(s, bag, track, pos, t))
    for bag in s.registry.all():
        if bag.bag_id not in drawn and bag.state not in TERMINAL_BAG_STATES:
            malas.append(_mala(s, bag, None, (bag.anchor.x, bag.anchor.y), t))
    return tuple(malas)


def _bond_of(canon: int, malas: Sequence[Mala]) -> Bond | None:
    bonds = {dict(m.owner_members).get(canon) for m in malas}
    if Bond.STRONG in bonds:
        return Bond.STRONG
    return Bond.WEAK if Bond.WEAK in bonds else None


def _snapshot(sessao: LiveSession, naive: NaiveBaseline, observations, t, eventos) -> Estado:
    bags_seen = {
        o.track_id: (o.position.x, o.position.y) for o in observations if o.cls in BAG_CLASSES
    }
    malas = _snapshot_bags(sessao, bags_seen, t)
    pessoas = []
    for o in sorted(observations, key=lambda o: o.track_id):
        if o.cls in BAG_CLASSES:
            continue
        canon = sessao.canonical_person(o.track_id)
        level = sessao.person_level(o.track_id)
        pessoas.append(
            Pessoa(o.track_id, canon, o.position.x, o.position.y, _bond_of(canon, malas), level)
        )
    sistema = system_emissions(sessao.result().flags, sessao.events)
    return Estado(t, tuple(pessoas), malas, tuple(eventos), sistema, naive.emissions)


def _is_key(estado: Estado, anterior: Estado | None) -> bool:
    """Saiu alerta, retirada ou abstenção desde o quadro desenhado anterior?"""
    antes = (0, 0, 0) if anterior is None else _counts(anterior)
    eventos = estado.eventos[antes[0] :]
    if any(e.kind in KEY_EVENTS for _, e in eventos):
        return True
    return len(estado.sistema) > antes[1] or len(estado.baseline) > antes[2]


def _counts(estado: Estado) -> tuple[int, int, int]:
    return len(estado.eventos), len(estado.sistema), len(estado.baseline)


def simulate(
    scn: Scenario,
    config: Config,
    fps: float = DEFAULT_FPS,
    seed: int | None = None,
    speed: float = DEFAULT_SPEED,
) -> Demo:
    """Alimenta sessão e baseline quadro a quadro e guarda os estados a desenhar.

    Um quadro da animação a cada `speed * FRAME_MS` de cena; eventos e
    alertas que saem entre dois quadros desenhados aparecem no seguinte. O
    último quadro da sessão é sempre desenhado.
    """
    plane = identity_plane()
    sessao = LiveSession(plane, config)
    naive = NaiveBaseline(config)
    step = speed * FRAME_MS / 1000.0
    eventos: list[tuple[float, Event]] = []
    demo = Demo(scn, config, speed, [], [])
    frames = scenario_frames(scn, fps, seed)
    for i, (t, tracked) in enumerate(frames):
        sessao.feed(t, tracked)
        observations = to_observations(tracked, plane, t)
        naive.feed(t, observations)
        eventos += [(t, e) for e in list(sessao.events)[len(eventos) :]]
        last = i == len(frames) - 1
        if not last and t + 1e-9 < len(demo.estados) * step:
            continue
        estado = _snapshot(sessao, naive, observations, t, eventos)
        key = _is_key(estado, demo.estados[-1] if demo.estados else None)
        demo.estados.append(estado)
        demo.duracoes_ms.append(END_HOLD_MS if last else HOLD_MS if key else FRAME_MS)
    demo.eventos = [e for _, e in eventos]
    return demo


# --- desenho -----------------------------------------------------------------


def _font(size: int) -> ImageFont.FreeTypeFont:
    """A fonte embutida no Pillow: a mesma em qualquer máquina."""
    return ImageFont.load_default(size=size * SS)


@dataclass(frozen=True)
class Fontes:
    title: ImageFont.FreeTypeFont
    body: ImageFont.FreeTypeFont
    small: ImageFont.FreeTypeFont


@dataclass(frozen=True)
class Vista:
    """Metros -> pixels da área do mapa (já em supersampling); +y para cima."""

    x0: float
    y1: float
    scale: float
    left: float
    top: float

    def px(self, x: float, y: float) -> tuple[float, float]:
        return (self.left + (x - self.x0) * self.scale, self.top + (self.y1 - y) * self.scale)


def make_view(demo: Demo, radius: float) -> Vista:
    """Enquadra as âncoras com o raio de busca em volta, na proporção do mapa.

    É a região onde a custódia acontece; quem entra ou sai de cena aparece
    na borda, como numa câmera. Sem âncora nenhuma, enquadra tudo o que foi
    visto.
    """
    pts = [m.anchor for e in demo.estados for m in e.malas if m.anchor is not None]
    margem = radius + 1.0
    if not pts:
        pts = [(p.x, p.y) for e in demo.estados for p in (*e.pessoas, *e.malas)]
        margem = 1.0
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    w, h = (WIDTH - 2 * MAP_MARGIN) * SS, (MAP_H - 2 * MAP_MARGIN) * SS
    span_x = max(xs) - min(xs) + 2 * margem
    span_y = max(ys) - min(ys) + 2 * margem
    scale = min(w / span_x, h / span_y)
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    x0 = cx - (WIDTH * SS / 2) / scale
    y1 = cy + (MAP_H * SS / 2) / scale
    return Vista(x0, y1, scale, 0.0, MAP_TOP * SS)


def _dashed_line(d: ImageDraw.ImageDraw, a, b, fill, width: int, dash: float) -> None:
    n = max(1, int(math.dist(a, b) // dash))
    for k in range(0, n, 2):
        t0, t1 = k / n, (k + 1) / n
        p0 = (a[0] + (b[0] - a[0]) * t0, a[1] + (b[1] - a[1]) * t0)
        p1 = (a[0] + (b[0] - a[0]) * t1, a[1] + (b[1] - a[1]) * t1)
        d.line([p0, p1], fill=fill, width=width)


def _dashed_circle(d: ImageDraw.ImageDraw, c, r: float, fill, width: int) -> None:
    for start in range(0, 360, 6):
        d.arc(_box(c, r), start, start + 3, fill=fill, width=width)


def _box(c, r: float) -> list[float]:
    return [c[0] - r, c[1] - r, c[0] + r, c[1] + r]


class Rotulos:
    """Posiciona rótulos sem sobrepor outros rótulos nem marcadores."""

    def __init__(self, d: ImageDraw.ImageDraw, font) -> None:
        self.d, self.font = d, font
        self.ocupado: list[tuple[float, ...]] = []

    def reserva(self, box) -> None:
        self.ocupado.append(tuple(box))

    def _livre(self, box) -> bool:
        dentro = box[0] >= 0 and box[2] <= WIDTH * SS
        dentro = dentro and box[1] >= MAP_TOP * SS and box[3] <= (MAP_TOP + MAP_H) * SS
        return dentro and all(
            box[2] <= o[0] or box[0] >= o[2] or box[3] <= o[1] or box[1] >= o[3]
            for o in self.ocupado
        )

    def poe(self, centro, raio: float, texto: str, fill) -> None:
        x0, y0, x1, y1 = self.d.textbbox((0, 0), texto, font=self.font)
        w, h = x1 - x0, y1 - y0
        gap, pad = raio + 7 * SS, 3 * SS
        cx, cy = centro
        opcoes = [
            (cx - w - gap, cy - h / 2),
            (cx + gap, cy - h / 2),
            (cx - w / 2, cy - gap - h),
            (cx - w / 2, cy + gap),
            (cx + gap, cy - gap - h),
            (cx - w - gap, cy + gap),
            (cx + gap, cy + gap),
            (cx - w - gap, cy - gap - h),
        ]
        caixas = [(x - pad, y - pad, x + w + pad, y + h + pad) for x, y in opcoes]
        box = next((c for c in caixas if self._livre(c)), caixas[0])
        x, y = box[0] + pad, box[1] + pad
        self.reserva(box)
        self.d.rounded_rectangle(box, radius=4 * SS, fill=MAP_BG)
        self.d.text((x - x0, y - y0), texto, font=self.font, fill=fill)


def _bag_color(m: Mala):
    return PENDING if m.state is None else BAG_COLORS[m.state]


def _person_color(p: Pessoa):
    return {Bond.STRONG: STRONG, Bond.WEAK: WEAK}.get(p.bond, PERSON)


def _bag_label(m: Mala, limite_s: float) -> str:
    nome = f"bag {m.bag_id if m.bag_id is not None else m.track}"
    if m.state is None:
        return nome + ": moving"
    if m.state is BagState.AMBIGUA:
        return nome + ": AMBIGUOUS"
    if m.hidden_s is not None:
        return nome + f": not seen {m.hidden_s:.0f} of {limite_s:g} s"
    return nome


def _grid(d: ImageDraw.ImageDraw, vista: Vista) -> None:
    top, bottom = MAP_TOP * SS, (MAP_TOP + MAP_H) * SS
    d.rectangle([0, top, WIDTH * SS, bottom], fill=MAP_BG)
    x = math.floor(vista.x0)
    while vista.px(x, 0)[0] < WIDTH * SS:
        d.line([(vista.px(x, 0)[0], top), (vista.px(x, 0)[0], bottom)], fill=GRID, width=SS)
        x += 1
    y = math.ceil(vista.y1)
    while vista.px(0, y)[1] < bottom:
        d.line([(0, vista.px(0, y)[1]), (WIDTH * SS, vista.px(0, y)[1])], fill=GRID, width=SS)
        y -= 1


def _bonds(d: ImageDraw.ImageDraw, estado: Estado, vista: Vista) -> None:
    for m in estado.malas:
        pos = vista.px(m.x, m.y)
        for canon, bond in m.owner_members:
            for p in estado.pessoas:
                if p.canon != canon:
                    continue
                alvo = vista.px(p.x, p.y)
                if bond is Bond.STRONG:
                    d.line([pos, alvo], fill=STRONG, width=4 * SS)
                else:
                    _dashed_line(d, pos, alvo, WEAK, 4 * SS, 8 * SS)


def _map(d: ImageDraw.ImageDraw, demo: Demo, estado: Estado, vista: Vista, f: Fontes) -> None:
    radius = demo_radius(demo)
    _grid(d, vista)
    for m in estado.malas:
        if m.anchor is not None and m.state not in TERMINAL_BAG_STATES:
            _dashed_circle(d, vista.px(*m.anchor), radius * vista.scale, PENDING, 2 * SS)
    _bonds(d, estado, vista)

    rot = Rotulos(d, f.small)
    for p in estado.pessoas:
        c = vista.px(p.x, p.y)
        if p.level is FlagLevel.N3:
            d.ellipse(_box(c, PERSON_R + 6 * SS), outline=ALERT, width=4 * SS)
        d.ellipse(_box(c, PERSON_R), fill=_person_color(p))
        rot.reserva(_box(c, PERSON_R + 2 * SS))
    for m in estado.malas:
        c = vista.px(m.x, m.y)
        if m.track is None:
            d.rectangle(_box(c, BAG_R), fill=MAP_BG, outline=_bag_color(m), width=3 * SS)
        else:
            d.rectangle(_box(c, BAG_R), fill=_bag_color(m))
        rot.reserva(_box(c, BAG_R + 2 * SS))

    roles = {track: role_label(role) for role, track in demo.scenario.roles}
    for p in estado.pessoas:
        texto = f"#{p.track} {roles.get(p.track, '')}".strip()
        rot.poe(vista.px(p.x, p.y), PERSON_R, texto, INK)
    for m in estado.malas:
        cor = MUTED if m.state is None else _bag_color(m)
        rot.poe(vista.px(m.x, m.y), BAG_R, _bag_label(m, demo.config.custody.max_occlusion_s), cor)


def _header(d: ImageDraw.ImageDraw, demo: Demo, estado: Estado, f: Fontes) -> None:
    scn = demo.scenario
    d.rectangle([0, 0, WIDTH * SS, MAP_TOP * SS], fill=BG)
    d.text((PAD * SS, 12 * SS), f"{scn.name} ({scn.invariant})", font=f.title, fill=INK)
    clock = f"t = {estado.t:.1f} s  ({demo.speed:g}x)"
    w = d.textlength(clock, font=f.title)
    d.text((WIDTH * SS - PAD * SS - w, 12 * SS), clock, font=f.title, fill=INK)
    d.text((PAD * SS, 48 * SS), TITLES.get(scn.name, ""), font=f.body, fill=MUTED)


def _legend(d: ImageDraw.ImageDraw, demo: Demo, f: Fontes) -> None:
    top = (MAP_TOP + MAP_H) * SS
    d.rectangle([0, top, WIDTH * SS, top + LEGEND_H * SS], fill=BG)
    cy = top + LEGEND_H * SS / 2
    x = PAD * SS
    itens = (
        ("solid", STRONG, "strong bond (owner group)"),
        ("dashed", WEAK, "weak bond (not owner)"),
        ("circle", PENDING, f"owner search radius {demo_radius(demo):g} m"),
    )
    for kind, cor, texto in itens:
        if kind == "solid":
            d.line([(x, cy), (x + 30 * SS, cy)], fill=cor, width=4 * SS)
        elif kind == "dashed":
            _dashed_line(d, (x, cy), (x + 30 * SS, cy), cor, 4 * SS, 6 * SS)
        else:
            _dashed_circle(d, (x + 15 * SS, cy), 10 * SS, cor, 2 * SS)
        x += 38 * SS
        bbox = d.textbbox((0, 0), texto, font=f.small)
        d.text((x, cy - (bbox[1] + bbox[3]) / 2), texto, font=f.small, fill=MUTED)
        x += bbox[2] + 26 * SS


def _fit(d: ImageDraw.ImageDraw, texto: str, font, largura: float) -> str:
    """Corta com reticências o que não cabe na largura."""
    if d.textlength(texto, font=font) <= largura:
        return texto
    while texto and d.textlength(texto + "...", font=font) > largura:
        texto = texto[:-1]
    return texto.rstrip("; ") + "..."


def _alert_line(rotulo: str, emissoes: Sequence[Emission], t: float, recente: float):
    texto = alerts_text(emissoes)
    novo = any(t - e.t <= recente for e in emissoes)
    acusa = any(e.category is Category.ACCUSATION for e in emissoes)
    return rotulo, texto, ALERT if acusa else INK, novo


def _panel(d: ImageDraw.ImageDraw, demo: Demo, estado: Estado, f: Fontes) -> None:
    top = (MAP_TOP + MAP_H + LEGEND_H) * SS
    d.rectangle([0, top, WIDTH * SS, HEIGHT * SS], fill=BG)
    d.line([(0, top), (WIDTH * SS, top)], fill=GRID, width=2 * SS)
    recente = demo.speed * HIGHLIGHT_S
    linhas = (
        _alert_line("System:", estado.sistema, estado.t, recente),
        _alert_line("Nearest-person baseline:", estado.baseline, estado.t, recente),
    )
    y = top + 14 * SS
    for rotulo, texto, cor, novo in linhas:
        x = PAD * SS + d.textlength(rotulo + "  ", font=f.body)
        texto = _fit(d, texto, f.body, (WIDTH - PAD - 6) * SS - x)
        if novo:
            tw = d.textlength(texto, font=f.body)
            d.rectangle([x - 5 * SS, y - 4 * SS, x + tw + 5 * SS, y + 30 * SS], fill=HIGHLIGHT)
        d.text((PAD * SS, y), rotulo, font=f.body, fill=MUTED)
        d.text((x, y), texto, font=f.body, fill=cor)
        y += 38 * SS
    y += 2 * SS
    d.text((PAD * SS, y), "System event log:", font=f.small, fill=MUTED)
    y += 28 * SS
    for t_emit, ev in estado.eventos[-EVENT_LINES:]:
        cor = {EventKind.BAG_AMBIGUOUS: AMBIGUOUS, EventKind.BAG_REMOVED_BY_STRANGER: ALERT}
        texto = f"{t_emit:5.1f} s  {event_text(ev)}"
        d.text((PAD * SS, y), texto, font=f.small, fill=cor.get(ev.kind, INK))
        y += 26 * SS


def demo_radius(demo: Demo) -> float:
    return demo.config.pipeline.owner_search_radius_m


def draw(demo: Demo, estado: Estado, vista: Vista) -> Image.Image:
    """Um quadro. O mapa vem primeiro: o que passa da borda, o resto cobre."""
    f = Fontes(_font(26), _font(23), _font(20))
    img = Image.new("RGB", (WIDTH * SS, HEIGHT * SS), BG)
    d = ImageDraw.Draw(img)
    _map(d, demo, estado, vista, f)
    _header(d, demo, estado, f)
    _legend(d, demo, f)
    _panel(d, demo, estado, f)
    return img.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)


def drawn_events(demo: Demo) -> list[Event]:
    """Os eventos que aparecem no registro de algum quadro, na ordem do log."""
    vistos: dict[int, Event] = {}
    for estado in demo.estados:
        inicio = max(0, len(estado.eventos) - EVENT_LINES)
        for k in range(inicio, len(estado.eventos)):
            vistos[k] = estado.eventos[k][1]
    return [vistos[k] for k in sorted(vistos)]


def render(demo: Demo) -> list[Image.Image]:
    vista = make_view(demo, demo_radius(demo))
    return [draw(demo, e, vista) for e in demo.estados]


def _palette() -> Image.Image:
    """Paleta fixa: as cores do desenho e as rampas de suavização sobre cada
    fundo. Sem cintilação entre quadros e sem cor trocada pela quantização."""
    fundos = (BG, MAP_BG, HIGHLIGHT)
    tintas = (GRID, INK, MUTED, PERSON, STRONG, WEAK, ALERT, AMBIGUOUS, PENDING)
    cores: list[tuple[int, int, int]] = [*fundos, *tintas]
    for fundo in fundos:
        for tinta in tintas:
            for k in range(1, RAMP_STEPS):
                a = k / RAMP_STEPS
                cores.append(tuple(round(fundo[i] * (1 - a) + tinta[i] * a) for i in range(3)))
    unicas = list(dict.fromkeys(cores))[:256]
    flat = [c for cor in unicas for c in cor]
    flat += list(unicas[0]) * (256 - len(unicas))
    pal = Image.new("P", (1, 1))
    pal.putpalette(flat)
    return pal


def save_gif(images: Sequence[Image.Image], durations: Sequence[int], path: Path) -> None:
    pal = _palette()
    frames = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in images]
    path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        duration=list(durations),
        loop=0,
    )


def save_mp4(images: Sequence[Image.Image], durations: Sequence[int], path: Path) -> str | None:
    """MP4 via OpenCV, repetindo quadros nas pausas. Devolve o codec ou `None`."""
    import cv2
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    fps = 1000.0 / FRAME_MS
    for codec in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*codec), fps, (WIDTH, HEIGHT))
        if writer.isOpened():
            break
        writer.release()
    else:
        return None
    for im, ms in zip(images, durations, strict=True):
        bgr = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
        for _ in range(max(1, round(ms / FRAME_MS))):
            writer.write(bgr)
    writer.release()
    return codec


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--scenario", default=DEFAULT_SCENARIO, help="nome do cenário")
    parser.add_argument("--gif", type=Path, required=True, help="GIF de saída")
    parser.add_argument("--mp4", type=Path, help="MP4 de saída (opcional, via OpenCV)")
    parser.add_argument("--fps", type=float, default=DEFAULT_FPS, help="taxa da sessão")
    parser.add_argument(
        "--seed", type=int, help=f"aplica o ruído '{NOISE_LEVEL}' do benchmark com esta seed"
    )
    parser.add_argument("--speed", type=float, default=DEFAULT_SPEED, help="aceleração")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    config = Config()
    scenarios = {s.name: s for s in build_scenarios(config)}
    if args.scenario not in scenarios:
        parser.error(f"cenário desconhecido {args.scenario!r}; conhecidos: {sorted(scenarios)}")
    if args.speed <= 0:
        parser.error("--speed deve ser positivo")
    demo = simulate(scenarios[args.scenario], config, args.fps, args.seed, args.speed)
    images = render(demo)
    save_gif(images, demo.duracoes_ms, args.gif)
    total_s = sum(demo.duracoes_ms) / 1000.0
    print(f"GIF: {args.gif} ({len(images)} quadros, {total_s:.1f} s, {WIDTH}x{HEIGHT})")
    if args.mp4 is not None:
        codec = save_mp4(images, demo.duracoes_ms, args.mp4)
        print(f"MP4: {args.mp4} ({codec})" if codec else "MP4: nenhum codec disponível")
    for e in demo.eventos:
        print(f"  evento {e.kind.value} bag={e.bag} pessoa={e.subject} grupo={e.party}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
