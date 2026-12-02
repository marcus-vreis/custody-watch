"""Baseline de dono por menor distância média numa janela (issue #133).

Segunda referência do benchmark de cenários, ao lado da baseline ingênua de
`scenario_baseline`. Muda uma coisa só: **como o dono é escolhido**. Em vez de
"quem estava mais perto no instante em que a bagagem parou", dono é a pessoa
de **menor distância média à bagagem na janela** que termina nesse instante
(`DEFAULT_WINDOW_S`). O abandono (dono além de `unattended_distance_m` por
`unattended_time_s`) e o alarme de retirada por outra pessoa são os da
baseline ingênua; limiares, raios e prazos vêm da mesma `Config`.

Fonte da regra de dono (conferida no PDF, seção II-C): Yang, Liao, Yang, Cao
e Rosenhahn, "Security Event Recognition for Visual Surveillance", arXiv
1810.11348 (2018). Lá o dono é a pessoa de menor distância média entre o
rastro dela e o objeto, só no trecho de 2 s que termina no instante em que o
objeto é detectado como estático. **Não é reprodução do método**: não há
re-ID, verificação de aparência nem classificação de eventos, e o abandono usa
os limiares da `Config` (3 m, 25 s), não os 3 m e 30 s do artigo.

Só usa posições e tempo (`Observation`): não lê registro, grupos, vínculos,
flags nem qualquer estado interno do sistema.

Regras e parâmetros (todos fixados antes de rodar os cenários; nenhum foi
ajustado neles):

- janela = `DEFAULT_WINDOW_S` (2 s), o valor do artigo; constante própria desta
  baseline, não lida da `Config`. (Uma primeira escolha de 10 s foi trocada
  pelo valor do artigo antes de qualquer resultado ser gerado.);
- média sobre os quadros da janela em que a pessoa foi vista (quadro sem a
  pessoa não conta: uma pessoa vista em poucos quadros pode ter média baixa,
  limitação assumida da regra literal);
- só é dono quem tem distância média ≤ `owner_search_radius_m`; empate de média
  vai para o menor track id;
- parada, âncora, movimento e abandono: iguais à baseline ingênua.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Sequence

from .config import Config
from .ground_plane import GroundPlane
from .scenario_baseline import NaiveBaseline
from .scenario_scoring import Emission
from .tracking import TrackedDetection, to_observations
from .types import BAG_CLASSES, Observation

SOURCE = "baseline_dist_media"
DEFAULT_WINDOW_S = 2.0
"""Janela da média, em segundos: a do artigo de origem. Não ajustada nos cenários."""


class MeanDistanceBaseline(NaiveBaseline):
    """Uma passagem da baseline de menor distância média sobre os quadros."""

    source = SOURCE

    def __init__(self, config: Config, window_s: float = DEFAULT_WINDOW_S) -> None:
        super().__init__(config)
        if not window_s > 0.0:
            raise ValueError(f"window_s deve ser > 0, recebido {window_s!r}")
        self._window_s = window_s
        self._history: dict[int, deque[tuple[float, dict[int, float]]]] = {}

    def feed(self, t: float, observations: Sequence[Observation]) -> None:
        people = [o for o in observations if o.cls not in BAG_CLASSES]
        for bag in (o for o in observations if o.cls in BAG_CLASSES):
            history = self._history.setdefault(bag.track_id, deque())
            history.append((t, {p.track_id: p.position.distance_to(bag.position) for p in people}))
            while history and history[0][0] < t - self._window_s:
                history.popleft()
        super().feed(t, observations)

    def _choose_owner(
        self, t: float, bag: Observation, people: Sequence[Observation]
    ) -> int | None:
        sums: dict[int, float] = {}
        counts: dict[int, int] = {}
        for frame_t, distances in self._history.get(bag.track_id, ()):
            if frame_t < t - self._window_s:
                continue
            for person, distance in distances.items():
                sums[person] = sums.get(person, 0.0) + distance
                counts[person] = counts.get(person, 0) + 1
        means = {person: sums[person] / counts[person] for person in sums}
        close = {p: m for p, m in means.items() if m <= self._owner_radius_m}
        if not close:
            return None
        return min(close, key=lambda p: (close[p], p))


def run_mean_distance_baseline(
    frames: Iterable[tuple[float, list[TrackedDetection]]],
    plane: GroundPlane,
    config: Config,
    window_s: float = DEFAULT_WINDOW_S,
) -> tuple[Emission, ...]:
    """Roda a baseline de distância média sobre os mesmos quadros que `run_session` consome."""
    baseline = MeanDistanceBaseline(config, window_s)
    for t, tracked in frames:
        baseline.feed(t, to_observations(tracked, plane, t))
    return baseline.emissions


__all__ = ["DEFAULT_WINDOW_S", "MeanDistanceBaseline", "SOURCE", "run_mean_distance_baseline"]
