"""#30: detector que perde a bagagem parada por 0,4 s a cada 3 s não faz o registro crescer.

Cenário da issue: uma única bagagem parada, o rastreador dá um track novo a cada
retorno, dez minutos. No commit da issue havia 135 bagagens residentes e uma
tempestade de BAG_APPEARED; hoje o re-link reaproveita a mesma bagagem.
Cobre só `Bag`/eventos; os aliases de track (`links`) ainda crescem uma entrada
por retorno e dependem de política de retenção (ver issue).
"""

from collections import Counter

import numpy as np
import pytest

from custody_watch.config import Config
from custody_watch.events import EventLog
from custody_watch.ground_plane import GroundPlane
from custody_watch.orchestrator import LiveSession
from custody_watch.tracking import TrackedDetection

PASSO_S = 0.2
CICLO_S = 3.0
LACUNA_S = 0.4
DURACAO_S = 600.0


def _roda(com_dono: bool, duracao_s: float = DURACAO_S) -> LiveSession:
    sessao = LiveSession(
        GroundPlane(np.diag([0.01, 0.01, 1.0])), Config(), events=EventLog(max_events=100_000)
    )
    for i in range(int(duracao_s / PASSO_S)):
        t = round(i * PASSO_S, 9)
        tracked = []
        if com_dono and t < 20.0:
            tracked.append(TrackedDetection(1, "person", (160.0, 200.0, 240.0, 370.0)))
        if t % CICLO_S >= LACUNA_S:
            novo_id = 100 + int(t // CICLO_S)  # track novo a cada retorno
            tracked.append(TrackedDetection(novo_id, "suitcase", (205.0, 315.0, 235.0, 370.0)))
        sessao.feed(t, tracked)
    return sessao


@pytest.mark.parametrize("com_dono", [True, False])
def test_bagagem_parada_que_pisca_mantem_um_unico_registro(com_dono):
    sessao = _roda(com_dono)
    registro = sessao._s.registry
    tipos = Counter(e.kind.name for e in sessao.events)

    assert len(registro.resident()) == 1
    assert len(registro.unresolved()) <= 1
    assert registro.retention_status().resident_bags == 1
    assert tipos["BAG_APPEARED"] == 1
    for ruidoso in (
        "BAG_AMBIGUOUS",
        "BAG_OCCLUDED",
        "BAG_REMOVED_BY_OWNER",
        "BAG_REMOVED_BY_STRANGER",
    ):
        assert tipos[ruidoso] == 0, (ruidoso, tipos)
