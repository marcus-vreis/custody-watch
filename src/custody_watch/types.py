"""Estruturas de dados compartilhadas por todo o pipeline.

Toda posição em `Point` está em METROS no plano do chão, nunca em pixels.
Distância em pixels varia com a profundidade — 50px no fundo da cena são
~4m, na frente são ~40cm. Ver spec §4.2.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum, auto

PERSON_CLASS = "person"
BAG_CLASSES = frozenset({"suitcase", "backpack", "handbag"})


@dataclass(frozen=True)
class Point:
    """Ponto no plano do chão, em metros."""

    x: float
    y: float

    def distance_to(self, other: Point) -> float:
        return ((self.x - other.x) ** 2 + (self.y - other.y) ** 2) ** 0.5


@dataclass(frozen=True)
class Detection:
    """Saída crua do detector, em pixels."""

    cls: str
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2
    confidence: float


@dataclass(frozen=True)
class Observation:
    """Detecção já rastreada e projetada para o plano do chão."""

    track_id: int
    cls: str
    position: Point
    t: float  # segundos desde o início do vídeo


class Bond(Enum):
    """Força do vínculo de uma pessoa com um grupo."""

    STRONG = "strong"
    WEAK = "weak"


@dataclass
class Party:
    party_id: int
    members: dict[int, Bond] = field(default_factory=dict)

    def owns(self, track_id: int) -> bool:
        """Regra P1: posse só flui por vínculo forte.

        Vínculo fraco (apenas sentou perto) não isenta do flag nem o reduz:
        sai como para qualquer estranho.
        Sem esta assimetria, um ladrão que senta ao lado da vítima por três
        minutos vira dono legítimo da bagagem.
        """
        return self.members.get(track_id) is Bond.STRONG

    def strong_members(self) -> set[int]:
        return {tid for tid, bond in self.members.items() if bond is Bond.STRONG}


class BagState(Enum):
    NOVA = auto()
    ACOMPANHADA = auto()
    DESACOMPANHADA = auto()
    AMBIGUA = auto()
    RETIRADA_DONO = auto()
    RETIRADA_ESTRANHO = auto()


TERMINAL_BAG_STATES = frozenset({BagState.RETIRADA_DONO, BagState.RETIRADA_ESTRANHO})


@dataclass
class Bag:
    """Bagagem rastreada.

    `anchor` é a última posição conhecida. Regra P2: bagagem parada não
    teleporta, então a posição é a identidade — reassociação usa proximidade
    da âncora, não aparência.
    """

    bag_id: int
    anchor: Point
    state: BagState = BagState.NOVA
    owner_party: int | None = None  # None => órfã
    last_seen: float = 0.0
    anchored_at: float = 0.0
    """Instante em que a bagagem virou âncora, e não em que foi vista.

    Uma bagagem só entra no registro depois de ficar parada, e é deste
    instante que corre a janela de atribuição de posse. Medir a janela a
    partir da primeira detecção daria ao estranho que se aproxima o mesmo
    direito do dono, porque uma mala em trânsito pode ser vista muito antes
    de ser depositada.
    """
    unattended_since: float | None = None
    apontada: bool = False
    """Âncora criada por um operador, não por detecção.

    Existe porque há bagagem que o detector não vê de jeito nenhum -- medido
    no MEVA, zero caixa em 90s de bolsa parada. Para essa, a ausência de
    detecção não é evidência de nada: ela nunca esteve presente aos olhos do
    detector. Enquanto for `True`, a bagagem fica fora da resolução de
    oclusão por prazo; no dia em que o detector enfim a vir, volta a `False`
    e o silêncio dele torna a significar alguma coisa.
    """
    occluded_since: float | None = None
    """Instante em que o detector deixou de ver a bagagem. `None` => visível.

    É campo próprio, e não um valor de `BagState`, porque visibilidade e
    acompanhamento são eixos independentes. `update_attendance` escreve
    `state` a cada frame, então um `BagState.OCLUIDA` seria sobrescrito no
    frame seguinte — e uma bagagem pode estar desacompanhada e ocluída ao
    mesmo tempo.
    """
    occlusion_candidates: set[int] = field(default_factory=set)
    """Quem esteve ao alcance da âncora durante a ausência.

    É diferente de quem está mais perto no instante em que a oclusão estoura:
    a essa altura quem levou a bagagem já saiu de perto, e quem sobrou é um
    inocente qualquer.
    """
    moved_since: float | None = None
    """Instante em que a bagagem passou a ser vista longe da âncora.

    Deslocamento de um quadro só não é bagagem sendo levada — é ruído de
    projeção. Meio metro são cerca de nove pixels na escala do CAVIAR, e a
    projeção ignora perspectiva, então o erro cresce com a profundidade.

    O caminho de desaparecimento já espera antes de decidir. Este espera pelo
    mesmo motivo: no instante do movimento a informação que separa artefato de
    furto ainda não existe.
    """

    @property
    def is_orphan(self) -> bool:
        return self.owner_party is None


class FlagLevel(IntEnum):
    N1 = 1  # fraco, acumula mas não entra na fila
    N2 = 2  # relacional, entra na fila
    N3 = 3  # evento de custódia, topo da fila


@dataclass(frozen=True)
class Flag:
    """Regra P4: um flag descreve a relação entre uma pessoa e uma bagagem
    ao longo do tempo. Nunca um atributo estático da pessoa.
    """

    kind: str
    level: FlagLevel
    person: int
    bag: int | None
    t: float
    weight: float
    explanation: str  # frase em português, mostrada ao operador
