"""Ablação por princípio: só para o benchmark de cenários, nunca para produção.

Cada membro desliga UMA regra de projeto (P1, P2 ou P3) para medir quanto o
resultado depende dela. O padrão de produção é `frozenset()`: nada desligado.

**Não é configuração.** Não há campo em `Config`, nem chave em `config/*.json`,
nem opção de CLI de `serve`/`watch`: a única porta é o argumento nomeado
`ablations` de `run_session`/`LiveSession`, que só `scripts/benchmark_scenarios.py`
preenche. `tests/test_ablation.py` falha se outro módulo de produção importar
este.

- `NO_P1`: proximidade estática prolongada passa a conceder vínculo FORTE (no
  padrão, fraco), então quem senta perto vira dono.
- `NO_P2`: a posição deixa de resolver identidade de bagagem: track novo sobre
  âncora ocluída não a readota (`adopt_occluded`), e track conhecido que volta
  de ausência sobre a âncora de outra continua respondendo pelo próprio id
  (`_confere_ancora`).
- `NO_P3`: onde o sistema declararia AMBIGUA entre candidatos e calaria, ele
  escolhe um candidato e decide. Sem candidato nenhum não há o que escolher,
  e a abstenção fica. A bagagem que se move sem ninguém a
  `owner_search_radius_m` conta como tendo candidato: a pessoa mais próxima,
  esteja onde estiver (ver `NO_P3_WITHIN_RADIUS`).

Desligar P3 obriga a escolher, e a escolha é uma regra a mais que o sistema
completo não tem. Por isso há uma variante por regra de palpite (achado 2 da
ablação do #159, `tests/test_ablacao_achados.py`); só uma por execução:

- `NO_P3` (`sem_p3`, a do resultado de 2026-12-02): a âncora mais próxima da
  observação; entre pessoas empatadas na menor distância, a primeira da lista
  do quadro; no timeout de oclusão, o menor track id.
- `NO_P3_LOWEST_ID`: sempre o menor id (de bagagem ou de track).
- `NO_P3_HIGHEST_ID`: sempre o maior id.
- `NO_P3_WITHIN_RADIUS`: como `NO_P3`, mas bagagem que se move sem ninguém a
  `owner_search_radius_m` continua AMBIGUA, como no sistema completo: só se
  escolhe entre candidatos que o próprio sistema reconheceria.
"""

from __future__ import annotations

from collections.abc import Iterable
from enum import StrEnum


class Ablation(StrEnum):
    NO_P1 = "sem_p1"
    NO_P2 = "sem_p2"
    NO_P3 = "sem_p3"
    NO_P3_LOWEST_ID = "sem_p3_menor_id"
    NO_P3_HIGHEST_ID = "sem_p3_maior_id"
    NO_P3_WITHIN_RADIUS = "sem_p3_no_raio"

    def principle(self) -> str:
        """O princípio que esta variante desliga: "P1", "P2" ou "P3"."""
        return self.value.split("_")[1].upper()


P3_GUESSES: frozenset[Ablation] = frozenset(a for a in Ablation if a.principle() == "P3")
"""As variantes que desligam P3, uma por regra de palpite."""


def p3_guess(ablations: Iterable[Ablation]) -> Ablation | None:
    """A regra de palpite em uso, ou `None` com P3 ligada.

    Duas regras de uma vez não têm significado (qual escolhe?), então é erro.
    """
    regras = [a for a in ablations if a in P3_GUESSES]
    if len(regras) > 1:
        raise ValueError(f"uma regra de palpite de P3 por vez, recebidas {sorted(regras)}")
    return regras[0] if regras else None


NONE: frozenset[Ablation] = frozenset()

__all__ = ["NONE", "P3_GUESSES", "Ablation", "p3_guess"]
