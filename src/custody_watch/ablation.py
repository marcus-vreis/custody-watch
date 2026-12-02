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
  e a abstenção fica.
"""

from __future__ import annotations

from enum import StrEnum


class Ablation(StrEnum):
    NO_P1 = "sem_p1"
    NO_P2 = "sem_p2"
    NO_P3 = "sem_p3"


NONE: frozenset[Ablation] = frozenset()

__all__ = ["NONE", "Ablation"]
