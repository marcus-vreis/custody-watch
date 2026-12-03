"""Latência por estágio e FPS efetivo do laço ao vivo.

Só números: duração de cada estágio e instante em que cada quadro terminou.
Nenhum quadro, caixa, identificador, caminho ou nome de fonte passa por aqui,
então o que `/metricas` e o log mostram não carrega dado de pessoa.

A janela guarda os últimos `janela` quadros e não cresce: uma câmera que roda
por dias ocupa a mesma memória que uma que acabou de ligar.
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Any

ESTAGIOS = ("detecta", "sessao", "painel")
"""Detector (inclui o rastreador), alimentação da sessão e publicação na tela
(estado, desenho e JPEG). A leitura da fonte e o log ficam de fora."""

TOTAL = "quadro"
"""Soma dos estágios de um quadro: o custo do processamento, sem a espera
pelo próximo quadro da câmera."""

JANELA_PADRAO = 300


def _percentil(ordenados: list[float], p: float) -> float:
    """Posto mais próximo (nearest-rank) sobre valores já ordenados."""
    posto = max(1, math.ceil(p / 100 * len(ordenados)))
    return ordenados[posto - 1]


def _resumo_ms(duracoes_s: deque[float]) -> dict[str, float | int]:
    ordenadas = sorted(duracoes_s)
    return {
        "n": len(ordenadas),
        "media_ms": round(sum(ordenadas) / len(ordenadas) * 1000, 3),
        "p50_ms": round(_percentil(ordenadas, 50) * 1000, 3),
        "p95_ms": round(_percentil(ordenadas, 95) * 1000, 3),
        "max_ms": round(ordenadas[-1] * 1000, 3),
    }


class _Medida:
    """Context manager sem gerador: a medição roda a cada quadro."""

    __slots__ = ("_estagio", "_inicio", "_perfil")

    def __init__(self, perfil: PerfilEstagios, estagio: str) -> None:
        self._perfil, self._estagio, self._inicio = perfil, estagio, 0.0

    def __enter__(self) -> None:
        self._inicio = self._perfil.relogio()

    def __exit__(self, *_: object) -> None:
        self._perfil.registra(self._estagio, self._perfil.relogio() - self._inicio)


class PerfilEstagios:
    """Janela deslizante de durações por estágio; segura entre threads.

    O laço escreve, a rota HTTP lê. `fim_de_quadro` fecha um quadro: soma os
    estágios medidos nele e marca o instante, de onde sai o FPS efetivo.
    """

    def __init__(
        self,
        janela: int = JANELA_PADRAO,
        relogio: Callable[[], float] = time.perf_counter,
    ) -> None:
        if type(janela) is not int or janela < 2:
            raise ValueError("janela: esperado inteiro >= 2")
        self.janela, self.relogio = janela, relogio
        self._trava = threading.Lock()
        self._duracoes = {nome: deque(maxlen=janela) for nome in (*ESTAGIOS, TOTAL)}
        self._fins: deque[float] = deque(maxlen=janela)
        self._pendente = 0.0
        self._descartados_total = 0
        self._descartados_pendentes = 0
        self._descartados: deque[int] = deque(maxlen=janela)

    def medir(self, estagio: str) -> _Medida:
        if estagio not in ESTAGIOS:
            raise ValueError(f"estágio desconhecido: {estagio}")
        return _Medida(self, estagio)

    def registra(self, estagio: str, duracao_s: float) -> None:
        if estagio not in ESTAGIOS:
            raise ValueError(f"estágio desconhecido: {estagio}")
        duracao_s = max(0.0, float(duracao_s))
        with self._trava:
            self._duracoes[estagio].append(duracao_s)
            self._pendente += duracao_s

    def descarta(self, n: int) -> None:
        """Quadros que a câmera leu e ninguém processou antes do próximo.

        Contados no quadro que veio depois deles, para a janela dizer quantos
        se perderam enquanto os últimos quadros eram processados.
        """
        if type(n) is not int or n < 0:
            raise ValueError("descartados: esperado inteiro >= 0")
        with self._trava:
            self._descartados_total += n
            self._descartados_pendentes += n

    def fim_de_quadro(self) -> None:
        with self._trava:
            self._duracoes[TOTAL].append(self._pendente)
            self._pendente = 0.0
            self._descartados.append(self._descartados_pendentes)
            self._descartados_pendentes = 0
            self._fins.append(self.relogio())

    def snapshot(self) -> dict[str, Any]:
        with self._trava:
            quadros = len(self._fins)
            fins = (self._fins[0], self._fins[-1]) if quadros >= 2 else None
            estagios = {
                nome: _resumo_ms(duracoes) for nome, duracoes in self._duracoes.items() if duracoes
            }
            descartados_total = self._descartados_total
            descartados_janela = sum(self._descartados)
        decorrido = fins[1] - fins[0] if fins else 0.0
        return {
            "janela_max_quadros": self.janela,
            "janela_quadros": quadros,
            "fps_efetivo": round((quadros - 1) / decorrido, 3) if decorrido > 0 else None,
            "quadros_descartados_total": descartados_total,
            "quadros_descartados_janela": descartados_janela,
            "estagios": estagios,
        }


class _MedidaNula:
    __slots__ = ()

    def __enter__(self) -> None:
        return None

    def __exit__(self, *_: object) -> None:
        return None


class PerfilNulo:
    """Mesma interface, sem custo nem estado: o laço não precisa de `if`."""

    _medida = _MedidaNula()

    def medir(self, estagio: str) -> _MedidaNula:
        return self._medida

    def descarta(self, n: int) -> None:
        return None

    def fim_de_quadro(self) -> None:
        return None


PERFIL_NULO = PerfilNulo()

__all__ = ["ESTAGIOS", "JANELA_PADRAO", "PERFIL_NULO", "TOTAL", "PerfilEstagios", "PerfilNulo"]
