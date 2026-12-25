"""Leitura de JSON que veio de fora: aninhamento e forma errada são entrada inválida.

`json.loads` estoura a pilha com `RecursionError`, que não é `ValueError` nem
`OSError` e atravessa os pontos de entrada como traceback. O mesmo acontece com
JSON válido de forma errada: usado sem conferir, vira `TypeError`, `KeyError` ou
`AttributeError`. Os `exige_*` conferem a forma e recusam com o campo na mensagem.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any


def carrega_json(texto: str, origem: Path | str | None, **opcoes: Any) -> Any:
    """`json.loads` que recusa com `ValueError`; `origem` abre a mensagem.

    JSON malformado continua `JSONDecodeError`, com o mesmo `doc` e a mesma posição.
    `origem` nula é para quem já põe a origem na frente da recusa.
    """
    prefixo = "" if origem is None else f"{origem}: "
    try:
        return json.loads(texto, **opcoes)
    except json.JSONDecodeError as erro:
        raise json.JSONDecodeError(f"{prefixo}{erro.msg}", erro.doc, erro.pos) from None
    except RecursionError:
        raise ValueError(f"{prefixo}JSON aninhado demais") from None


@contextmanager
def com_origem(origem: Path | str) -> Iterator[None]:
    """Põe a origem (arquivo, linha, item) na frente da recusa de quem valida o conteúdo."""
    try:
        yield
    except ValueError as erro:
        raise ValueError(f"{origem}: {erro}") from erro


def exige_objeto(valor: Any, rotulo: str) -> dict[str, Any]:
    if not isinstance(valor, dict):
        raise ValueError(f"{rotulo}: esperado objeto JSON")
    return valor


def exige_lista(valor: Any, rotulo: str) -> list[Any]:
    if not isinstance(valor, list):
        raise ValueError(f"{rotulo}: esperada lista")
    return valor


def exige_campo(dados: dict[str, Any], nome: str, base: str = "") -> Any:
    """`base` é o rótulo do objeto que contém o campo, com o ponto no fim."""
    if nome not in dados:
        raise ValueError(f"{base}{nome}: campo obrigatório ausente")
    return dados[nome]


def exige_texto(valor: Any, rotulo: str) -> str:
    if not isinstance(valor, str):
        raise ValueError(f"{rotulo}: esperado texto")
    return valor


def exige_booleano(valor: Any, rotulo: str) -> bool:
    if type(valor) is not bool:
        raise ValueError(f"{rotulo}: esperado booleano")
    return valor


def exige_numero(valor: Any, rotulo: str) -> float:
    """Recusa texto, booleano, NaN, infinito e inteiro que não cabe em float."""
    try:
        finito = type(valor) in (int, float) and math.isfinite(valor)
    except OverflowError:
        finito = False
    if not finito:
        raise ValueError(f"{rotulo}: esperado número finito")
    return float(valor)


def exige_inteiro(valor: Any, rotulo: str) -> int:
    if type(valor) is not int:
        raise ValueError(f"{rotulo}: esperado inteiro")
    return valor


def exige_id(valor: Any, rotulo: str) -> int | None:
    """Id de track, bagagem ou grupo; `null` é a ausência declarada dele."""
    if valor is not None and type(valor) is not int:
        raise ValueError(f"{rotulo}: esperado inteiro ou null")
    return valor
