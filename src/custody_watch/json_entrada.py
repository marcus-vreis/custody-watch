"""Leitura de JSON que veio de fora: aninhamento demais é entrada inválida.

`json.loads` estoura a pilha com `RecursionError`, que não é `ValueError` nem
`OSError` e atravessa os pontos de entrada como traceback.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def carrega_json(texto: str, origem: Path | str, **opcoes: Any) -> Any:
    """`json.loads` que recusa com `ValueError`; `origem` abre a mensagem."""
    try:
        return json.loads(texto, **opcoes)
    except RecursionError:
        raise ValueError(f"{origem}: JSON aninhado demais") from None
