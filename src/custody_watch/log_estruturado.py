"""Log estruturado opcional: uma linha JSON por evento operacional.

Desligado por padrão. Existe para operação de piloto saber se o pipeline
acompanha a câmera, não para registrar o que a câmera vê. Por isso:

- O evento é de uma lista fechada (`EVENTOS`); outro nome é descartado.
- Os campos só podem ser número, booleano, nulo ou dicionário só disso.
  Texto livre (caminho, URL da fonte, mensagem de exceção) e qualquer
  objeto são descartados, e nunca entra imagem, caixa ou identificador.

Usa só `logging` da biblioteca padrão.
"""

from __future__ import annotations

import json
import logging
import math
import sys
from datetime import UTC, datetime
from typing import IO, Any

NOME = "custody_watch.operacao"

EVENTOS = frozenset({"inicio", "latencia", "fim"})

logging.getLogger("custody_watch").addHandler(logging.NullHandler())


def _escalar_ok(valor: object) -> bool:
    if isinstance(valor, bool) or valor is None:
        return True
    return isinstance(valor, (int, float)) and math.isfinite(valor)


def sanitiza(campos: dict[str, Any]) -> dict[str, Any]:
    """Só o que é número, booleano ou nulo (e dicionários disso); o resto cai."""
    limpos: dict[str, Any] = {}
    for chave, valor in campos.items():
        if not isinstance(chave, str):
            continue
        if isinstance(valor, dict):
            limpos[chave] = sanitiza(valor)
        elif _escalar_ok(valor):
            limpos[chave] = valor
    return limpos


class FormatadorJson(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        evento = record.msg if record.msg in EVENTOS else "evento_descartado"
        campos = sanitiza(getattr(record, "campos", {})) if evento != "evento_descartado" else {}
        linha = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "nivel": record.levelname,
            "evento": evento,
            **{k: v for k, v in campos.items() if k not in ("ts", "nivel", "evento")},
        }
        return json.dumps(linha, ensure_ascii=True, separators=(",", ":"), allow_nan=False)


def liga(stream: IO[str] | None = None) -> logging.Handler:
    """Liga o log JSON (stderr por padrão). Devolve o handler, para desligar."""
    handler = logging.StreamHandler(stream if stream is not None else sys.stderr)
    handler.setFormatter(FormatadorJson())
    logger = logging.getLogger(NOME)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    return handler


def desliga(handler: logging.Handler) -> None:
    logging.getLogger(NOME).removeHandler(handler)
    handler.close()


def emite(evento: str, /, **campos: Any) -> None:
    """Sem `liga()` não sai nada: nível INFO e nenhum handler."""
    logging.getLogger(NOME).info(evento, extra={"campos": campos})


__all__ = ["EVENTOS", "NOME", "FormatadorJson", "desliga", "emite", "liga", "sanitiza"]
