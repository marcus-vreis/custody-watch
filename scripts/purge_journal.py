"""Aplica uma política explícita de retenção ao diretório do journal (#139).

Processo separado do pipeline. Sem --max-age-days nem --max-bytes, recusa e
não remove nada. Detalhes do que nunca é removido: custody_watch.journal_retention.
"""

from __future__ import annotations

from custody_watch.journal_retention import main

if __name__ == "__main__":
    raise SystemExit(main())
