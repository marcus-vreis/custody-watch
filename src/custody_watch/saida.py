"""Destino de saída vindo da linha de comando, confinado ao diretório de trabalho."""

import os
from pathlib import Path


def resolve_output_dir(path: Path | str) -> Path:
    """Caminho real do diretório de saída; recusa o que cai fora do diretório de trabalho.

    A base é fixa (o diretório de onde o comando foi iniciado) para que um
    argumento de linha de comando não escreva em lugar alheio (SonarCloud S8707).
    """
    base = os.path.realpath(os.getcwd())
    resolved = os.path.realpath(os.path.join(base, path))
    if not os.path.normcase(resolved).startswith(os.path.normcase(base) + os.sep):
        raise ValueError("output fora do diretório de trabalho; rode a partir do diretório pai")
    return Path(resolved)
