"""O hook de pytest mantém o faulthandler ligado depois do relatório (#205).

O crash nativo da #205 (0xC0000005) aconteceu depois de "N passed", já na
finalização do interpretador. O pytest liga o faulthandler sozinho, mas o
desliga em ``pytest_unconfigure`` e só o religa se ele já estava ligado antes
de o pytest começar. Sem ``-X faulthandler`` no comando do hook, uma falha
nativa nesse trecho não deixa pilha nenhuma.
"""

import os
import re
import subprocess
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]

TESTE_FILHO = """
import atexit
import faulthandler


def _relata():
    print("FAULTHANDLER_NA_SAIDA=" + str(faulthandler.is_enabled()), flush=True)


atexit.register(_relata)


def test_passa():
    assert True
"""


def _entrada_do_hook_pytest() -> list[str]:
    texto = (RAIZ / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    bloco = re.search(r"- id: pytest\n(?:[ \t]+.*\n)+", texto)
    assert bloco, "hook local de pytest não encontrado no .pre-commit-config.yaml"
    entrada = re.search(r"^\s*entry:\s*(.+)$", bloco.group(0), re.MULTILINE)
    assert entrada, "o hook de pytest não tem entry"
    return entrada.group(1).split()


def _faulthandler_na_saida(tmp_path: Path, comando: list[str]) -> str:
    arquivo = tmp_path / "test_filho.py"
    arquivo.write_text(TESTE_FILHO, encoding="utf-8")
    # A variável liga o faulthandler por fora e esconderia o que a opção faz.
    ambiente = {k: v for k, v in os.environ.items() if k != "PYTHONFAULTHANDLER"}
    saida = subprocess.run(
        [*comando, "-p", "no:cacheprovider", str(arquivo)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=tmp_path,
        env=ambiente,
        timeout=120,
        check=False,
    )
    assert saida.returncode == 0, saida.stdout + saida.stderr
    marca = re.search(r"FAULTHANDLER_NA_SAIDA=(\w+)", saida.stdout)
    assert marca, saida.stdout + saida.stderr
    return marca.group(1)


def test_o_comando_do_hook_deixa_o_faulthandler_ligado_na_finalizacao(tmp_path):
    entrada = _entrada_do_hook_pytest()
    assert entrada[0] == "python"
    comando = [sys.executable, *entrada[1:]]
    assert _faulthandler_na_saida(tmp_path, comando) == "True"


def test_sem_a_opcao_o_pytest_desliga_o_faulthandler_antes_da_finalizacao(tmp_path):
    comando = [sys.executable, "-m", "pytest", "-q"]
    assert _faulthandler_na_saida(tmp_path, comando) == "False"
