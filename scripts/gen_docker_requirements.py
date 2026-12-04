"""Gera as dependências com hash da imagem Docker CPU a partir do uv.lock.

    python scripts/gen_docker_requirements.py

Só lê o lock: `uv export --locked` falha se o uv.lock estiver desatualizado em
relação ao pyproject.toml e não o reescreve. Escreve dois arquivos em docker/:

- requirements.txt: o fecho runtime do lock, com os hashes do PyPI, sem torch,
  torchvision e a pilha CUDA (triton, cuda-*, nvidia-* menos o nvidia-ml-py, que é Python puro
  e o ultralytics pede), que a imagem CPU não usa;
- requirements-torch-cpu.txt: torch e torchvision nas mesmas versões do lock, com
  os hashes das rodas `+cpu` (Linux x86_64, CPython 3.12) lidos do índice da PyTorch.

Só biblioteca padrão. O teste tests/test_docker_deps.py confere os arquivos contra o lock.
"""

from __future__ import annotations

import re
import subprocess
import sys
import urllib.request
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
DESTINO = RAIZ / "docker"
INDICE_CPU = "https://download.pytorch.org/whl/cpu"
RODA_CPU = "cp312-cp312-manylinux_2_28_x86_64"
"""Casa com `FROM python:3.12-slim` e a arquitetura x86_64 do Dockerfile."""
TORCH = ("torch", "torchvision")
EXCLUIDOS = re.compile(r"^(torch|torchvision|triton|nvidia-(?!ml-py$).*|cuda-.*)$")

CABECALHO = """\
# Gerado por scripts/gen_docker_requirements.py a partir do uv.lock; não edite à mão.
# Instalado com `pip install --require-hashes --no-deps -r`.
"""


def _nome(entrada: str) -> str:
    return re.split(r"[=;\s]", entrada, maxsplit=1)[0].lower().replace("_", "-")


def entradas(exportado: str) -> list[str]:
    """Blocos `nome==versão ; marcador \\ --hash=...` do `uv export`, um por item."""
    blocos: list[list[str]] = []
    for linha in exportado.splitlines():
        if not linha.strip() or linha.startswith("#"):
            continue
        if linha[0] in " \t":
            blocos[-1].append(linha)
        else:
            blocos.append([linha])
    return ["\n".join(b) for b in blocos]


def filtrar(exportado: str) -> list[str]:
    """Tira torch, torchvision e a pilha CUDA do que o uv exportou."""
    return [e for e in entradas(exportado) if not EXCLUIDOS.match(_nome(e))]


def versoes(exportado: str, nomes: tuple[str, ...] = TORCH) -> dict[str, str]:
    achadas = {}
    for entrada in entradas(exportado):
        nome = _nome(entrada)
        if nome in nomes:
            achadas[nome] = re.match(r"[^=]+==([^\s;\\]+)", entrada).group(1)
    faltam = set(nomes) - achadas.keys()
    if faltam:
        raise SystemExit(f"o lock não traz {sorted(faltam)}")
    return achadas


def hash_cpu(pagina: str, nome: str, versao: str) -> tuple[str, str]:
    """(versão local, sha256) da roda `+cpu` x86_64 cp312 na página do índice."""
    padrao = re.compile(
        rf'href="[^"]*{re.escape(nome)}-{re.escape(versao)}(?:%2B|\+)(cpu)-{RODA_CPU}\.whl'
        r'#sha256=([0-9a-f]{64})"'
    )
    achado = padrao.search(pagina)
    if achado is None:
        raise SystemExit(f"{nome}=={versao}+cpu ({RODA_CPU}) não está no índice {INDICE_CPU}")
    return f"{versao}+{achado.group(1)}", achado.group(2)


def _baixa(url: str) -> str:
    with urllib.request.urlopen(url, timeout=60) as resposta:  # noqa: S310 (URL fixa, https)
        return resposta.read().decode("utf-8")


def torch_cpu(exportado: str) -> str:
    linhas = [CABECALHO.rstrip("\n"), f"--index-url {INDICE_CPU}", ""]
    for nome, versao in versoes(exportado).items():
        pagina = _baixa(f"{INDICE_CPU}/{nome}/")
        local, sha = hash_cpu(pagina, nome, versao)
        linhas.append(f"{nome}=={local} \\\n    --hash=sha256:{sha}")
    return "\n".join(linhas) + "\n"


def main() -> int:
    resultado = subprocess.run(  # noqa: S603 (argumentos fixos)
        [
            "uv",
            "export",
            "--locked",
            "--no-dev",
            "--no-emit-project",
            "--format",
            "requirements-txt",
            "--no-header",
            "--no-annotate",
        ],
        cwd=RAIZ,
        capture_output=True,
        text=True,
        check=False,
    )
    if resultado.returncode != 0:
        print(resultado.stderr, file=sys.stderr)
        return resultado.returncode
    exportado = resultado.stdout
    (DESTINO / "requirements.txt").write_text(
        CABECALHO + "\n".join(filtrar(exportado)) + "\n", encoding="utf-8", newline="\n"
    )
    (DESTINO / "requirements-torch-cpu.txt").write_text(
        torch_cpu(exportado), encoding="utf-8", newline="\n"
    )
    print(f"escrito em {DESTINO}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
