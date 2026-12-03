"""Custo da instrumentação de latência por estágio (issue #138).

Mede, em CPU e com quadros sintéticos, quanto `PerfilEstagios` acrescenta ao
laço `processa`: o mesmo laço com e sem perfil, em rodadas alternadas, e o custo
de um quadro só da instrumentação. O detector é um falso instantâneo que não
devolve caixa; a sessão e o painel (inclusive o JPEG) são os reais. Por isso o
número é o custo ABSOLUTO por quadro da instrumentação, não uma fração de um
detector de verdade: um YOLO custa dezenas de ms por quadro. Não mede FPS nem
latência do detector e não demonstra desempenho em câmera.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import subprocess
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np

from custody_watch.aovivo import processa
from custody_watch.config import Config
from custody_watch.ground_plane import GroundPlane
from custody_watch.orchestrator import LiveSession
from custody_watch.painel import Painel
from custody_watch.perfil import PerfilEstagios

RAIZ = Path(__file__).resolve().parents[1]
ALCANCE = (
    "Custo absoluto da instrumentação por quadro, medido em CPU com quadros "
    "sintéticos pretos e detector falso sem caixas. Não mede detector, FPS de "
    "câmera nem desempenho em cena real."
)


def _git(*args: str) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(RAIZ), *args], text=True, stderr=subprocess.DEVNULL, timeout=10
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _quadros(n: int, largura: int, altura: int):
    imagem = np.zeros((altura, largura, 3), np.uint8)
    return ((i * 0.1, imagem) for i in range(n))


def _laco(n: int, largura: int, altura: int, com_perfil: bool) -> float:
    """Segundos por quadro do laço inteiro."""
    painel = Painel(perfil=PerfilEstagios() if com_perfil else None)
    sessao = LiveSession(GroundPlane(np.diag([0.01, 0.01, 1.0])), Config())
    inicio = time.perf_counter()
    processa(_quadros(n, largura, altura), lambda _imagem: [], sessao, painel)
    return (time.perf_counter() - inicio) / n


def _so_instrumentacao(n: int) -> float:
    """Segundos por quadro de 3 medições e do fim de quadro, sem trabalho dentro."""
    perfil = PerfilEstagios()
    inicio = time.perf_counter()
    for _ in range(n):
        with perfil.medir("detecta"):
            pass
        with perfil.medir("sessao"):
            pass
        with perfil.medir("painel"):
            pass
        perfil.fim_de_quadro()
    return (time.perf_counter() - inicio) / n


def _snapshot(n: int) -> float:
    perfil = PerfilEstagios()
    for _ in range(perfil.janela):
        perfil.registra("detecta", 0.01)
        perfil.registra("sessao", 0.01)
        perfil.registra("painel", 0.01)
        perfil.fim_de_quadro()
    inicio = time.perf_counter()
    for _ in range(n):
        perfil.snapshot()
    return (time.perf_counter() - inicio) / n


def _ms(valores: list[float]) -> dict[str, float]:
    return {
        "mediana_ms": round(statistics.median(valores) * 1000, 4),
        "min_ms": round(min(valores) * 1000, 4),
        "max_ms": round(max(valores) * 1000, 4),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quadros", type=int, default=600, help="quadros por rodada")
    parser.add_argument(
        "--rodadas", type=int, default=7, help="rodadas alternadas com e sem perfil"
    )
    parser.add_argument("--largura", type=int, default=640)
    parser.add_argument("--altura", type=int, default=360)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if min(args.quadros, args.rodadas, args.largura, args.altura) <= 0:
        parser.error("esperado inteiros positivos")
    if args.output.exists():
        parser.error(f"{args.output.name} já existe; não sobrescrevo resultado")

    _laco(50, args.largura, args.altura, False)  # aquecimento (cv2, numpy, imports)
    sem, com = [], []
    for _ in range(args.rodadas):
        sem.append(_laco(args.quadros, args.largura, args.altura, False))
        com.append(_laco(args.quadros, args.largura, args.altura, True))
    acrescimo = [c - s for c, s in zip(com, sem, strict=True)]
    status = _git("status", "--porcelain")
    try:
        saida = args.output.resolve().relative_to(RAIZ).as_posix()
    except ValueError:
        saida = "<fora-do-repo>"
    doc = {
        "schema_version": 1,
        "modo": "sintetico_cpu",
        "alcance": ALCANCE,
        "gerado_utc": datetime.now(UTC).isoformat(),
        "comando": [
            "python",
            "scripts/custo_perfil.py",
            *("--quadros", str(args.quadros), "--rodadas", str(args.rodadas)),
            *("--largura", str(args.largura), "--altura", str(args.altura)),
            *("--output", saida),
        ],
        "commit": {
            "sha": _git("rev-parse", "HEAD"),
            "sujo": None if status is None else bool(status),
        },
        "ambiente": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "numpy": version("numpy"),
            "opencv": version("opencv-python"),
        },
        "parametros": {
            "quadros_por_rodada": args.quadros,
            "rodadas": args.rodadas,
            "resolucao": [args.largura, args.altura],
            "janela_quadros": PerfilEstagios().janela,
        },
        "resultados": {
            "laco_sem_perfil": _ms(sem),
            "laco_com_perfil": _ms(com),
            "acrescimo_por_quadro": _ms(acrescimo),
            "so_instrumentacao_por_quadro_us": round(_so_instrumentacao(200_000) * 1e6, 3),
            "snapshot_us": round(_snapshot(2_000) * 1e6, 3),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as arquivo:
        json.dump(doc, arquivo, ensure_ascii=False, indent=2)
        arquivo.write("\n")
    print(json.dumps(doc["resultados"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
