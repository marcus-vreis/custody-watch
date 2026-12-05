"""Tabela por coleção de quatro soaks (com/sem aparência, com/sem arquivo terminal).

Lê os `summary.json` e `snapshots.jsonl` de runs já feitos por `soak_session.py`; não
roda nada e não muda política. Tamanho final e bytes por entrada vêm do `summary.json`
(`collection_bytes`); crescimento por 1000 quadros é a inclinação de mínimos quadrados
de `counts` contra `input_frames` nas amostras de `snapshots.jsonl`.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

SUMMARY_FILE = "summary.json"
ROOT = Path(__file__).resolve().parents[1]
COLLECTIONS = (
    "missing",
    "contact_flagged",
    "history_identities",
    "groups",
    "group_members",
    "party_membership",
    "gate_tracks",
    "linker_windows",
    "linker_aliases",
    "linker_pending",
    "linker_pending_since",
    "flag_people",
)
CASES = (
    "sem_aparencia_sem_arquivo",
    "sem_aparencia_com_arquivo",
    "com_aparencia_sem_arquivo",
    "com_aparencia_com_arquivo",
)


def _rows(directory):
    with (directory / "snapshots.jsonl").open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _slope_per_1000(frames, values):
    if len(frames) < 2:
        return None
    return float(np.polyfit(frames, values, 1)[0] * 1000.0)


def case_table(directory):
    """Linha por coleção de um run: final, crescimento por 1000 quadros, bytes por entrada."""
    summary = json.loads((directory / SUMMARY_FILE).read_text(encoding="utf-8"))
    rows = _rows(directory)
    frames = np.array([r["input_frames"] for r in rows], dtype=float)
    half = frames >= frames[-1] / 2
    budgets = summary["budgets"]
    measured = summary["collection_bytes"]
    table = {}
    for name in COLLECTIONS:
        values = np.array([r["counts"][name] for r in rows], dtype=float)
        sizes = measured.get(name) or measured["groups"]
        table[name] = {
            "final": int(values[-1]),
            "budget": budgets[name],
            "within_budget": bool(values[-1] <= budgets[name]),
            "growth_per_1000_frames": _slope_per_1000(frames, values),
            "growth_per_1000_frames_second_half": _slope_per_1000(frames[half], values[half]),
            "deep_bytes": None if name == "group_members" else sizes["deep_bytes"],
            "bytes_per_entry": None if name == "group_members" else sizes["bytes_per_entry"],
            "bytes_note": "dentro de groups" if name == "group_members" else None,
        }
    last = summary["last_snapshot"]
    return {
        "summary_file": str(directory / SUMMARY_FILE),
        "input_frames": summary["frames"]["received"],
        "events_total": last["counts"]["events_total"],
        "appearance_samples_final": last["counts"]["appearance_samples"],
        "archive_terminal_enabled": summary["terminal_archive"]["enabled"],
        "appearance": summary.get("appearance", False),
        "revision": summary["revision"],
        "dirty": summary["dirty"],
        "collections": table,
    }


def build_report(directories, *, command, generated_utc):
    cases = {name: case_table(Path(directories[name])) for name in CASES}
    first = json.loads((Path(directories[CASES[0]]) / SUMMARY_FILE).read_text(encoding="utf-8"))
    return {
        "schema_version": 1,
        "mode": "synthetic_cpu",
        "seed": first["seed"],
        "input_frames": cases[CASES[0]]["input_frames"],
        "sample_every": 100,
        "code_revision": first["revision"],
        "runs_per_mode": 1,
        "command": command,
        "generated_utc": generated_utc,
        "method": {
            "final": "counts do último snapshot do run",
            "growth_per_1000_frames": "inclinação de mínimos quadrados de counts contra "
            "input_frames nas amostras (a cada sample_every), vezes 1000; _second_half usa "
            "só as amostras da segunda metade",
            "bytes_per_entry": "deep_bytes / entradas; deep_bytes é sys.getsizeof recursivo "
            "por id no fim da sessão (scripts/soak_session.py: deep_sizeof), sem overhead do "
            "alocador nem fragmentação",
            "appearance": "assinatura sintética de 48 dimensões por quadro nos tracks de "
            "pessoa (soak_session.py --appearance); sem imagem real",
        },
        "cases": cases,
        "limits": [
            "uma seed e um run por caso; sem validade estatística de população",
            "aparência sintética não mede o histograma de vídeo real, só o tamanho do estado",
            "bytes são do heap Python medido por getsizeof, não RSS",
            "nenhuma política foi alterada; o relatório só mede",
            "sem --appearance, os pendentes reaproveitam um único objeto Appearance do gerador "
            "original; os bytes por entrada de linker_pending dessas colunas excluem a "
            "assinatura. Com --appearance cada observação aloca objetos novos",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in CASES:
        parser.add_argument(f"--{name.replace('_', '-')}", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--command", required=True, help="comando dos soaks, para registro")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.parent != ROOT / "validation" or output.suffix != ".json":
        parser.error("output deve ser um .json diretamente em validation/")
    if output.exists():
        parser.error("output já existe; resultados anteriores são preservados")
    report = build_report(
        {name: getattr(args, name) for name in CASES},
        command=args.command,
        generated_utc=datetime.now(UTC).isoformat(),
    )
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
