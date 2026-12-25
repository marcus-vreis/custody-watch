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

from custody_watch.json_entrada import (
    carrega_json,
    com_origem,
    exige_booleano,
    exige_campo,
    exige_inteiro,
    exige_numero,
    exige_objeto,
    exige_texto,
)

SUMMARY_FILE = "summary.json"
SNAPSHOTS_FILE = "snapshots.jsonl"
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


def _objeto(dados, nome, base=""):
    return exige_objeto(exige_campo(dados, nome, base), f"{base}{nome}")


def _contagem(dados, nome, base=""):
    """Inteiro que também cabe em float, porque as contagens viram arrays."""
    valor = exige_inteiro(exige_campo(dados, nome, base), f"{base}{nome}")
    exige_numero(valor, f"{base}{nome}")
    return valor


def _row(line, origem):
    row = exige_objeto(carrega_json(line, origem), origem)
    with com_origem(origem):
        counts = _objeto(row, "counts")
        return {
            "input_frames": _contagem(row, "input_frames"),
            "counts": {name: _contagem(counts, name, "counts.") for name in COLLECTIONS},
        }


def _rows(directory):
    path = directory / SNAPSHOTS_FILE
    with path.open(encoding="utf-8") as handle:
        rows = [_row(line, f"{path}:{n}") for n, line in enumerate(handle, 1) if line.strip()]
    if not rows:
        raise ValueError(f"{path}: nenhuma amostra")
    return rows


def _collection_bytes(measured, name):
    """(deep_bytes, bytes_per_entry); `group_members` já está dentro de `groups`."""
    if name == "group_members":
        return None, None
    base = f"collection_bytes.{name}."
    sizes = _objeto(measured, name, "collection_bytes.")
    per_entry = exige_campo(sizes, "bytes_per_entry", base)
    if per_entry is not None:  # coleção vazia no fim da sessão
        exige_numero(per_entry, f"{base}bytes_per_entry")
    return _contagem(sizes, "deep_bytes", base), per_entry


def _summary(directory):
    """Só os campos que o relatório usa, conferidos; a recusa diz o arquivo e o campo."""
    path = directory / SUMMARY_FILE
    data = exige_objeto(carrega_json(path.read_text(encoding="utf-8"), path), str(path))
    with com_origem(path):
        budgets = _objeto(data, "budgets")
        measured = _objeto(data, "collection_bytes")
        counts = _objeto(_objeto(data, "last_snapshot"), "counts", "last_snapshot.")
        archive = _objeto(data, "terminal_archive")
        return {
            "seed": exige_inteiro(exige_campo(data, "seed"), "seed"),
            "revision": exige_texto(exige_campo(data, "revision"), "revision"),
            "dirty": exige_booleano(exige_campo(data, "dirty"), "dirty"),
            "appearance": exige_booleano(data.get("appearance", False), "appearance"),
            "input_frames": _contagem(_objeto(data, "frames"), "received", "frames."),
            "events_total": _contagem(counts, "events_total", "last_snapshot.counts."),
            "appearance_samples": _contagem(counts, "appearance_samples", "last_snapshot.counts."),
            "archive_enabled": exige_booleano(
                exige_campo(archive, "enabled", "terminal_archive."), "terminal_archive.enabled"
            ),
            "budgets": {name: _contagem(budgets, name, "budgets.") for name in COLLECTIONS},
            "bytes": {name: _collection_bytes(measured, name) for name in COLLECTIONS},
        }


def _slope_per_1000(frames, values):
    if len(frames) < 2:
        return None
    return float(np.polyfit(frames, values, 1)[0] * 1000.0)


def case_table(directory):
    """Linha por coleção de um run: final, crescimento por 1000 quadros, bytes por entrada."""
    summary = _summary(directory)
    rows = _rows(directory)
    frames = np.array([r["input_frames"] for r in rows], dtype=float)
    half = frames >= frames[-1] / 2
    budgets = summary["budgets"]
    table = {}
    for name in COLLECTIONS:
        values = np.array([r["counts"][name] for r in rows], dtype=float)
        deep_bytes, bytes_per_entry = summary["bytes"][name]
        table[name] = {
            "final": int(values[-1]),
            "budget": budgets[name],
            "within_budget": bool(values[-1] <= budgets[name]),
            "growth_per_1000_frames": _slope_per_1000(frames, values),
            "growth_per_1000_frames_second_half": _slope_per_1000(frames[half], values[half]),
            "deep_bytes": deep_bytes,
            "bytes_per_entry": bytes_per_entry,
            "bytes_note": "dentro de groups" if name == "group_members" else None,
        }
    return {
        "summary_file": str(directory / SUMMARY_FILE),
        "input_frames": summary["input_frames"],
        "events_total": summary["events_total"],
        "appearance_samples_final": summary["appearance_samples"],
        "archive_terminal_enabled": summary["archive_enabled"],
        "appearance": summary["appearance"],
        "revision": summary["revision"],
        "dirty": summary["dirty"],
        "collections": table,
    }


def build_report(directories, *, command, generated_utc):
    cases = {name: case_table(Path(directories[name])) for name in CASES}
    first = _summary(Path(directories[CASES[0]]))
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
    try:
        report = build_report(
            {name: getattr(args, name) for name in CASES},
            command=args.command,
            generated_utc=datetime.now(UTC).isoformat(),
        )
    except (ValueError, OSError) as erro:
        raise SystemExit(f"Relatório recusado: {erro}") from None
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
