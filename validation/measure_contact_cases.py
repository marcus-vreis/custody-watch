"""Reproduz casos exploratórios fixos da #78 com os recortes oracle locais."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

from custody_watch.camera_registry import load_camera_registry
from custody_watch.ground_contact_evaluation import evaluate_ground_contacts
from custody_watch.ground_contacts import load_ground_contacts
from custody_watch.json_entrada import com_origem
from custody_watch.public_multicamera import (
    nvidia_observations,
    read_nvidia_prefix,
    read_wildtrack_frame,
    wildtrack_observations,
)
from custody_watch.recorded_predictions import file_digest


def reference_people(
    dataset: str, source: Path, camera_id: str, source_frame: int
) -> tuple[Path, dict[int, list[float]]]:
    """(arquivo do gabarito, posição no chão de cada pessoa que a câmera vê no quadro)."""
    if dataset == "nvidia":
        truth_path = source / "ground_truth.prefix.json.part"
        rows = read_nvidia_prefix(truth_path, [source_frame])[str(source_frame)]
        with com_origem(truth_path):
            people = nvidia_observations(rows, camera_id)
    else:
        truth_path = source / "annotations_positions" / f"{source_frame:08d}.json"
        rows = read_wildtrack_frame(truth_path)
        with com_origem(truth_path):
            people = wildtrack_observations(rows, 0)
    return truth_path, {person.track_id: [person.world.x, person.world.y] for person in people}


def compare_contacts(
    rows: list[dict], reference: dict[int, list[float]], truth_path: Path, source_frame: int
) -> list[dict]:
    """Erro de cada observação com evidência contra a posição anotada da mesma pessoa."""
    comparisons = []
    for row in rows:
        if not row["evidence_present"]:
            continue
        if row["local_track_id"] not in reference:
            raise ValueError(f"{truth_path}: pessoa {row['local_track_id']} ausente do quadro")
        expected = reference[row["local_track_id"]]
        projected = row["contact_projection_m"]
        comparisons.append(
            {
                **row,
                "source_frame": source_frame,
                "reference_world_m": expected,
                "reference_provenance": "ground_truth",
                "contact_error_m": None if projected is None else math.dist(projected, expected),
                "bbox_error_m": None
                if row["bbox_projection_m"] is None
                else math.dist(row["bbox_projection_m"], expected),
            }
        )
    return comparisons


def main(argv: list[str] | None = None) -> int:
    """Mede e devolve o código de saída; fonte inválida vira mensagem, não traceback."""
    try:
        measure(argv)
    except (ValueError, OSError) as error:
        print(f"Medição recusada: {error}", file=sys.stderr)
        return 1
    return 0


def measure(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for dataset in ("nvidia", "wildtrack"):
        parser.add_argument(f"--{dataset}-registry", type=Path, required=True)
        parser.add_argument(f"--{dataset}-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="arquivo JSON novo")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("output já existe; escolha arquivo novo")
    repo = Path(__file__).resolve().parents[1]
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "status", "--porcelain"], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()
    result = {
        "date": "2026-11-07",
        "runs_per_dataset": 1,
        "seed": None,
        "parent_revision": revision,
        "working_tree_dirty": bool(dirty),
        "code_sha256": {
            name: file_digest(repo / name)
            for name in [
                "src/custody_watch/ground_contacts.py",
                "src/custody_watch/ground_contact_evaluation.py",
                "validation/measure_contact_cases.py",
            ]
        },
        "scope": (
            "Estimativas visuais exploratórias de modelo, sem revisão humana; "
            "um contato declarado por base, escolhido antes de comparar com gabarito. "
            "Não mede precisão de produção nem melhora de detector."
        ),
        "datasets": [],
    }
    for dataset, camera_id, source_frame in [
        ("nvidia", "Camera_0019", 75),
        ("wildtrack", "C1", 25),
    ]:
        registry = load_camera_registry(getattr(args, f"{dataset}_registry"))
        evidence_path = repo / "validation" / f"ground-contacts-{dataset}-2026-11-07.json"
        contacts = load_ground_contacts(evidence_path, registry)
        report = evaluate_ground_contacts(registry, contacts)
        rows = report.pop("observations")
        source = getattr(args, f"{dataset}_source")
        truth_path, reference = reference_people(dataset, source, camera_id, source_frame)
        comparisons = compare_contacts(rows, reference, truth_path, source_frame)
        errors = [
            row["contact_error_m"] for row in comparisons if row["contact_error_m"] is not None
        ]
        if len(errors) != 1 or len(comparisons) != 2:
            raise ValueError("O experimento fixo exige um contato e duas declarações por base.")
        result["datasets"].append(
            {
                "dataset": dataset,
                "mode": "oracle",
                **report,
                "reference_input": {
                    "name": str(truth_path.relative_to(source)).replace("\\", "/"),
                    "sha256": file_digest(truth_path),
                },
                "compared_contacts": len(errors),
                "contact_error_m": errors[0],
                "selected_observations": comparisons,
            }
        )
    serialized = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with args.output.open("x", encoding="utf-8", newline="\n") as output:
        output.write(serialized)
    print(
        json.dumps(
            [
                {
                    "dataset": d["dataset"],
                    "counts": d["counts"],
                    "compared_contacts": d["compared_contacts"],
                    "contact_error_m": d["contact_error_m"],
                }
                for d in result["datasets"]
            ],
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    sys.exit(main())
