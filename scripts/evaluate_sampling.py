"""Compara políticas de descarte de quadros sobre predições gravadas, em CPU (#57)."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from custody_watch.recorded_predictions import load_recording
from custody_watch.recorded_sampling import evaluate_policies, parse_policy
from custody_watch.saida import resolve_output_dir

FIELDS = [
    "sequence_id",
    "policy",
    "seed",
    "kind",
    "observed",
    "observed_retention",
    "detector_calls_avoided_proxy",
    "eligible",
    "matched",
    "missed",
    "spurious",
    "unscored_predictions",
    "matched_in_full_but_not_here",
    "p_miss_refusal",
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifests", type=Path, nargs="+", help="manifestos schema_version 1")
    parser.add_argument(
        "--policy",
        action="append",
        required=True,
        help="full | uniform:N | window:INI:FIM | burst:LEN:PROB:SEED (repetível)",
    )
    parser.add_argument("--output", type=Path, required=True, help="diretório novo")
    args = parser.parse_args(argv)
    try:
        policies = [parse_policy(text) for text in args.policy]
        output = resolve_output_dir(args.output)
        if output.exists():
            raise ValueError("output já existe; escolha outro diretório para preservar o resultado")
        reports = [evaluate_policies(load_recording(path), policies) for path in args.manifests]
        document = {
            "schema_version": 1,
            "command": ["evaluate_sampling.py", *(argv if argv is not None else sys.argv[1:])],
            "statistical_unit": "sequence; no pooled frame-level aggregate is computed",
            "reports": reports,
        }
        summary = json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        output.mkdir(parents=True, exist_ok=False)
        (output / "sampling.json").write_text(summary, encoding="utf-8")
        with (output / "sampling.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            for report in reports:
                for row in report["policies"]:
                    for kind, metrics in row["metrics"].items():
                        writer.writerow(
                            {
                                "sequence_id": report["sequence_id"],
                                "policy": row["policy"],
                                "seed": row["seed"],
                                "kind": kind,
                                "observed": row["frames"]["observed"],
                                "observed_retention": row["observed_retention"],
                                "detector_calls_avoided_proxy": row["detector_calls_avoided_proxy"],
                                **{k: metrics.get(k) for k in FIELDS[7:]},
                            }
                        )
        for report in reports:
            for row in report["policies"]:
                print(
                    f"{report['sequence_id']} {row['policy']}: "
                    f"{row['frames']['observed']} quadros observados"
                )
        return 0
    except (ValueError, OSError, TypeError, KeyError) as error:
        print(f"Avaliação recusada: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
