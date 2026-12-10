"""Paired patient bootstrap when archived per-patient/per-seed scores exist.

The experiment runner should save fold-10 predictions grouped by patient before
this script can create the requested confidence intervals. The existing summary
JSON stores only aggregate metrics, so it cannot be used as a bootstrap sample.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from patient_bootstrap import compare


def _condition(summary: dict[str, Any], bits: int) -> dict[str, Any]:
    rows = [row for row in summary["conditions"] if int(row["afe"]["adc_bits"]) == bits]
    if len(rows) != 1:
        raise ValueError(f"expected exactly one {bits}-bit condition")
    return rows[0]


def _condition_prediction_path(root: Path, seed: int, condition: int) -> Path:
    return root / "predictions" / f"seed_{seed}_condition_{condition:03d}.npz"


def _condition_index(summary: dict[str, Any], *, bits: int) -> int:
    found = [
        index + 1
        for index, row in enumerate(summary["conditions"])
        if int(row["afe"]["adc_bits"]) == bits
    ]
    if len(found) != 1:
        raise ValueError(f"expected exactly one {bits}-bit condition")
    return found[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recovery-root", type=Path, required=True)
    parser.add_argument("--adc-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replicates", type=int, default=10_000)
    args = parser.parse_args()
    recovery = json.loads((args.recovery_root / "summary.json").read_text(encoding="utf-8"))
    adc = json.loads((args.adc_root / "summary.json").read_text(encoding="utf-8"))
    recovery_data = recovery.get("data", recovery.get("test_data"))
    adc_data = adc.get("data", adc.get("test_data"))
    if not isinstance(recovery_data, dict) or not isinstance(adc_data, dict):
        raise ValueError("recovery and ADC summaries must contain fold-10 data metadata")
    if recovery_data["record_ids"] != adc_data["record_ids"]:
        raise ValueError("recovery and ADC results do not share ordered fold-10 record IDs")
    recovery_seeds = [int(seed) for seed in recovery["model_seeds"]]
    adc_seeds = [int(seed) for seed in adc["model_seeds"]]
    if recovery_seeds != adc_seeds:
        raise ValueError("recovery and ADC results do not share ordered model seeds")
    recovery_patient_ids = recovery_data.get("patient_ids")
    adc_patient_ids = adc_data.get("patient_ids")
    if (
        recovery_patient_ids is not None
        and adc_patient_ids is not None
        and recovery_patient_ids != adc_patient_ids
    ):
        raise ValueError("recovery and ADC results do not share ordered patient IDs")

    results: dict[str, Any] = {
        "bootstrap": "paired patient-cluster percentile bootstrap",
        "replicates": args.replicates,
        "seed_pairs": {},
    }
    recovery_condition = next(
        (
            index + 1
            for index, row in enumerate(recovery["conditions"])
            if float(row["afe"]["hp_cutoff_hz"]) == 1.0
        ),
        None,
    )
    if recovery_condition is None:
        raise ValueError("1 Hz recovery condition not found")
    adc_8_index = _condition_index(adc, bits=8)
    adc_16_index = _condition_index(adc, bits=16)
    for seed in recovery_seeds:
        recovered = (
            args.recovery_root
            / f"condition_{recovery_condition:03d}"
            / "predictions"
            / f"seed_{seed}_retrained.npz"
        )
        fixed = (
            args.recovery_root
            / f"condition_{recovery_condition:03d}"
            / "predictions"
            / f"seed_{seed}_fixed.npz"
        )
        eight = _condition_prediction_path(args.adc_root, seed, adc_8_index)
        clean = _condition_prediction_path(args.adc_root, seed, adc_16_index)
        results["seed_pairs"][str(seed)] = {
            "1hz_recovery_retrained_minus_fixed": compare(
                recovered,
                fixed,
                args.replicates,
                seed=20261208 + seed,
                compare_first_to_second=True,
            ),
            "8bit_vs_clean_16bit": compare(
                clean, eight, args.replicates, 20261308 + seed
            ),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
