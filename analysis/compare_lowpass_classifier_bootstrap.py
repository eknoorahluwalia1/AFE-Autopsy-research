"""Paired patient-cluster intervals for the PTB-XL low-pass classifier sweep."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from analysis.patient_bootstrap import compare


def _load_summary(root: Path) -> dict[str, Any]:
    return json.loads((root / "summary.json").read_text(encoding="utf-8"))


def _prediction_path(root: Path, seed: int, condition: int, *, clean: bool) -> Path:
    suffix = "_clean" if clean else ""
    return root / "predictions" / f"seed_{seed}_condition_{condition:03d}{suffix}.npz"


def _validate_pair(clean_path: Path, filtered_path: Path) -> None:
    with np.load(clean_path, allow_pickle=False) as clean, np.load(
        filtered_path, allow_pickle=False
    ) as filtered:
        for key in ("patient_ids", "record_ids", "labels"):
            if key not in clean.files or key not in filtered.files:
                raise ValueError(f"paired predictions must both contain {key}")
            if not np.array_equal(clean[key], filtered[key]):
                raise ValueError(f"paired predictions disagree on {key}")


def run(root: Path, *, replicates: int, seed: int) -> dict[str, Any]:
    summary = _load_summary(root)
    data = summary["data"]
    if int(data["test_fold"]) != 10 or int(data["sampling_rate"]) != 500:
        raise ValueError("expected PTB-XL official fold 10 at 500 Hz")
    if int(data["records"]) != 2158:
        raise ValueError("expected the 2,158-record PTB-XL fold-10 set")
    model_seeds = [int(value) for value in summary["model_seeds"]]
    if model_seeds != [0, 1, 2]:
        raise ValueError(f"unexpected model seeds: {model_seeds}")

    conditions = summary["conditions"]
    if not conditions:
        raise ValueError("low-pass sweep contains no conditions")
    result: dict[str, Any] = {
        "method": "paired patient-cluster percentile bootstrap",
        "metric": "macro AUROC",
        "confidence_level": 0.95,
        "replicates_per_comparison": replicates,
        "bootstrap_seed": seed,
        "test_fold": 10,
        "records": 2158,
        "patient_clusters": None,
        "model_seeds": model_seeds,
        "contrast": "low-pass prediction minus clean prediction, within model seed",
        "seed_intervals_share_patients": True,
        "conditions": [],
        "interpretation": (
            "Each model-seed interval is paired over the same fold-10 patients. "
            "The three intervals share patients and are not independent replications. "
            "The modeled second-order Butterworth filter is applied to 500 Hz sampled "
            "signals; this is classifier bandwidth sensitivity, not a hardware or "
            "anti-alias rejection measurement."
        ),
    }

    for condition_index, condition in enumerate(conditions, start=1):
        afe = condition["afe"]
        cutoff = float(afe["lp_cutoff_hz"])
        order = int(afe["lp_order"])
        if order != 2:
            raise ValueError(f"expected second-order filter, got order {order}")
        seed_results = {}
        patients = None
        for seed_index, model_seed in enumerate(model_seeds):
            clean_path = _prediction_path(root, model_seed, 0, clean=True)
            filtered_path = _prediction_path(root, model_seed, condition_index, clean=False)
            _validate_pair(clean_path, filtered_path)
            bootstrap_seed = seed + condition_index * 10_000 + seed_index * 100
            interval = compare(clean_path, filtered_path, replicates, bootstrap_seed)
            if patients is None:
                patients = interval["patient_clusters"]
            elif patients != interval["patient_clusters"]:
                raise ValueError("patient-cluster count changed between model seeds")
            margin = 0.01 * interval["first_macro_auroc"]
            lower, upper = interval["ci95"]
            interval["relative_1_percent_margin_pp"] = 100 * margin
            interval["ci95_within_relative_1_percent"] = (
                lower >= -margin and upper <= margin
            )
            interval["ci95_excludes_zero"] = lower > 0 or upper < 0
            interval["bootstrap_seed"] = bootstrap_seed
            seed_results[str(model_seed)] = interval
        if result["patient_clusters"] is None:
            result["patient_clusters"] = patients
        elif result["patient_clusters"] != patients:
            raise ValueError("patient-cluster count changed between conditions")
        result["conditions"].append(
            {
                "condition": condition_index,
                "lp_cutoff_hz": cutoff,
                "lp_order": order,
                "seed_results": seed_results,
            }
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep-root", type=Path, required=True)
    parser.add_argument("--replicates", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.replicates < 1:
        parser.error("--replicates must be positive")
    result = run(args.sweep_root, replicates=args.replicates, seed=args.seed)
    payload = json.dumps(result, indent=2, allow_nan=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
