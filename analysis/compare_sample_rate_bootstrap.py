"""Compare matched ADC settings with paired patient-cluster bootstrap intervals."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from patient_bootstrap import compare


def _load_summary(root: Path) -> dict[str, Any]:
    return json.loads((root / "summary.json").read_text(encoding="utf-8"))


def _condition_index(summary: dict[str, Any], bits: int) -> int:
    matches = [
        index + 1
        for index, condition in enumerate(summary["conditions"])
        if int(condition["afe"]["adc_bits"]) == bits
    ]
    if len(matches) != 1:
        raise ValueError(f"expected one {bits}-bit ADC condition, found {len(matches)}")
    return matches[0]


def _prediction_path(root: Path, seed: int, condition: int, *, clean: bool = False) -> Path:
    suffix = "_clean" if clean else ""
    return root / "predictions" / f"seed_{seed}_condition_{condition:03d}{suffix}.npz"


def _validate_summaries(
    summaries: dict[str, dict[str, Any]], expected_seeds: list[int]
) -> None:
    reference = summaries["100hz"]
    reference_data = reference["data"]
    if int(reference_data["test_fold"]) != 10 or int(reference_data["records"]) != 2158:
        raise ValueError("expected the 2,158-record official fold-10 test set")
    for rate, summary in summaries.items():
        data = summary["data"]
        if [int(seed) for seed in summary["model_seeds"]] != expected_seeds:
            raise ValueError(f"unexpected model seeds in {rate} summary")
        if int(data["test_fold"]) != 10 or int(data["records"]) != 2158:
            raise ValueError(f"{rate} summary does not describe official fold 10")
        if data["record_ids"] != reference_data["record_ids"]:
            raise ValueError(f"{rate} does not have the same ordered fold-10 record IDs")
    if int(summaries["100hz"]["data"]["sampling_rate"]) != 100:
        raise ValueError("100hz input must contain 100 Hz predictions")
    if int(summaries["500hz"]["data"]["sampling_rate"]) != 500:
        raise ValueError("500hz input must contain 500 Hz predictions")


def _compare(
    first: Path,
    second: Path,
    *,
    replicates: int,
    seed: int,
    check_relative_equivalence: bool = False,
) -> dict[str, Any]:
    print(
        f"Bootstrapping {first.name} vs {second.name} with {replicates:,} patient resamples",
        flush=True,
    )
    result = compare(first, second, replicates, seed)
    result["bootstrap_seed"] = seed
    if check_relative_equivalence:
        clean_auc = result["first_macro_auroc"]
        margin = 0.01 * clean_auc
        lower, upper = result["ci95"]
        result["relative_1_percent_margin"] = margin
        result["ci95_within_relative_1_percent"] = lower >= -margin and upper <= margin
    return result


def run(
    root_100hz: Path,
    root_500hz: Path,
    *,
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    roots = {"100hz": root_100hz, "500hz": root_500hz}
    summaries = {rate: _load_summary(root) for rate, root in roots.items()}
    seeds = [int(value) for value in summaries["100hz"]["model_seeds"]]
    _validate_summaries(summaries, seeds)

    clean_paths: dict[tuple[str, int], Path] = {}
    eight_paths: dict[tuple[str, int], Path] = {}
    six_paths: dict[tuple[str, int], Path] = {}
    results: dict[str, Any] = {
        "method": "paired patient-cluster percentile bootstrap",
        "metric": "macro AUROC",
        "confidence_level": 0.95,
        "replicates_per_comparison": replicates,
        "seed_policy": "base seed plus stable rate, contrast, and model-seed offsets",
        "test_fold": 10,
        "records": 2158,
        "model_seeds": seeds,
        "within_rate": {},
        "cross_rate_8bit_500hz_minus_100hz": {},
        "interpretation": (
            "Intervals are reported separately by model seed. All seeds use the same "
            "patients, so their intervals are not independent replicates."
        ),
    }

    for rate_index, rate in enumerate(("100hz", "500hz")):
        summary = summaries[rate]
        root = roots[rate]
        clean_paths_by_seed = {}
        six_index = _condition_index(summary, 6)
        eight_index = _condition_index(summary, 8)
        rate_results = {}
        for seed_index, model_seed in enumerate(seeds):
            clean_path = _prediction_path(root, model_seed, 0, clean=True)
            six_path = _prediction_path(root, model_seed, six_index)
            eight_path = _prediction_path(root, model_seed, eight_index)
            with np.load(clean_path, allow_pickle=False) as clean_data:
                patient_ids = clean_data["patient_ids"]
                record_ids = clean_data["record_ids"]
            clean_paths[(rate, model_seed)] = clean_path
            six_paths[(rate, model_seed)] = six_path
            eight_paths[(rate, model_seed)] = eight_path
            clean_paths_by_seed[str(model_seed)] = {
                "patient_clusters": int(np.unique(patient_ids).size),
                "record_ids_match_summary": np.array_equal(
                    record_ids.astype(str),
                    np.asarray(summary["data"]["record_ids"], dtype=str),
                ),
            }
            if not clean_paths_by_seed[str(model_seed)]["record_ids_match_summary"]:
                raise ValueError(
                    f"{rate} seed {model_seed} clean predictions disagree with summary"
                )
            six_interval = _compare(
                clean_path,
                six_path,
                replicates=replicates,
                seed=seed + rate_index * 100_000 + seed_index * 100 + 6,
                check_relative_equivalence=True,
            )
            eight_interval = _compare(
                clean_path,
                eight_path,
                replicates=replicates,
                seed=seed + rate_index * 100_000 + seed_index * 100 + 8,
                check_relative_equivalence=True,
            )
            rate_results[str(model_seed)] = {
                "6bit_minus_clean": six_interval,
                "8bit_minus_clean": eight_interval,
            }
        results["within_rate"][rate] = {
            "seed_results": rate_results,
            "alignment": clean_paths_by_seed,
        }

    for seed_index, model_seed in enumerate(seeds):
        results["cross_rate_8bit_500hz_minus_100hz"][str(model_seed)] = _compare(
            eight_paths[("100hz", model_seed)],
            eight_paths[("500hz", model_seed)],
            replicates=replicates,
            seed=seed + 200_000 + seed_index,
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root-100hz", type=Path, required=True)
    parser.add_argument("--root-500hz", type=Path, required=True)
    parser.add_argument("--replicates", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.replicates < 1:
        parser.error("--replicates must be positive")
    result = run(args.root_100hz, args.root_500hz, replicates=args.replicates, seed=args.seed)
    payload = json.dumps(result, indent=2, allow_nan=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
