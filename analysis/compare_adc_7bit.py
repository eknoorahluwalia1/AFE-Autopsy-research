"""Compare the 7-bit ADC point with clean PTB-XL baselines at 100 and 500 Hz."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from analysis.patient_bootstrap import compare
from data.ptbxl import load_ptbxl

BITS = 7
FULL_SCALE_V = 0.005
EXPECTED_RECORDS = 2158
EXPECTED_PATIENTS = 1877
MODEL_SEEDS = [0, 1, 2]


def _load_summary(root: Path) -> dict[str, Any]:
    return json.loads((root / "summary.json").read_text(encoding="utf-8"))


def _prediction_path(root: Path, seed: int, condition: int, *, clean: bool = False) -> Path:
    suffix = "_clean" if clean else ""
    return root / "predictions" / f"seed_{seed}_condition_{condition:03d}{suffix}.npz"


def _condition_index(summary: dict[str, Any], rate: int) -> int:
    conditions = summary.get("conditions", [])
    matches = [
        index + 1
        for index, condition in enumerate(conditions)
        if int(condition["afe"]["adc_bits"]) == BITS
    ]
    if len(matches) != 1 or len(conditions) != 1:
        raise ValueError(f"expected one {BITS}-bit condition at {rate} Hz")
    afe = conditions[matches[0] - 1]["afe"]
    if not np.isclose(float(afe["full_scale_v"]), FULL_SCALE_V):
        raise ValueError(f"{rate} Hz run did not use the 5 mV ADC half-range")
    if int(afe["analog_fs"]) != rate or int(afe["fs_out"]) != rate:
        raise ValueError(f"{rate} Hz run has a mismatched AFE sample rate")
    if not np.isclose(float(afe["gain"]), 1.0):
        raise ValueError(f"{rate} Hz run did not use unity gain")
    return matches[0]


def _validate_summaries(
    summaries: dict[str, dict[str, Any]],
) -> list[int]:
    expected = {"100hz": 100, "500hz": 500}
    seeds = [int(seed) for seed in summaries["100hz"].get("model_seeds", [])]
    if seeds != MODEL_SEEDS:
        raise ValueError(f"unexpected model seeds: {seeds}")
    reference_ids = None
    for name, rate in expected.items():
        summary = summaries[name]
        data = summary["data"]
        if int(data["test_fold"]) != 10 or int(data["records"]) != EXPECTED_RECORDS:
            raise ValueError(f"{name} is not the official 2,158-record fold-10 test set")
        if int(data["sampling_rate"]) != rate:
            raise ValueError(f"{name} summary has the wrong sampling rate")
        if [int(seed) for seed in summary["model_seeds"]] != seeds:
            raise ValueError(f"{name} has different model seeds")
        ids = np.asarray(data["record_ids"], dtype=str)
        if ids.size != EXPECTED_RECORDS:
            raise ValueError(f"{name} summary has an unexpected record-ID count")
        if reference_ids is None:
            reference_ids = ids
        elif not np.array_equal(reference_ids, ids):
            raise ValueError("100 Hz and 500 Hz summaries have different record order")
        _condition_index(summary, rate)
    return seeds


def _validate_clean_predictions(
    path: Path, summary: dict[str, Any]
) -> dict[str, int | bool]:
    with np.load(path, allow_pickle=False) as prediction:
        record_ids = prediction["record_ids"].astype(str)
        patient_ids = prediction["patient_ids"]
        labels = prediction["labels"]
    matches = np.array_equal(record_ids, np.asarray(summary["data"]["record_ids"], dtype=str))
    patients = int(np.unique(patient_ids).size)
    if not matches or len(record_ids) != EXPECTED_RECORDS:
        raise ValueError(f"clean predictions do not align with {path}")
    if labels.shape[0] != EXPECTED_RECORDS or patients != EXPECTED_PATIENTS:
        raise ValueError(f"unexpected clean-prediction cohort in {path}")
    return {
        "records": int(len(record_ids)),
        "patients": patients,
        "record_ids_match_summary": matches,
    }


def _classify(interval: dict[str, Any]) -> dict[str, Any]:
    margin = 0.01 * interval["first_macro_auroc"]
    low, high = interval["ci95"]
    status = (
        "within"
        if low >= -margin and high <= margin
        else "below"
        if high < -margin
        else "above"
        if low > margin
        else "inconclusive"
    )
    return {
        **interval,
        "relative_1_percent_margin": margin,
        "relative_1_percent_margin_pp": margin * 100,
        "status": status,
    }


def _clip_summary(data_dir: Path, cache_dir: Path, rate: int) -> dict[str, Any]:
    data = load_ptbxl(
        data_dir,
        "II",
        rate,
        10.0,
        cache_dir=cache_dir,
        cache_mode="read",
    )
    test = data.folds == 10
    signals = data.signals_v[test]
    lsb = 2 * FULL_SCALE_V / (2**BITS)
    clipped = (signals < -FULL_SCALE_V) | (signals >= FULL_SCALE_V - lsb)
    patients = int(np.unique(data.patient_ids[test]).size)
    if signals.shape[0] != EXPECTED_RECORDS or patients != EXPECTED_PATIENTS:
        raise ValueError(f"unexpected PTB-XL fold-10 data loaded at {rate} Hz")
    return {
        "records": int(signals.shape[0]),
        "patients": patients,
        "clipped_sample_fraction": float(clipped.mean()),
        "clipped_record_fraction": float(clipped.any(axis=1).mean()),
    }


def run(
    root_100hz: Path,
    root_500hz: Path,
    data_dir: Path,
    cache_100hz: Path,
    cache_500hz: Path,
    *,
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    roots = {"100hz": root_100hz, "500hz": root_500hz}
    summaries = {name: _load_summary(root) for name, root in roots.items()}
    seeds = _validate_summaries(summaries)
    condition_indices = {
        name: _condition_index(summaries[name], rate)
        for name, rate in (("100hz", 100), ("500hz", 500))
    }

    clean_paths: dict[tuple[str, int], Path] = {}
    bit_paths: dict[tuple[str, int], Path] = {}
    alignment: dict[str, dict[str, dict[str, int | bool]]] = {
        "100hz": {},
        "500hz": {},
    }
    within_rate: dict[str, Any] = {}
    for rate_index, name in enumerate(("100hz", "500hz")):
        summary = summaries[name]
        root = roots[name]
        seed_results: dict[str, Any] = {}
        for seed_index, model_seed in enumerate(seeds):
            clean_path = _prediction_path(root, model_seed, 0, clean=True)
            bit_path = _prediction_path(root, model_seed, condition_indices[name])
            clean_alignment = _validate_clean_predictions(clean_path, summary)
            alignment[name][str(model_seed)] = clean_alignment
            clean_paths[(name, model_seed)] = clean_path
            bit_paths[(name, model_seed)] = bit_path
            interval = compare(
                clean_path,
                bit_path,
                replicates,
                seed + rate_index * 100_000 + seed_index * 100 + BITS,
            )
            seed_results[str(model_seed)] = _classify(interval)
        within_rate[name] = {
            "seed_results": seed_results,
            "all_seeds_within_margin": all(
                result["status"] == "within" for result in seed_results.values()
            ),
            "all_seeds_below_margin": all(
                result["status"] == "below" for result in seed_results.values()
            ),
        }

    cross_rate = {}
    for seed_index, model_seed in enumerate(seeds):
        cross_rate[str(model_seed)] = compare(
            bit_paths[("100hz", model_seed)],
            bit_paths[("500hz", model_seed)],
            replicates,
            seed + 200_000 + seed_index,
        )

    clipping = {
        "100hz": _clip_summary(data_dir, cache_100hz, 100),
        "500hz": _clip_summary(data_dir, cache_500hz, 500),
    }
    return {
        "method": "paired patient-cluster percentile bootstrap",
        "metric": "macro AUROC",
        "confidence_level": 0.95,
        "replicates_per_comparison": replicates,
        "bootstrap_seed": seed,
        "bits": BITS,
        "input_gain_v_per_v": 1.0,
        "adc_half_range_mv": FULL_SCALE_V * 1000,
        "input_referred_step_uv": 2 * FULL_SCALE_V * 1_000_000 / (2**BITS),
        "test_fold": 10,
        "records": EXPECTED_RECORDS,
        "patients": EXPECTED_PATIENTS,
        "model_seeds": seeds,
        "within_rate": within_rate,
        "cross_rate_500hz_minus_100hz": cross_rate,
        "clipping": clipping,
        "alignment": alignment,
        "interpretation": (
            "Each seed-specific interval compares 7-bit quantization with the "
            "matching clean model. The three model seeds share the same patients "
            "and are not independent test sets. The 1% margin applies to clean "
            "macro AUROC separately at each sample rate."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root-100hz", type=Path, required=True)
    parser.add_argument("--root-500hz", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--cache-100hz", type=Path, required=True)
    parser.add_argument("--cache-500hz", type=Path, required=True)
    parser.add_argument("--replicates", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.replicates < 1:
        parser.error("--replicates must be positive")
    result = run(
        args.root_100hz,
        args.root_500hz,
        args.data_dir,
        args.cache_100hz,
        args.cache_500hz,
        replicates=args.replicates,
        seed=args.seed,
    )
    payload = json.dumps(result, indent=2, allow_nan=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(payload + "\n", encoding="utf-8")
    print("RESULT_JSON_BEGIN", flush=True)
    print(payload, flush=True)
    print("RESULT_JSON_END", flush=True)


if __name__ == "__main__":
    main()