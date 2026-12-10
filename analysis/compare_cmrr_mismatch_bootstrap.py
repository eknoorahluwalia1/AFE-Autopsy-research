"""Compare CMRR and electrode-mismatch predictions with clean and 6-bit baselines."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from analysis.patient_bootstrap import (
    _weighted_macro_auc,
    _WeightedBinaryAUC,
    macro_auc,
)


def _load_prediction(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        required = {"patient_ids", "record_ids", "labels", "predictions"}
        if not required.issubset(data.files):
            raise ValueError(f"{path} must contain {sorted(required)}")
        arrays = {key: data[key] for key in required}
    if arrays["labels"].shape != arrays["predictions"].shape:
        raise ValueError(f"label and prediction shapes do not match in {path}")
    if arrays["labels"].ndim != 2 or len(arrays["patient_ids"]) != len(arrays["labels"]):
        raise ValueError(f"{path} must contain aligned record-level arrays")
    return arrays


def _validate_pair(reference: dict[str, np.ndarray], candidate: dict[str, np.ndarray]) -> None:
    for key in ("patient_ids", "record_ids", "labels"):
        if not np.array_equal(reference[key], candidate[key]):
            raise ValueError(f"predictions disagree on {key}")


def _interval(values: np.ndarray, point: float) -> dict[str, Any]:
    lower, upper = np.percentile(values, [2.5, 97.5])
    return {
        "difference": float(point),
        "difference_pp": float(point * 100),
        "ci95": [float(lower), float(upper)],
        "ci95_pp": [float(lower * 100), float(upper * 100)],
    }


def _auc_draws(
    conditions: dict[str, dict[str, np.ndarray]], replicates: int, seed: int
) -> tuple[dict[str, float], dict[str, np.ndarray], int]:
    first = next(iter(conditions.values()))
    patient_ids = first["patient_ids"]
    labels = first["labels"]
    unique_patients, patient_index = np.unique(patient_ids, return_inverse=True)
    class_indices = [
        index for index in range(labels.shape[1]) if np.unique(labels[:, index]).size == 2
    ]
    if not class_indices:
        raise ValueError("fold 10 contains no label with positive and negative records")

    auc_specs = {
        name: [
            _WeightedBinaryAUC(labels[:, index], arrays["predictions"][:, index])
            for index in class_indices
        ]
        for name, arrays in conditions.items()
    }
    points = {
        name: macro_auc(labels, arrays["predictions"])
        for name, arrays in conditions.items()
    }
    samples = {name: np.empty(replicates, dtype=float) for name in conditions}
    rng = np.random.default_rng(seed)
    valid = 0
    for _draw in range(replicates):
        sampled = rng.integers(0, len(unique_patients), size=len(unique_patients))
        patient_weights = np.bincount(sampled, minlength=len(unique_patients))
        record_weights = patient_weights[patient_index]
        try:
            current = {
                name: _weighted_macro_auc(specs, record_weights)
                for name, specs in auc_specs.items()
            }
        except ValueError:
            continue
        for name, auc in current.items():
            samples[name][valid] = auc
        valid += 1
    if valid == 0:
        raise ValueError("all patient-cluster bootstrap draws were invalid")
    return points, {name: values[:valid] for name, values in samples.items()}, valid


def compare(
    sweep_root: Path,
    adc_root: Path,
    *,
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    summary_path = sweep_root / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    progress = json.loads((sweep_root / "progress.json").read_text(encoding="utf-8"))
    if progress.get("complete") is not True:
        raise ValueError("CMRR sweep progress does not say complete: true")
    if int(summary["data"]["test_fold"]) != 10 or int(summary["data"]["records"]) != 2158:
        raise ValueError("expected 2,158 labeled records from official PTB-XL fold 10")
    model_seeds = [int(value) for value in summary["model_seeds"]]

    condition_indices: dict[tuple[float, float], int] = {}
    mains_amplitudes: set[float] = set()
    for index, condition in enumerate(summary["conditions"], start=1):
        afe = condition["afe"]
        key = (float(afe["cmrr_db"]), float(afe["z_b_ohm"]))
        mains_amplitudes.add(float(afe["mains_amp_v"]))
        if key in condition_indices:
            raise ValueError(f"duplicate CMRR and mismatch setting {key}")
        condition_indices[key] = index
    expected = {
        (cmrr, impedance)
        for cmrr in (60.0, 80.0, 100.0, 120.0)
        for impedance in (1_000.0, 10_000.0, 100_000.0)
    }
    if set(condition_indices) != expected:
        raise ValueError("summary does not contain the configured 4 by 3 CMRR sweep")
    if len(mains_amplitudes) != 1:
        raise ValueError("all CMRR conditions must use the same mains amplitude")
    mains_amp_v = mains_amplitudes.pop()

    adc_summary = json.loads((adc_root / "summary.json").read_text(encoding="utf-8"))
    if adc_summary["data"]["record_ids"] != summary["data"]["record_ids"]:
        raise ValueError("ADC and CMRR summaries use different fold-10 record orders")

    seed_results: dict[str, Any] = {}
    for seed_index, model_seed in enumerate(model_seeds):
        prediction_dir = sweep_root / "predictions"
        clean = _load_prediction(
            prediction_dir / f"seed_{model_seed}_condition_000_clean.npz"
        )
        if clean["record_ids"].astype(int).tolist() != summary["data"]["record_ids"]:
            raise ValueError(f"seed {model_seed} clean predictions disagree with the summary")
        adc_6bit = _load_prediction(
            adc_root / "predictions" / f"seed_{model_seed}_condition_001.npz"
        )
        _validate_pair(clean, adc_6bit)
        conditions = {"clean": clean, "adc_6bit": adc_6bit}
        for key, index in condition_indices.items():
            prediction = _load_prediction(
                prediction_dir / f"seed_{model_seed}_condition_{index:03d}.npz"
            )
            _validate_pair(clean, prediction)
            conditions[f"cmrr_{key[0]:g}_z_b_{key[1]:g}"] = prediction

        points, draws, valid = _auc_draws(
            conditions, replicates, seed + seed_index
        )
        clean_auc = points["clean"]
        condition_results = {}
        for key, index in condition_indices.items():
            name = f"cmrr_{key[0]:g}_z_b_{key[1]:g}"
            clean_drop = draws["clean"] - draws[name]
            adc_contrast = draws["adc_6bit"] - draws[name]
            clean_drop_point = clean_auc - points[name]
            adc_drop_point = points["adc_6bit"] - points[name]
            condition_results[name] = {
                "condition_index": index,
                "cmrr_db": key[0],
                "z_b_ohm": key[1],
                "macro_auroc": points[name],
                "macro_auroc_drop_vs_clean_pp": (clean_auc - points[name]) * 100,
                "drop_vs_clean_ci95": _interval(clean_drop, clean_drop_point),
                "cmrr_drop_minus_6bit_drop_ci95": _interval(
                    adc_contrast, adc_drop_point
                ),
            }

        mismatch_effects: dict[str, dict[str, np.ndarray]] = {}
        mismatch_results = {}
        for cmrr in (60.0, 80.0, 100.0, 120.0):
            matched_name = f"cmrr_{cmrr:g}_z_b_1000"
            effects = {}
            for impedance in (10_000.0, 100_000.0):
                name = f"cmrr_{cmrr:g}_z_b_{impedance:g}"
                difference = draws[name] - draws[matched_name]
                effects[str(int(impedance))] = difference
                mismatch_results[f"cmrr_{cmrr:g}_z_b_{impedance:g}_minus_matched"] = {
                    "matched_macro_auroc": points[matched_name],
                    "mismatched_macro_auroc": points[name],
                    "mismatch_minus_matched_ci95": _interval(
                        difference, points[name] - points[matched_name]
                    ),
                }
            mismatch_effects[str(int(cmrr))] = effects

        interaction_results = {}
        for cmrr in (60, 80, 100):
            for impedance in (10_000, 100_000):
                current = mismatch_effects[str(cmrr)][str(impedance)]
                reference = mismatch_effects["120"][str(impedance)]
                interaction_results[
                    f"cmrr_{cmrr}_vs_120_z_b_{impedance}"
                ] = {
                    "lower_cmrr_mismatch_penalty_minus_120db_penalty_ci95": _interval(
                        current - reference,
                        (points[f"cmrr_{cmrr}_z_b_{impedance}"]
                         - points[f"cmrr_{cmrr}_z_b_1000"])
                        - (points[f"cmrr_120_z_b_{impedance}"]
                           - points["cmrr_120_z_b_1000"]),
                    )
                }

        seed_results[str(model_seed)] = {
            "clean_macro_auroc": clean_auc,
            "adc_6bit_macro_auroc": points["adc_6bit"],
            "conditions_vs_clean_and_6bit": condition_results,
            "mismatch_penalty_within_each_cmrr": mismatch_results,
            "cmrr_by_mismatch_interaction_vs_120db": interaction_results,
            "valid_bootstrap_replicates": valid,
            "patient_clusters": int(np.unique(clean["patient_ids"]).size),
            "bootstrap_seed": seed + seed_index,
        }

    return {
        "experiment": "paired CMRR by electrode impedance mismatch",
        "metric": "macro AUROC",
        "contrast_scale": "percentage points",
        "confidence_level": 0.95,
        "bootstrap_method": "paired patient-cluster percentile bootstrap",
        "replicates_requested": replicates,
        "test_fold": 10,
        "records": 2158,
        "model_seeds": model_seeds,
        "condition_grid": {
            "cmrr_db": [60, 80, 100, 120],
            "z_b_ohm": [1000, 10000, 100000],
            "mains_amp_v": mains_amp_v,
        },
        "interpretation": (
            "Seed intervals share fold-10 patients and are reported separately. "
            "A positive CMRR-drop-minus-6-bit-drop difference means the CMRR "
            "condition has the larger AUROC drop."
        ),
        "seeds": seed_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep-root", type=Path, required=True)
    parser.add_argument("--adc-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replicates", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20261210)
    args = parser.parse_args()
    if args.replicates < 1:
        parser.error("--replicates must be positive")
    result = compare(
        args.sweep_root,
        args.adc_root,
        replicates=args.replicates,
        seed=args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
