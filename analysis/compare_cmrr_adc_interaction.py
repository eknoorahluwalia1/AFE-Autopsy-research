"""Analyze the paired CMRR-by-electrode-mismatch-by-ADC interaction sweep."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

import numpy as np

from analysis.compare_cmrr_mismatch_bootstrap import (
    _auc_draws,
    _interval,
    _load_prediction,
    _validate_pair,
)

EXPECTED_CMRR_DB = (60.0, 80.0, 100.0, 120.0)
EXPECTED_Z_B_OHM = (1_000.0, 10_000.0, 100_000.0)
EXPECTED_ADC_BITS = (6, 8, 16)
SEVERE = (60.0, 100_000.0)
REFERENCE = (120.0, 1_000.0)


def _load_sweep(sweep_root: Path) -> tuple[dict[str, Any], dict[tuple[float, float, int], int]]:
    progress = json.loads((sweep_root / "progress.json").read_text(encoding="utf-8"))
    if progress.get("complete") is not True:
        raise ValueError("sweep progress does not say complete: true")
    summary = json.loads((sweep_root / "summary.json").read_text(encoding="utf-8"))
    if int(summary["data"]["test_fold"]) != 10 or int(summary["data"]["records"]) != 2_158:
        raise ValueError("expected 2,158 labeled records from official PTB-XL fold 10")

    conditions: dict[tuple[float, float, int], int] = {}
    for index, condition in enumerate(summary["conditions"], start=1):
        afe = condition["afe"]
        key = (float(afe["cmrr_db"]), float(afe["z_b_ohm"]), int(afe["adc_bits"]))
        if key in conditions:
            raise ValueError(f"duplicate sweep condition {key}")
        if float(afe["z_a_ohm"]) != 1_000.0:
            raise ValueError("expected z_a_ohm to remain fixed at 1 kOhm")
        if float(afe["full_scale_v"]) != 0.005:
            raise ValueError("expected input-referred ADC full scale of +/-5 mV")
        if float(afe["mains_amp_v"]) != 0.1:
            raise ValueError("expected 100 mV common-mode mains amplitude")
        conditions[key] = index

    expected = {
        (cmrr, impedance, bits)
        for cmrr in EXPECTED_CMRR_DB
        for impedance in EXPECTED_Z_B_OHM
        for bits in EXPECTED_ADC_BITS
    }
    if set(conditions) != expected:
        raise ValueError("summary does not contain the configured 4 by 3 by 3 grid")
    return summary, conditions


def _grid_auc(
    summary: dict[str, Any], model_seeds: list[int]
) -> dict[str, dict[str, float]]:
    values = {str(seed): {} for seed in model_seeds}
    for condition in summary["conditions"]:
        afe = condition["afe"]
        label = (
            f"cmrr_{float(afe['cmrr_db']):g}_z_b_{float(afe['z_b_ohm']):g}"
            f"_adc_{int(afe['adc_bits'])}"
        )
        runs = {int(run["model_seed"]): run for run in condition["runs"]}
        if set(runs) != set(model_seeds):
            raise ValueError(f"condition {label} does not contain all model seeds")
        for model_seed in model_seeds:
            value = runs[model_seed]["test"]["macro_auroc"]
            if value is None:
                raise ValueError(f"condition {label}, seed {model_seed} has no macro AUROC")
            values[str(model_seed)][label] = float(value)
    return values


def analyze(
    sweep_root: Path,
    *,
    replicates: int = 4_000,
    bootstrap_seed: int = 20_261_211,
) -> dict[str, Any]:
    summary, condition_indices = _load_sweep(sweep_root)
    model_seeds = [int(seed) for seed in summary["model_seeds"]]
    if model_seeds != [0, 1, 2]:
        raise ValueError(f"expected baseline model seeds [0, 1, 2], found {model_seeds}")
    grid_values = _grid_auc(summary, model_seeds)
    prediction_dir = sweep_root / "predictions"
    seed_results: dict[str, Any] = {}

    for seed_index, model_seed in enumerate(model_seeds):
        conditions: dict[str, dict[str, np.ndarray]] = {}
        for name, (cmrr, impedance) in (("severe", SEVERE), ("reference", REFERENCE)):
            for bits in EXPECTED_ADC_BITS:
                index = condition_indices[(cmrr, impedance, bits)]
                prediction = _load_prediction(
                    prediction_dir / f"seed_{model_seed}_condition_{index:03d}.npz"
                )
                if (
                    prediction["record_ids"].astype(int).tolist()
                    != summary["data"]["record_ids"]
                ):
                    raise ValueError(
                        f"seed {model_seed}, {name}, {bits}-bit IDs disagree with summary"
                    )
                conditions[f"{name}_adc_{bits}"] = prediction

        reference_prediction = next(iter(conditions.values()))
        for prediction in conditions.values():
            _validate_pair(reference_prediction, prediction)

        points, draws, valid = _auc_draws(
            conditions, replicates, bootstrap_seed + seed_index
        )
        primary_draws = (
            draws["severe_adc_8"]
            - draws["severe_adc_16"]
            - draws["reference_adc_8"]
            + draws["reference_adc_16"]
        )
        primary_point = (
            points["severe_adc_8"]
            - points["severe_adc_16"]
            - points["reference_adc_8"]
            + points["reference_adc_16"]
        )
        six_bit_draws = (
            draws["severe_adc_6"]
            - draws["severe_adc_16"]
            - draws["reference_adc_6"]
            + draws["reference_adc_16"]
        )
        six_bit_point = (
            points["severe_adc_6"]
            - points["severe_adc_16"]
            - points["reference_adc_6"]
            + points["reference_adc_16"]
        )

        seed_results[str(model_seed)] = {
            "primary_8_vs_16_difference_in_differences": _interval(
                primary_draws, primary_point
            ),
            "secondary_6_vs_16_difference_in_differences": _interval(
                six_bit_draws, six_bit_point
            ),
            "macro_auroc_at_severe_condition": {
                str(bits): points[f"severe_adc_{bits}"] for bits in EXPECTED_ADC_BITS
            },
            "macro_auroc_at_reference_condition": {
                str(bits): points[f"reference_adc_{bits}"] for bits in EXPECTED_ADC_BITS
            },
            "valid_bootstrap_replicates": valid,
            "patient_clusters": int(np.unique(reference_prediction["patient_ids"]).size),
            "bootstrap_seed": bootstrap_seed + seed_index,
        }

    grid_summary = []
    labels = sorted(grid_values[str(model_seeds[0])])
    for label in labels:
        per_seed = [grid_values[str(model_seed)][label] for model_seed in model_seeds]
        grid_summary.append(
            {
                "condition": label,
                "macro_auroc_by_seed": {
                    str(model_seed): grid_values[str(model_seed)][label]
                    for model_seed in model_seeds
                },
                "mean_macro_auroc": float(mean(per_seed)),
                "population_sd_across_model_seeds": float(pstdev(per_seed)),
            }
        )

    return {
        "experiment": "simulated CMRR by electrode mismatch by ADC resolution interaction",
        "metric": "macro AUROC",
        "effect_scale": "percentage points",
        "test_fold": 10,
        "records": 2_158,
        "model_seeds": model_seeds,
        "condition_grid": {
            "cmrr_db": list(EXPECTED_CMRR_DB),
            "z_a_ohm": 1_000,
            "z_b_ohm": list(EXPECTED_Z_B_OHM),
            "adc_bits": list(EXPECTED_ADC_BITS),
            "mains_amp_v": 0.1,
            "full_scale_v": 0.005,
        },
        "primary_contrast": (
            "(AUROC_8bit - AUROC_16bit) at CMRR 60 dB and z_b 100 kOhm, "
            "minus the same ADC contrast at CMRR 120 dB and z_b 1 kOhm"
        ),
        "sign_interpretation": (
            "A negative primary contrast means the 8-bit versus 16-bit AUROC gap "
            "is more unfavorable under the severe simulated CMRR and mismatch condition."
        ),
        "interval_method": (
            "paired patient-cluster percentile bootstrap, applied separately by model seed"
        ),
        "confidence_level": 0.95,
        "replicates_requested": replicates,
        "multiple_comparison_note": (
            "The 8-versus-16-bit contrast is the primary contrast. The 6-versus-16-bit "
            "contrast and 36-cell grid are exploratory; no multiplicity adjustment is applied."
        ),
        "results_by_model_seed": seed_results,
        "grid_descriptive": grid_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replicates", type=int, default=4_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20_261_211)
    args = parser.parse_args()
    result = analyze(
        args.sweep_root,
        replicates=args.replicates,
        bootstrap_seed=args.bootstrap_seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    for seed, values in result["results_by_model_seed"].items():
        interval = values["primary_8_vs_16_difference_in_differences"]
        print(
            f"seed={seed} 8-vs-16 DiD={interval['difference_pp']:.3f} pp "
            f"95% CI [{interval['ci95_pp'][0]:.3f}, {interval['ci95_pp'][1]:.3f}]"
        )
    print(f"Saved analysis to {args.output}")


if __name__ == "__main__":
    main()
