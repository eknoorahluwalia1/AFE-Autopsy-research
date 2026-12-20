"""Evaluate a simulated ADC-input analog-noise stress sweep."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np
import recorded_noise_afe_adc_interaction as core

from train_baseline import _atomic_json_write

DEFAULT_ASSIGNMENTS = [20261209, 20261210, 20261211, 20261212, 20261213]
DEFAULT_SOURCES = ["bw", "em", "ma"]
DEFAULT_NOISE_RMS_UV = [0.0, 1.0, 4.0, 16.0, 64.0]
REFERENCE_NOISE_RMS_UV = 0.0
AUROC_MARGIN_PP = 0.853


def _noise_slug(value_uv: float) -> str:
    return f"{value_uv:g}uv".replace(".", "p")


def _interval_pp(values: np.ndarray) -> list[float]:
    finite = values[np.isfinite(values)]
    if not finite.size:
        raise ValueError("no valid patient-bootstrap draws")
    return (100.0 * np.percentile(finite, [2.5, 97.5])).tolist()


def _load_bundle(
    predictions_root: Path,
    noise_rms_uv: float,
    assignment_seed: int,
    source: str,
    model_seed: int,
) -> dict[str, dict[str, np.ndarray]]:
    noise_root = predictions_root / _noise_slug(noise_rms_uv)
    clean_root = noise_root / "clean"
    noisy_root = noise_root / f"assignment_{assignment_seed}"
    prefix = f"seed_{model_seed}"
    return {
        "clean": core._load(clean_root / f"{prefix}_raw.npz"),
        "chain_clean": core._load(clean_root / f"{prefix}_chain.npz"),
        "noisy": core._load(noisy_root / f"{prefix}_{source}_raw.npz"),
        "chain_noisy": core._load(noisy_root / f"{prefix}_{source}_chain.npz"),
    }


def _paired_noise_bootstrap(
    bundles: dict[float, dict[str, dict[str, np.ndarray]]],
    noise_levels_uv: list[float],
    *,
    replicates: int,
    seed: int,
) -> dict[float, dict[str, Any]]:
    """Compare noise-level interactions with one shared patient resample."""
    reference = bundles[REFERENCE_NOISE_RMS_UV]
    clean = reference["clean"]
    for noise_rms_uv in noise_levels_uv:
        current = bundles[noise_rms_uv]
        for key in ("clean", "chain_clean", "noisy", "chain_noisy"):
            core._check_aligned(clean, current[key])

    labels = clean["labels"]
    patient_ids = clean["patient_ids"]
    unique_patients, patient_index = np.unique(patient_ids, return_inverse=True)
    class_indices = [
        index
        for index in range(labels.shape[1])
        if np.unique(labels[:, index]).size == 2
    ]

    predictions: dict[float, dict[str, np.ndarray]] = {
        noise_rms_uv: {
            key: bundles[noise_rms_uv][key]["predictions"]
            for key in ("clean", "chain_clean", "noisy", "chain_noisy")
        }
        for noise_rms_uv in noise_levels_uv
    }
    auc_specs = {
        noise_rms_uv: {
            key: [
                core._WeightedBinaryAUC(labels[:, class_index], values[:, class_index])
                for class_index in class_indices
            ]
            for key, values in predictions[noise_rms_uv].items()
        }
        for noise_rms_uv in noise_levels_uv
    }

    point_interactions_auc: dict[float, float] = {}
    point_interactions_f1: dict[float, float] = {}
    for noise_rms_uv in noise_levels_uv:
        values = predictions[noise_rms_uv]
        auc = {key: core.macro_auc(labels, scores) for key, scores in values.items()}
        f1 = {key: core._macro_f1(labels, scores) for key, scores in values.items()}
        point_interactions_auc[noise_rms_uv] = (
            auc["chain_noisy"] - auc["noisy"] - auc["chain_clean"] + auc["clean"]
        )
        point_interactions_f1[noise_rms_uv] = (
            f1["chain_noisy"] - f1["noisy"] - f1["chain_clean"] + f1["clean"]
        )

    draws_auc = np.full((replicates, len(noise_levels_uv)), np.nan, dtype=np.float64)
    draws_f1 = np.full_like(draws_auc, np.nan)
    rng = np.random.default_rng(seed)
    for draw in range(replicates):
        sampled_patients = rng.integers(
            0, len(unique_patients), size=len(unique_patients)
        )
        patient_weights = np.bincount(sampled_patients, minlength=len(unique_patients))
        record_weights = patient_weights[patient_index]
        try:
            for index, noise_rms_uv in enumerate(noise_levels_uv):
                current = predictions[noise_rms_uv]
                auc = {
                    key: core._weighted_macro_auc(specs, record_weights)
                    for key, specs in auc_specs[noise_rms_uv].items()
                }
                draws_auc[draw, index] = (
                    auc["chain_noisy"]
                    - auc["noisy"]
                    - auc["chain_clean"]
                    + auc["clean"]
                )
                f1 = {
                    key: core._macro_f1(labels, scores, record_weights)
                    for key, scores in current.items()
                }
                draws_f1[draw, index] = (
                    f1["chain_noisy"] - f1["noisy"] - f1["chain_clean"] + f1["clean"]
                )
        except ValueError:
            draws_auc[draw, :] = np.nan
            draws_f1[draw, :] = np.nan

    reference_index = noise_levels_uv.index(REFERENCE_NOISE_RMS_UV)
    differences_auc = draws_auc - draws_auc[:, [reference_index]]
    differences_f1 = draws_f1 - draws_f1[:, [reference_index]]
    output: dict[float, dict[str, Any]] = {}
    for index, noise_rms_uv in enumerate(noise_levels_uv):
        output[noise_rms_uv] = {
            "auroc_interaction_pp": 100.0 * point_interactions_auc[noise_rms_uv],
            "auroc_interaction_shared_bootstrap_ci95_pp": _interval_pp(draws_auc[:, index]),
            "auroc_change_vs_zero_noise_pp": 100.0
            * (
                point_interactions_auc[noise_rms_uv]
                - point_interactions_auc[REFERENCE_NOISE_RMS_UV]
            ),
            "auroc_change_vs_zero_noise_ci95_pp": _interval_pp(
                differences_auc[:, index]
            ),
            "macro_f1_interaction_pp": 100.0 * point_interactions_f1[noise_rms_uv],
            "macro_f1_interaction_shared_bootstrap_ci95_pp": _interval_pp(
                draws_f1[:, index]
            ),
            "macro_f1_change_vs_zero_noise_pp": 100.0
            * (
                point_interactions_f1[noise_rms_uv]
                - point_interactions_f1[REFERENCE_NOISE_RMS_UV]
            ),
            "macro_f1_change_vs_zero_noise_ci95_pp": _interval_pp(
                differences_f1[:, index]
            ),
            "valid_bootstrap_replicates": int(
                np.count_nonzero(np.isfinite(draws_auc[:, index]))
            ),
            "bootstrap_seed": int(seed),
        }
    return output


def _check_reference_reproduction(
    result: dict[str, Any], reference: dict[str, Any]
) -> float:
    if result.get("assignments") != reference.get("assignments"):
        raise ValueError("zero-noise result did not reproduce the reference assignments")
    for key in ("records", "patients", "model_seeds", "sources", "assignment_seeds"):
        if result.get(key) != reference.get(key):
            raise ValueError(f"zero-noise result differs from reference in {key}")
    current_rows = {
        (row["assignment_seed"], row["source"], row["model_seed"]): row
        for row in result["assignment_results"]
    }
    reference_rows = {
        (row["assignment_seed"], row["source"], row["model_seed"]): row
        for row in reference["assignment_results"]
    }
    if current_rows.keys() != reference_rows.keys():
        raise ValueError("zero-noise result has a different assignment/source/model grid")
    max_error = 0.0
    for key, current in current_rows.items():
        previous = reference_rows[key]
        for field in (
            "auroc_interaction_pp",
            "auroc_interaction_ci95_pp",
            "macro_f1_interaction_pp",
            "macro_f1_interaction_ci95_pp",
        ):
            current_values = np.asarray(current[field], dtype=np.float64)
            reference_values = np.asarray(previous[field], dtype=np.float64)
            if current_values.shape != reference_values.shape:
                raise ValueError(f"zero-noise reference field {field} has a different shape")
            max_error = max(
                max_error,
                float(np.max(np.abs(current_values - reference_values))),
            )
    if max_error > 1e-8:
        raise ValueError(f"zero-noise result failed reference reproduction: {max_error:.3g}")
    return max_error


def _summarize(
    interaction_rows: list[dict[str, Any]],
    paired_rows: list[dict[str, Any]],
    assignment_rows: list[dict[str, Any]],
    noise_levels_uv: list[float],
) -> list[dict[str, Any]]:
    summaries = []
    for noise_rms_uv in noise_levels_uv:
        range_rows = [
            row for row in interaction_rows if row["added_analog_noise_rms_uv"] == noise_rms_uv
        ]
        change_rows = [
            row for row in paired_rows if row["added_analog_noise_rms_uv"] == noise_rms_uv
        ]
        condition_rows = [
            row for row in assignment_rows if row["added_analog_noise_rms_uv"] == noise_rms_uv
        ]
        interactions = np.asarray(
            [row["auroc_interaction_pp"] for row in range_rows], dtype=np.float64
        )
        interaction_lowers = np.asarray(
            [row["auroc_interaction_shared_bootstrap_ci95_pp"][0] for row in range_rows],
            dtype=np.float64,
        )
        interaction_uppers = np.asarray(
            [row["auroc_interaction_shared_bootstrap_ci95_pp"][1] for row in range_rows],
            dtype=np.float64,
        )
        changes = np.asarray(
            [row["auroc_change_vs_zero_noise_pp"] for row in change_rows],
            dtype=np.float64,
        )
        change_lowers = np.asarray(
            [row["auroc_change_vs_zero_noise_ci95_pp"][0] for row in change_rows],
            dtype=np.float64,
        )
        change_uppers = np.asarray(
            [row["auroc_change_vs_zero_noise_ci95_pp"][1] for row in change_rows],
            dtype=np.float64,
        )
        summaries.append(
            {
                "added_analog_noise_rms_uv": noise_rms_uv,
                "adc_lsb_uv": float(
                    1_000_000.0
                    * 2.0
                    * core.ADC_FULL_SCALE_V
                    / (2**core.ADC_BITS)
                ),
                "quantization_noise_rms_uv": float(
                    1_000_000.0
                    * (2.0 * core.ADC_FULL_SCALE_V / (2**core.ADC_BITS))
                    / np.sqrt(12.0)
                ),
                "condition_count": len(range_rows),
                "mean_auroc_interaction_pp": float(mean(interactions)),
                "interaction_point_range_pp": [
                    float(np.min(interactions)),
                    float(np.max(interactions)),
                ],
                "interaction_intervals_excluding_zero": int(
                    np.count_nonzero((interaction_lowers > 0) | (interaction_uppers < 0))
                ),
                "mean_auroc_change_vs_zero_noise_pp": float(mean(changes)),
                "change_point_range_pp": [float(np.min(changes)), float(np.max(changes))],
                "change_intervals_excluding_zero": int(
                    np.count_nonzero((change_lowers > 0) | (change_uppers < 0))
                ),
                "change_intervals_with_endpoints_outside_1pct_margin": int(
                    np.count_nonzero(
                        (change_lowers < -AUROC_MARGIN_PP)
                        | (change_uppers > AUROC_MARGIN_PP)
                    )
                ),
                "max_clean_clipped_fraction": max(
                    row["adc_clipped_fraction_clean"] for row in condition_rows
                ),
                "max_noisy_clipped_fraction": max(
                    row["adc_clipped_fraction_noisy"] for row in condition_rows
                ),
            }
        )
    return summaries


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    if not args.noise_rms_uv or len(set(args.noise_rms_uv)) != len(args.noise_rms_uv):
        raise ValueError("--noise-rms-uv must contain distinct values")
    if any(not np.isfinite(value) or value < 0 for value in args.noise_rms_uv):
        raise ValueError("--noise-rms-uv values must be non-negative and finite")
    if REFERENCE_NOISE_RMS_UV not in args.noise_rms_uv:
        raise ValueError("--noise-rms-uv must include the zero-noise reference")
    if len(set(args.assignment_seeds)) != len(args.assignment_seeds):
        raise ValueError("--assignment-seeds must be distinct")
    if len(set(args.sources)) != len(args.sources) or not args.sources:
        raise ValueError("--sources must be non-empty and contain no duplicates")

    reference_results = json.loads(args.reference_results.read_text(encoding="utf-8"))
    noise_unit = np.random.default_rng(args.noise_seed).standard_normal(
        (int(reference_results["records"]), 10 * core.FS)
    ).astype(np.float32)
    original_filter = core._filter_and_quantize
    results_by_noise: dict[float, dict[str, Any]] = {}
    reference_reproduction_error: float | None = None
    try:
        for noise_rms_uv in args.noise_rms_uv:
            print(
                f"Evaluating added ADC-input noise {noise_rms_uv:g} µV RMS",
                flush=True,
            )

            def _filter_with_analog_noise(
                signals_mv: np.ndarray,
                *,
                hp_cutoff_hz: float,
                lp_cutoff_hz: float,
                noise_level_uv: float = noise_rms_uv,
            ) -> tuple[np.ndarray, np.ndarray, float]:
                filtered_mv, quantized_mv, clipped_fraction = original_filter(
                    signals_mv,
                    hp_cutoff_hz=hp_cutoff_hz,
                    lp_cutoff_hz=lp_cutoff_hz,
                )
                if noise_level_uv == 0.0:
                    return filtered_mv, quantized_mv, clipped_fraction
                if filtered_mv.shape != noise_unit.shape:
                    raise ValueError("ADC-input noise array does not match the filtered ECG shape")
                adc_input_mv = filtered_mv + noise_unit * (noise_level_uv / 1_000.0)
                adc_input_v = adc_input_mv / 1_000.0
                lsb_v = 2.0 * core.ADC_FULL_SCALE_V / (2**core.ADC_BITS)
                clipped_fraction = float(
                    np.mean(
                        (adc_input_v < -core.ADC_FULL_SCALE_V)
                        | (adc_input_v >= core.ADC_FULL_SCALE_V - lsb_v)
                    )
                )
                quantized_mv = (
                    core.quantize(adc_input_v, core.ADC_BITS, core.ADC_FULL_SCALE_V)
                    * 1_000.0
                ).astype(np.float32, copy=False)
                return filtered_mv, quantized_mv, clipped_fraction

            core._filter_and_quantize = _filter_with_analog_noise
            run_args = argparse.Namespace(
                ptbxl=args.ptbxl,
                nstdb=args.nstdb,
                baseline_dir=args.baseline_dir,
                predictions_dir=args.predictions_dir / _noise_slug(noise_rms_uv),
                assignment_seeds=args.assignment_seeds,
                sources=args.sources,
                replicates=args.replicates,
                bootstrap_seed=args.bootstrap_seed,
                hp_cutoff_hz=args.hp_cutoff_hz,
                lp_cutoff_hz=args.lp_cutoff_hz,
                device=args.device,
                batch_size=args.batch_size,
            )
            result = core.evaluate(run_args)
            results_by_noise[noise_rms_uv] = result
            per_noise_path = (
                args.output.parent / "per_noise" / _noise_slug(noise_rms_uv) / "results.json"
            )
            per_noise_path.parent.mkdir(parents=True, exist_ok=True)
            _atomic_json_write(result, per_noise_path)
            if noise_rms_uv == REFERENCE_NOISE_RMS_UV:
                reference_reproduction_error = _check_reference_reproduction(
                    result, reference_results
                )
                print(
                    "Zero-noise reference reproduction max abs error: "
                    f"{reference_reproduction_error:.3g}",
                    flush=True,
                )
    finally:
        core._filter_and_quantize = original_filter

    interaction_rows: list[dict[str, Any]] = []
    paired_rows: list[dict[str, Any]] = []
    assignment_rows: list[dict[str, Any]] = []
    max_raw_prediction_repeat_error = 0.0
    for noise_rms_uv in args.noise_rms_uv:
        for row in results_by_noise[noise_rms_uv]["assignment_results"]:
            assignment_rows.append(
                {**row, "added_analog_noise_rms_uv": float(noise_rms_uv)}
            )

    for assignment_seed in args.assignment_seeds:
        for source_index, source in enumerate(args.sources):
            for model_seed in core.MODEL_SEEDS:
                bundles = {
                    noise_rms_uv: _load_bundle(
                        args.predictions_dir,
                        noise_rms_uv,
                        assignment_seed,
                        source,
                        model_seed,
                    )
                    for noise_rms_uv in args.noise_rms_uv
                }
                reference_bundle = bundles[REFERENCE_NOISE_RMS_UV]
                for bundle in bundles.values():
                    for key in ("clean", "noisy"):
                        current_predictions = bundle[key]["predictions"]
                        reference_predictions = reference_bundle[key]["predictions"]
                        max_raw_prediction_repeat_error = max(
                            max_raw_prediction_repeat_error,
                            float(np.max(np.abs(current_predictions - reference_predictions))),
                        )
                if max_raw_prediction_repeat_error > 1e-5:
                    raise ValueError(
                        "raw predictions changed across added-noise levels; paired "
                        "contrasts would not isolate ADC-input noise"
                    )

                bootstrap = _paired_noise_bootstrap(
                    bundles,
                    args.noise_rms_uv,
                    replicates=args.replicates,
                    seed=(
                        args.bootstrap_seed
                        + 1_000_000
                        + assignment_seed
                        + model_seed * 1_000
                        + source_index * 100
                    ),
                )
                for noise_rms_uv in args.noise_rms_uv:
                    result_row = next(
                        row
                        for row in results_by_noise[noise_rms_uv]["assignment_results"]
                        if row["assignment_seed"] == assignment_seed
                        and row["source"] == source
                        and row["model_seed"] == model_seed
                    )
                    interval = bootstrap[noise_rms_uv]
                    common = {
                        "assignment_seed": int(assignment_seed),
                        "assignment_sha256": result_row["assignment_sha256"],
                        "source": source,
                        "model_seed": int(model_seed),
                        "target_pooled_snr_db_before_added_analog_noise": core.TARGET_SNR_DB,
                        "added_analog_noise_rms_uv": float(noise_rms_uv),
                        "bootstrap_seed": interval["bootstrap_seed"],
                        "valid_bootstrap_replicates": interval[
                            "valid_bootstrap_replicates"
                        ],
                    }
                    interaction_rows.append(
                        {
                            **common,
                            "auroc_interaction_pp": interval["auroc_interaction_pp"],
                            "auroc_interaction_shared_bootstrap_ci95_pp": interval[
                                "auroc_interaction_shared_bootstrap_ci95_pp"
                            ],
                        }
                    )
                    paired_rows.append(
                        {
                            **common,
                            "reference_added_analog_noise_rms_uv": REFERENCE_NOISE_RMS_UV,
                            "auroc_change_vs_zero_noise_pp": interval[
                                "auroc_change_vs_zero_noise_pp"
                            ],
                            "auroc_change_vs_zero_noise_ci95_pp": interval[
                                "auroc_change_vs_zero_noise_ci95_pp"
                            ],
                            "macro_f1_change_vs_zero_noise_pp": interval[
                                "macro_f1_change_vs_zero_noise_pp"
                            ],
                            "macro_f1_change_vs_zero_noise_ci95_pp": interval[
                                "macro_f1_change_vs_zero_noise_ci95_pp"
                            ],
                        }
                    )

    return {
        "experiment": "recorded_noise_afe_adc_input_analog_noise_stress",
        "sampling_rate_hz": core.FS,
        "lead": core.LEAD,
        "fold": 10,
        "records": results_by_noise[REFERENCE_NOISE_RMS_UV]["records"],
        "patients": results_by_noise[REFERENCE_NOISE_RMS_UV]["patients"],
        "model_seeds": core.MODEL_SEEDS,
        "assignment_seeds": args.assignment_seeds,
        "assignment_count": len(args.assignment_seeds),
        "sources": args.sources,
        "target_pooled_snr_db_before_added_analog_noise": core.TARGET_SNR_DB,
        "adc_bits": core.ADC_BITS,
        "adc_half_range_mv": 1_000.0 * core.ADC_FULL_SCALE_V,
        "adc_lsb_uv": 1_000_000.0
        * 2.0
        * core.ADC_FULL_SCALE_V
        / (2**core.ADC_BITS),
        "quantization_noise_rms_uv": 1_000_000.0
        * (2.0 * core.ADC_FULL_SCALE_V / (2**core.ADC_BITS))
        / np.sqrt(12.0),
        "tested_added_analog_noise_rms_uv": args.noise_rms_uv,
        "reference_added_analog_noise_rms_uv": REFERENCE_NOISE_RMS_UV,
        "analog_noise_seed": args.noise_seed,
        "analog_noise_model": (
            "Zero-mean Gaussian noise added at the nominal 500 Hz ADC input, after "
            "the analog filters and resampling but before ideal quantization. One "
            "independent standard-normal sample array per ECG record is shared across "
            "noise levels, clean/noisy chain conditions, NSTDB sources, assignments, "
            "and model seeds. This is a simplified in-band output-noise stress model, "
            "not a component-level or measured AFE noise model."
        ),
        "primary_contrast": (
            "For each added-noise level, the recorded-noise-by-AFE interaction minus "
            "the same interaction at zero added analog noise."
        ),
        "paired_bootstrap_seed_policy": (
            "Each patient resample is shared across all added-noise levels for a fixed "
            "NSTDB assignment, source, and model seed. Intervals are conditional on "
            "the single fixed Gaussian noise realization."
        ),
        "zero_noise_reference_reproduction_max_abs_error": reference_reproduction_error,
        "max_raw_prediction_repeat_abs_error_across_levels": max_raw_prediction_repeat_error,
        "assignment_results": assignment_rows,
        "paired_noise_change_results": paired_rows,
        "shared_bootstrap_interaction_results": interaction_rows,
        "results_by_noise_level": [
            {
                "added_analog_noise_rms_uv": noise_rms_uv,
                "result": results_by_noise[noise_rms_uv],
            }
            for noise_rms_uv in args.noise_rms_uv
        ],
        "summaries_by_noise_level": _summarize(
            interaction_rows, paired_rows, assignment_rows, args.noise_rms_uv
        ),
        "assignment_interpretation": (
            "The five assignments permute windows from the same three NSTDB recordings "
            "and do not estimate independent recording-session variation."
        ),
        "inference_limit": (
            "Pointwise intervals are unadjusted. The patient bootstrap does not include "
            "variation across independent analog-noise realizations, and containment "
            "within the approximate ±0.853 pp margin is not a formal equivalence test."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ptbxl", type=Path, required=True)
    parser.add_argument("--nstdb", type=Path, required=True)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--reference-results", type=Path, required=True)
    parser.add_argument("--predictions-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--noise-rms-uv",
        nargs="+",
        type=float,
        default=DEFAULT_NOISE_RMS_UV,
    )
    parser.add_argument("--noise-seed", type=int, default=20261214)
    parser.add_argument(
        "--assignment-seeds", nargs="+", type=int, default=DEFAULT_ASSIGNMENTS
    )
    parser.add_argument("--sources", nargs="+", default=DEFAULT_SOURCES)
    parser.add_argument("--replicates", type=int, default=5_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261212)
    parser.add_argument("--hp-cutoff-hz", type=float, default=0.05)
    parser.add_argument("--lp-cutoff-hz", type=float, default=150.0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    result = evaluate(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    _atomic_json_write(result, args.output)
    print(f"Saved analog-noise interaction results to {args.output}", flush=True)


if __name__ == "__main__":
    main()
