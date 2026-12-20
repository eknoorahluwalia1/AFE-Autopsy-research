"""Evaluate recorded-noise AFE interactions across ADC input ranges."""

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
DEFAULT_HALF_RANGES_MV = [0.625, 1.0, 1.25, 2.0, 2.5, 5.0, 10.0, 20.0, 40.0]
REFERENCE_HALF_RANGE_MV = 5.0


def _range_slug(value_mv: float) -> str:
    return f"{value_mv:g}mv".replace(".", "p")


def _interval_pp(values: np.ndarray) -> list[float]:
    finite = values[np.isfinite(values)]
    if not finite.size:
        raise ValueError("no valid patient-bootstrap draws")
    return (100.0 * np.percentile(finite, [2.5, 97.5])).tolist()


def _load_bundle(
    predictions_root: Path,
    half_range_mv: float,
    assignment_seed: int,
    source: str,
    model_seed: int,
) -> dict[str, dict[str, np.ndarray]]:
    range_root = predictions_root / _range_slug(half_range_mv)
    clean_root = range_root / "clean"
    noisy_root = range_root / f"assignment_{assignment_seed}"
    prefix = f"seed_{model_seed}"
    return {
        "clean": core._load(clean_root / f"{prefix}_raw.npz"),
        "chain_clean": core._load(clean_root / f"{prefix}_chain.npz"),
        "noisy": core._load(noisy_root / f"{prefix}_{source}_raw.npz"),
        "chain_noisy": core._load(noisy_root / f"{prefix}_{source}_chain.npz"),
    }


def _paired_range_bootstrap(
    bundles: dict[float, dict[str, dict[str, np.ndarray]]],
    half_ranges_mv: list[float],
    *,
    replicates: int,
    seed: int,
) -> dict[float, dict[str, Any]]:
    """Compare range-specific interactions with one shared patient resample."""
    reference = bundles[REFERENCE_HALF_RANGE_MV]
    clean = reference["clean"]
    for half_range_mv in half_ranges_mv:
        current = bundles[half_range_mv]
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

    predictions: dict[float, dict[str, np.ndarray]] = {}
    for half_range_mv in half_ranges_mv:
        current = bundles[half_range_mv]
        predictions[half_range_mv] = {
            "clean": current["clean"]["predictions"],
            "chain_clean": current["chain_clean"]["predictions"],
            "noisy": current["noisy"]["predictions"],
            "chain_noisy": current["chain_noisy"]["predictions"],
        }

    auc_specs = {
        half_range_mv: {
            key: [
                core._WeightedBinaryAUC(labels[:, class_index], values[:, class_index])
                for class_index in class_indices
            ]
            for key, values in predictions[half_range_mv].items()
        }
        for half_range_mv in half_ranges_mv
    }
    point_interactions_auc: dict[float, float] = {}
    point_interactions_f1: dict[float, float] = {}
    for half_range_mv in half_ranges_mv:
        values = predictions[half_range_mv]
        auc = {key: core.macro_auc(labels, scores) for key, scores in values.items()}
        f1 = {key: core._macro_f1(labels, scores) for key, scores in values.items()}
        point_interactions_auc[half_range_mv] = (
            auc["chain_noisy"] - auc["noisy"] - auc["chain_clean"] + auc["clean"]
        )
        point_interactions_f1[half_range_mv] = (
            f1["chain_noisy"] - f1["noisy"] - f1["chain_clean"] + f1["clean"]
        )

    draws_auc = np.full((replicates, len(half_ranges_mv)), np.nan, dtype=np.float64)
    draws_f1 = np.full_like(draws_auc, np.nan)
    rng = np.random.default_rng(seed)
    for draw in range(replicates):
        sampled_patients = rng.integers(
            0, len(unique_patients), size=len(unique_patients)
        )
        patient_weights = np.bincount(sampled_patients, minlength=len(unique_patients))
        record_weights = patient_weights[patient_index]
        try:
            for index, half_range_mv in enumerate(half_ranges_mv):
                current = predictions[half_range_mv]
                scores = {
                    key: core._weighted_macro_auc(specs, record_weights)
                    for key, specs in auc_specs[half_range_mv].items()
                }
                draws_auc[draw, index] = (
                    scores["chain_noisy"]
                    - scores["noisy"]
                    - scores["chain_clean"]
                    + scores["clean"]
                )
                f1 = {
                    key: core._macro_f1(labels, values, record_weights)
                    for key, values in current.items()
                }
                draws_f1[draw, index] = (
                    f1["chain_noisy"] - f1["noisy"] - f1["chain_clean"] + f1["clean"]
                )
        except ValueError:
            draws_auc[draw, :] = np.nan
            draws_f1[draw, :] = np.nan

    reference_index = half_ranges_mv.index(REFERENCE_HALF_RANGE_MV)
    differences_auc = draws_auc - draws_auc[:, [reference_index]]
    differences_f1 = draws_f1 - draws_f1[:, [reference_index]]
    output: dict[float, dict[str, Any]] = {}
    for index, half_range_mv in enumerate(half_ranges_mv):
        output[half_range_mv] = {
            "auroc_interaction_pp": 100.0 * point_interactions_auc[half_range_mv],
            "auroc_interaction_shared_bootstrap_ci95_pp": _interval_pp(draws_auc[:, index]),
            "auroc_change_vs_5mv_pp": 100.0
            * (
                point_interactions_auc[half_range_mv]
                - point_interactions_auc[REFERENCE_HALF_RANGE_MV]
            ),
            "auroc_change_vs_5mv_ci95_pp": _interval_pp(differences_auc[:, index]),
            "macro_f1_interaction_pp": 100.0 * point_interactions_f1[half_range_mv],
            "macro_f1_interaction_shared_bootstrap_ci95_pp": _interval_pp(draws_f1[:, index]),
            "macro_f1_change_vs_5mv_pp": 100.0
            * (
                point_interactions_f1[half_range_mv]
                - point_interactions_f1[REFERENCE_HALF_RANGE_MV]
            ),
            "macro_f1_change_vs_5mv_ci95_pp": _interval_pp(differences_f1[:, index]),
            "valid_bootstrap_replicates": int(np.count_nonzero(np.isfinite(draws_auc[:, index]))),
            "bootstrap_seed": int(seed),
        }
    return output


def _summarize(
    rows: list[dict[str, Any]],
    paired_rows: list[dict[str, Any]],
    half_ranges_mv: list[float],
) -> list[dict[str, Any]]:
    summaries = []
    for half_range_mv in half_ranges_mv:
        range_rows = [row for row in rows if row["adc_half_range_mv"] == half_range_mv]
        change_rows = [
            row for row in paired_rows if row["adc_half_range_mv"] == half_range_mv
        ]
        interactions = np.asarray(
            [row["auroc_interaction_pp"] for row in range_rows], dtype=np.float64
        )
        interaction_lowers = np.asarray(
            [row["auroc_interaction_ci95_pp"][0] for row in range_rows], dtype=np.float64
        )
        interaction_uppers = np.asarray(
            [row["auroc_interaction_ci95_pp"][1] for row in range_rows], dtype=np.float64
        )
        changes = np.asarray(
            [row["auroc_change_vs_5mv_pp"] for row in change_rows], dtype=np.float64
        )
        change_lowers = np.asarray(
            [row["auroc_change_vs_5mv_ci95_pp"][0] for row in change_rows],
            dtype=np.float64,
        )
        change_uppers = np.asarray(
            [row["auroc_change_vs_5mv_ci95_pp"][1] for row in change_rows],
            dtype=np.float64,
        )
        summaries.append(
            {
                "adc_half_range_mv": half_range_mv,
                "adc_lsb_uv": 1_000.0 * 2.0 * half_range_mv / (2**core.ADC_BITS),
                "condition_count": len(range_rows),
                "mean_auroc_interaction_pp": float(mean(interactions)),
                "interaction_point_range_pp": [
                    float(np.min(interactions)),
                    float(np.max(interactions)),
                ],
                "interaction_intervals_excluding_zero": int(
                    np.count_nonzero((interaction_lowers > 0) | (interaction_uppers < 0))
                ),
                "mean_auroc_change_vs_5mv_pp": float(mean(changes)),
                "change_point_range_vs_5mv_pp": [
                    float(np.min(changes)),
                    float(np.max(changes)),
                ],
                "change_intervals_excluding_zero": int(
                    np.count_nonzero((change_lowers > 0) | (change_uppers < 0))
                ),
                "change_intervals_outside_1pct_margin": int(
                    np.count_nonzero((change_lowers < -0.853) | (change_uppers > 0.853))
                ),
                "max_clean_clipped_fraction": max(
                    row["adc_clipped_fraction_clean"] for row in range_rows
                ),
                "max_noisy_clipped_fraction": max(
                    row["adc_clipped_fraction_noisy"] for row in range_rows
                ),
                "macro_f1_mean_change_vs_5mv_pp": float(
                    mean(row["macro_f1_change_vs_5mv_pp"] for row in change_rows)
                ),
                "macro_f1_change_intervals_excluding_zero": sum(
                    row["macro_f1_change_vs_5mv_ci95_pp"][0] > 0
                    or row["macro_f1_change_vs_5mv_ci95_pp"][1] < 0
                    for row in change_rows
                ),
            }
        )
    return summaries


def _check_reference_reproduction(
    result: dict[str, Any], reference_results: dict[str, Any]
) -> float:
    if result["assignments"] != reference_results.get("assignments"):
        raise ValueError("the ±5 mV run did not reproduce the reference assignments")
    for key in ("records", "patients", "model_seeds", "sources"):
        if result[key] != reference_results.get(key):
            raise ValueError(f"the ±5 mV run differs from the reference on {key}")
    reference_rows = {
        (row["assignment_seed"], row["source"], row["model_seed"]): row
        for row in reference_results["assignment_results"]
    }
    max_error = 0.0
    fields = (
        "auroc_interaction_pp",
        "auroc_interaction_ci95_pp",
        "macro_f1_interaction_pp",
        "macro_f1_interaction_ci95_pp",
    )
    for row in result["assignment_results"]:
        key = (row["assignment_seed"], row["source"], row["model_seed"])
        reference = reference_rows.get(key)
        if reference is None:
            raise ValueError(f"the ±5 mV reference is missing condition {key}")
        for field in fields:
            current_values = np.asarray(row[field], dtype=np.float64)
            reference_values = np.asarray(reference[field], dtype=np.float64)
            if current_values.shape != reference_values.shape:
                raise ValueError(f"the ±5 mV reference field {field} has a different shape")
            max_error = max(max_error, float(np.max(np.abs(current_values - reference_values))))
    if max_error > 1e-8:
        raise ValueError(f"the ±5 mV result failed reference reproduction: {max_error:.3g}")
    return max_error


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    if not args.half_ranges_mv or len(set(args.half_ranges_mv)) != len(args.half_ranges_mv):
        raise ValueError("--half-ranges-mv must contain distinct values")
    if any(not np.isfinite(value) or value <= 0 for value in args.half_ranges_mv):
        raise ValueError("--half-ranges-mv values must be positive and finite")
    if REFERENCE_HALF_RANGE_MV not in args.half_ranges_mv:
        raise ValueError("--half-ranges-mv must include the ±5 mV reference")
    if len(set(args.assignment_seeds)) != len(args.assignment_seeds):
        raise ValueError("--assignment-seeds must be distinct")
    if len(set(args.sources)) != len(args.sources) or not args.sources:
        raise ValueError("--sources must be non-empty and contain no duplicates")

    reference_results = json.loads(args.reference_results.read_text(encoding="utf-8"))
    original_full_scale_v = core.ADC_FULL_SCALE_V
    results_by_range: dict[float, dict[str, Any]] = {}
    try:
        for half_range_mv in args.half_ranges_mv:
            print(f"Evaluating ADC half-range ±{half_range_mv:g} mV", flush=True)
            core.ADC_FULL_SCALE_V = half_range_mv / 1_000.0
            run_args = argparse.Namespace(
                ptbxl=args.ptbxl,
                nstdb=args.nstdb,
                baseline_dir=args.baseline_dir,
                predictions_dir=args.predictions_dir / _range_slug(half_range_mv),
                assignment_seeds=args.assignment_seeds,
                sources=args.sources,
                replicates=args.replicates,
                bootstrap_seed=args.bootstrap_seed,
                hp_cutoff_hz=args.hp_cutoff_hz,
                lp_cutoff_hz=args.lp_cutoff_hz,
                device=args.device,
                batch_size=args.batch_size,
            )
            results_by_range[half_range_mv] = core.evaluate(run_args)
            if half_range_mv == REFERENCE_HALF_RANGE_MV:
                error = _check_reference_reproduction(
                    results_by_range[half_range_mv], reference_results
                )
                print(f"±5 mV reference reproduction max abs error: {error:.3g}", flush=True)
                _atomic_json_write(
                    {"result": results_by_range[half_range_mv], "max_abs_error": error},
                    args.output.parent / "reference_reproduction.json",
                )
            range_result_path = (
                args.output.parent
                / "per_range"
                / _range_slug(half_range_mv)
                / "results.json"
            )
            range_result_path.parent.mkdir(parents=True, exist_ok=True)
            _atomic_json_write(results_by_range[half_range_mv], range_result_path)
    finally:
        core.ADC_FULL_SCALE_V = original_full_scale_v

    paired_rows: list[dict[str, Any]] = []
    interaction_rows: list[dict[str, Any]] = []
    max_raw_prediction_repeat_error = 0.0
    for assignment_seed in args.assignment_seeds:
        for source_index, source in enumerate(args.sources):
            for model_seed in core.MODEL_SEEDS:
                bundles = {
                    half_range_mv: _load_bundle(
                        args.predictions_dir,
                        half_range_mv,
                        assignment_seed,
                        source,
                        model_seed,
                    )
                    for half_range_mv in args.half_ranges_mv
                }
                reference_bundle = bundles[REFERENCE_HALF_RANGE_MV]
                for _half_range_mv, bundle in bundles.items():
                    for key in ("clean", "noisy"):
                        current_predictions = bundle[key]["predictions"]
                        reference_predictions = reference_bundle[key]["predictions"]
                        max_raw_prediction_repeat_error = max(
                            max_raw_prediction_repeat_error,
                            float(np.max(np.abs(current_predictions - reference_predictions))),
                        )
                        if max_raw_prediction_repeat_error > 1e-5:
                            raise ValueError(
                                "raw predictions changed across ADC ranges; paired range "
                                "contrasts would not isolate quantizer range"
                            )
                bootstrap = _paired_range_bootstrap(
                    bundles,
                    args.half_ranges_mv,
                    replicates=args.replicates,
                    seed=(
                        args.bootstrap_seed
                        + 1_000_000
                        + assignment_seed
                        + model_seed * 1_000
                        + source_index * 100
                    ),
                )
                for half_range_mv in args.half_ranges_mv:
                    result_rows = results_by_range[half_range_mv]["assignment_results"]
                    result_row = next(
                        row
                        for row in result_rows
                        if row["assignment_seed"] == assignment_seed
                        and row["source"] == source
                        and row["model_seed"] == model_seed
                    )
                    interval = bootstrap[half_range_mv]
                    if (
                        abs(
                            interval["auroc_interaction_pp"]
                            - result_row["auroc_interaction_pp"]
                        )
                        > 1e-8
                    ):
                        raise ValueError("paired bootstrap interaction point estimate mismatch")
                    common = {
                        "assignment_seed": int(assignment_seed),
                        "assignment_sha256": result_row["assignment_sha256"],
                        "source": source,
                        "model_seed": int(model_seed),
                        "target_pooled_snr_db": core.TARGET_SNR_DB,
                        "adc_half_range_mv": float(half_range_mv),
                        "adc_lsb_uv": float(
                            1_000.0 * 2.0 * half_range_mv / (2**core.ADC_BITS)
                        ),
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
                            "reference_adc_half_range_mv": REFERENCE_HALF_RANGE_MV,
                            "auroc_change_vs_5mv_pp": interval[
                                "auroc_change_vs_5mv_pp"
                            ],
                            "auroc_change_vs_5mv_ci95_pp": interval[
                                "auroc_change_vs_5mv_ci95_pp"
                            ],
                            "macro_f1_change_vs_5mv_pp": interval[
                                "macro_f1_change_vs_5mv_pp"
                            ],
                            "macro_f1_change_vs_5mv_ci95_pp": interval[
                                "macro_f1_change_vs_5mv_ci95_pp"
                            ],
                        }
                    )

    assignment_rows = [
        row
        for half_range_mv in args.half_ranges_mv
        for row in results_by_range[half_range_mv]["assignment_results"]
    ]
    return {
        "experiment": "recorded_noise_afe_adc_range_interaction",
        "sampling_rate_hz": core.FS,
        "lead": core.LEAD,
        "fold": 10,
        "records": results_by_range[REFERENCE_HALF_RANGE_MV]["records"],
        "patients": results_by_range[REFERENCE_HALF_RANGE_MV]["patients"],
        "model_seeds": core.MODEL_SEEDS,
        "assignment_seeds": args.assignment_seeds,
        "assignment_count": len(args.assignment_seeds),
        "sources": args.sources,
        "target_pooled_snr_db": core.TARGET_SNR_DB,
        "adc_bits": core.ADC_BITS,
        "tested_adc_half_ranges_mv": args.half_ranges_mv,
        "reference_adc_half_range_mv": REFERENCE_HALF_RANGE_MV,
        "patient_bootstrap_replicates": args.replicates,
        "primary_contrast": (
            "(AFE-chain effect with 12 dB recorded noise) minus (AFE-chain effect "
            "without recorded noise), then paired range-specific interaction minus "
            "the ±5 mV interaction."
        ),
        "paired_bootstrap_seed_policy": (
            "Each patient resample is shared across all ADC ranges for a fixed "
            "assignment, noise source, and model seed."
        ),
        "reference_reproduction_max_abs_error": _check_reference_reproduction(
            results_by_range[REFERENCE_HALF_RANGE_MV], reference_results
        ),
        "max_raw_prediction_repeat_abs_error_across_ranges": max_raw_prediction_repeat_error,
        "assignment_results": assignment_rows,
        "paired_range_change_results": paired_rows,
        "shared_bootstrap_interaction_results": interaction_rows,
        "results_by_range": [
            {
                "adc_half_range_mv": half_range_mv,
                "adc_lsb_uv": 1_000.0 * 2.0 * half_range_mv / (2**core.ADC_BITS),
                "result": results_by_range[half_range_mv],
            }
            for half_range_mv in args.half_ranges_mv
        ],
        "summaries_by_range": _summarize(
            assignment_rows, paired_rows, args.half_ranges_mv
        ),
        "assignment_interpretation": (
            "The five assignments permute windows from the same three NSTDB "
            "recordings and do not estimate independent recording-session variation."
        ),
        "inference_limit": (
            "Pointwise intervals are unadjusted, and containment within the "
            "approximate ±0.853 pp 1% AUROC margin is not a formal equivalence test."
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
        "--assignment-seeds", type=int, nargs="+", default=DEFAULT_ASSIGNMENTS
    )
    parser.add_argument(
        "--sources", choices=("bw", "em", "ma"), nargs="+", default=DEFAULT_SOURCES
    )
    parser.add_argument(
        "--half-ranges-mv", type=float, nargs="+", default=DEFAULT_HALF_RANGES_MV
    )
    parser.add_argument("--replicates", type=int, default=5_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261212)
    parser.add_argument("--hp-cutoff-hz", type=float, default=0.05)
    parser.add_argument("--lp-cutoff-hz", type=float, default=150.0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = evaluate(args)
    _atomic_json_write(result, args.output)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "records": result["records"],
                "patients": result["patients"],
                "range_count": len(result["tested_adc_half_ranges_mv"]),
                "paired_change_conditions": len(result["paired_range_change_results"]),
                "summaries_by_range": result["summaries_by_range"],
                "reference_reproduction_max_abs_error": result[
                    "reference_reproduction_max_abs_error"
                ],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
