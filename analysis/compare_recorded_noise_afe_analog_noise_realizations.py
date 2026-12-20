"""Compare independent Gaussian realizations of simulated ADC-input noise."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev
from typing import Any

import numpy as np
import recorded_noise_afe_adc_interaction as core
import recorded_noise_afe_analog_noise as analog
from scipy.stats import t as student_t

from train_baseline import _atomic_json_write

DEFAULT_NOISE_SEEDS = [20261215, 20261216, 20261217, 20261218, 20261219]
DEFAULT_ASSIGNMENTS = [20261209, 20261210, 20261211, 20261212, 20261213]
DEFAULT_SOURCES = ["bw", "em", "ma"]
ADDED_NOISE_RMS_UV = 64.0
AUROC_MARGIN_PP = 0.853
REFERENCE_NOISE_UV = 0.0


def _load_bundle(
    predictions_dir: Path,
    assignment_seed: int,
    source: str,
    model_seed: int,
) -> dict[str, dict[str, np.ndarray]]:
    prefix = f"seed_{model_seed}"
    assignment_root = predictions_dir / f"assignment_{assignment_seed}"
    return {
        "clean": core._load(predictions_dir / "clean" / f"{prefix}_raw.npz"),
        "chain_clean": core._load(predictions_dir / "clean" / f"{prefix}_chain.npz"),
        "noisy": core._load(assignment_root / f"{prefix}_{source}_raw.npz"),
        "chain_noisy": core._load(assignment_root / f"{prefix}_{source}_chain.npz"),
    }


def _field_sha256(field: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(field).tobytes()).hexdigest()


def _realization_correlations(
    fields: list[np.ndarray], noise_seeds: list[int]
) -> list[dict[str, Any]]:
    sample_indices = np.linspace(
        0, fields[0].size - 1, num=min(200_000, fields[0].size), dtype=np.int64
    )
    samples = [field.reshape(-1)[sample_indices].astype(np.float64) for field in fields]
    rows = []
    for left in range(len(samples)):
        for right in range(left + 1, len(samples)):
            correlation = float(np.corrcoef(samples[left], samples[right])[0, 1])
            if abs(correlation) >= 0.02:
                raise ValueError(
                    "independent Gaussian fields have an unexpectedly high sampled "
                    f"correlation: {correlation:.4f}"
                )
            rows.append(
                {
                    "seed_a": noise_seeds[left],
                    "seed_b": noise_seeds[right],
                    "sampled_correlation": correlation,
                }
            )
    return rows


def _assert_reference_grid(
    reference: dict[str, Any], noise_seeds: list[int]
) -> None:
    expected = {
        "records": 2_158,
        "patients": 1_877,
        "model_seeds": core.MODEL_SEEDS,
        "assignment_seeds": DEFAULT_ASSIGNMENTS,
        "sources": DEFAULT_SOURCES,
    }
    observed = {key: reference.get(key) for key in expected}
    if observed != expected:
        raise ValueError(f"zero-noise reference differs from the locked grid: {observed}")
    if len(noise_seeds) != 5 or len(set(noise_seeds)) != 5:
        raise ValueError("exactly five distinct Gaussian realization seeds are required")
    if noise_seeds != DEFAULT_NOISE_SEEDS:
        raise ValueError(f"noise seeds must remain fixed at {DEFAULT_NOISE_SEEDS}")


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    reference = json.loads(args.reference_results.read_text(encoding="utf-8"))
    expected_conditions = {
        (row["assignment_seed"], row["source"], row["model_seed"]): row
        for row in reference["assignment_results"]
    }
    expected_keys = {
        (assignment_seed, source, model_seed)
        for assignment_seed in DEFAULT_ASSIGNMENTS
        for source in DEFAULT_SOURCES
        for model_seed in core.MODEL_SEEDS
    }
    if expected_conditions.keys() != expected_keys:
        raise ValueError("zero-noise reference does not have the required 45 conditions")
    _assert_reference_grid(reference, args.noise_seeds)

    n_samples = 10 * core.FS
    fields = [
        np.random.default_rng(seed)
        .standard_normal((int(reference["records"]), n_samples))
        .astype(np.float32)
        for seed in args.noise_seeds
    ]
    if len({_field_sha256(field) for field in fields}) != len(fields):
        raise ValueError("two requested Gaussian noise fields were identical")
    field_metadata = [
        {
            "seed": int(seed),
            "sha256": _field_sha256(field),
            "empirical_mean_uv": float(np.mean(field, dtype=np.float64) * ADDED_NOISE_RMS_UV),
            "empirical_rms_uv": float(np.std(field, dtype=np.float64) * ADDED_NOISE_RMS_UV),
        }
        for seed, field in zip(args.noise_seeds, fields, strict=True)
    ]
    field_correlations = _realization_correlations(fields, args.noise_seeds)

    original_filter = core._filter_and_quantize
    condition_rows: list[dict[str, Any]] = []
    realization_rows: list[dict[str, Any]] = []
    max_raw_prediction_error = 0.0
    max_snr_deviation_db = 0.0
    max_clipped_clean = 0.0
    max_clipped_recorded_noise = 0.0
    try:
        for realization_index, (noise_seed, noise_field) in enumerate(
            zip(args.noise_seeds, fields, strict=True)
        ):
            print(f"Evaluating Gaussian realization seed={noise_seed}", flush=True)

            def _filter_with_gaussian_noise(
                signals_mv: np.ndarray,
                *,
                hp_cutoff_hz: float,
                lp_cutoff_hz: float,
                noise_field: np.ndarray = noise_field,
            ) -> tuple[np.ndarray, np.ndarray, float]:
                filtered_mv, _, _ = original_filter(
                    signals_mv,
                    hp_cutoff_hz=hp_cutoff_hz,
                    lp_cutoff_hz=lp_cutoff_hz,
                )
                if filtered_mv.shape != noise_field.shape:
                    raise ValueError(
                        "noise field does not align with the current record/sample array"
                    )
                adc_input_mv = filtered_mv + noise_field * (
                    ADDED_NOISE_RMS_UV / 1_000.0
                )
                adc_input_v = adc_input_mv / 1_000.0
                lsb_v = 2.0 * core.ADC_FULL_SCALE_V / (2**core.ADC_BITS)
                upper_limit_v = core.ADC_FULL_SCALE_V - lsb_v
                clipped_fraction = float(
                    np.mean(
                        (adc_input_v < -core.ADC_FULL_SCALE_V)
                        | (adc_input_v >= upper_limit_v)
                    )
                )
                quantized_mv = (
                    core.quantize(adc_input_v, core.ADC_BITS, core.ADC_FULL_SCALE_V)
                    * 1_000.0
                ).astype(np.float32, copy=False)
                return filtered_mv, quantized_mv, clipped_fraction

            core._filter_and_quantize = _filter_with_gaussian_noise
            run_args = argparse.Namespace(
                ptbxl=args.ptbxl,
                nstdb=args.nstdb,
                baseline_dir=args.baseline_dir,
                predictions_dir=args.predictions_dir / f"realization_{noise_seed}",
                assignment_seeds=DEFAULT_ASSIGNMENTS,
                sources=DEFAULT_SOURCES,
                replicates=1,
                bootstrap_seed=args.bootstrap_seed + realization_index,
                hp_cutoff_hz=0.05,
                lp_cutoff_hz=150.0,
                device=args.device,
                batch_size=args.batch_size,
            )
            run_result = core.evaluate(run_args)
            core._filter_and_quantize = original_filter
            if run_result["assignments"] != reference["assignments"]:
                raise ValueError("NSTDB assignment hashes differ from the zero-noise reference")
            if (
                run_result["model_seeds"] != core.MODEL_SEEDS
                or run_result["assignment_seeds"] != DEFAULT_ASSIGNMENTS
                or run_result["sources"] != DEFAULT_SOURCES
            ):
                raise ValueError("run output differs from the locked model/source/assignment grid")
            if (
                run_result["records"] != reference["records"]
                or run_result["patients"] != reference["patients"]
            ):
                raise ValueError("fold-10 record or patient counts differ from the reference")

            current_rows = {
                (row["assignment_seed"], row["source"], row["model_seed"]): row
                for row in run_result["assignment_results"]
            }
            if current_rows.keys() != expected_keys:
                raise ValueError("current realization does not cover all 45 conditions")
            realization_conditions = []
            for assignment_seed in DEFAULT_ASSIGNMENTS:
                for source_index, source in enumerate(DEFAULT_SOURCES):
                    for model_seed in core.MODEL_SEEDS:
                        key = (assignment_seed, source, model_seed)
                        run_row = current_rows[key]
                        reference_row = expected_conditions[key]
                        if run_row["assignment_sha256"] != reference_row["assignment_sha256"]:
                            raise ValueError(f"assignment hash mismatch for condition {key}")
                        snr_deviation = abs(
                            float(run_row["achieved_pooled_snr_db"] - core.TARGET_SNR_DB)
                        )
                        max_snr_deviation_db = max(max_snr_deviation_db, snr_deviation)
                        max_clipped_clean = max(
                            max_clipped_clean,
                            float(run_row["adc_clipped_fraction_clean"]),
                        )
                        max_clipped_recorded_noise = max(
                            max_clipped_recorded_noise,
                            float(run_row["adc_clipped_fraction_noisy"]),
                        )

                        reference_bundle = analog._load_bundle(
                            args.reference_predictions_dir,
                            REFERENCE_NOISE_UV,
                            assignment_seed,
                            source,
                            model_seed,
                        )
                        current_bundle = _load_bundle(
                            run_args.predictions_dir,
                            assignment_seed,
                            source,
                            model_seed,
                        )
                        for bundle in (reference_bundle, current_bundle):
                            for prediction in bundle.values():
                                core._check_aligned(reference_bundle["clean"], prediction)
                        for key_name in ("clean", "noisy"):
                            max_raw_prediction_error = max(
                                max_raw_prediction_error,
                                float(
                                    np.max(
                                        np.abs(
                                            current_bundle[key_name]["predictions"]
                                            - reference_bundle[key_name]["predictions"]
                                        )
                                    )
                                ),
                            )

                        bootstrap_seed = (
                            args.bootstrap_seed
                            + (realization_index + 1) * 10_000_000
                            + assignment_seed
                            + model_seed * 1_000
                            + source_index * 100
                        )
                        paired = analog._paired_noise_bootstrap(
                            {
                                REFERENCE_NOISE_UV: reference_bundle,
                                ADDED_NOISE_RMS_UV: current_bundle,
                            },
                            [REFERENCE_NOISE_UV, ADDED_NOISE_RMS_UV],
                            replicates=args.replicates,
                            seed=bootstrap_seed,
                        )[ADDED_NOISE_RMS_UV]
                        condition = {
                            "noise_seed": int(noise_seed),
                            "assignment_seed": int(assignment_seed),
                            "assignment_sha256": run_row["assignment_sha256"],
                            "source": source,
                            "model_seed": int(model_seed),
                            "achieved_pooled_snr_db": float(
                                run_row["achieved_pooled_snr_db"]
                            ),
                            "adc_clipped_fraction_clean": float(
                                run_row["adc_clipped_fraction_clean"]
                            ),
                            "adc_clipped_fraction_recorded_noise": float(
                                run_row["adc_clipped_fraction_noisy"]
                            ),
                            "bootstrap_seed": int(bootstrap_seed),
                            "valid_bootstrap_replicates": int(
                                paired["valid_bootstrap_replicates"]
                            ),
                            "auroc_interaction_change_vs_zero_noise_pp": float(
                                paired["auroc_change_vs_zero_noise_pp"]
                            ),
                            "auroc_interaction_change_vs_zero_noise_ci95_pp": paired[
                                "auroc_change_vs_zero_noise_ci95_pp"
                            ],
                            "macro_f1_interaction_change_vs_zero_noise_pp": float(
                                paired["macro_f1_change_vs_zero_noise_pp"]
                            ),
                            "macro_f1_interaction_change_vs_zero_noise_ci95_pp": paired[
                                "macro_f1_change_vs_zero_noise_ci95_pp"
                            ],
                        }
                        condition_rows.append(condition)
                        realization_conditions.append(condition)

            means = [
                row["auroc_interaction_change_vs_zero_noise_pp"]
                for row in realization_conditions
            ]
            realization_rows.append(
                {
                    **field_metadata[realization_index],
                    "condition_count": len(realization_conditions),
                    "mean_auroc_change_vs_zero_noise_pp": float(mean(means)),
                    "point_range_auroc_change_vs_zero_noise_pp": [
                        float(min(means)),
                        float(max(means)),
                    ],
                }
            )
            print(
                f"Completed realization seed={noise_seed}; "
                f"mean interaction change={mean(means):+.4f} pp",
                flush=True,
            )
    finally:
        core._filter_and_quantize = original_filter

    if len(condition_rows) != 225:
        raise ValueError(f"expected 225 paired condition results, got {len(condition_rows)}")
    if max_raw_prediction_error > 1e-5:
        raise ValueError(
            "raw classifier predictions changed relative to the shared zero-noise "
            f"reference (max abs error {max_raw_prediction_error:.3g})"
        )
    if max_snr_deviation_db > 1e-3:
        raise ValueError(f"pooled SNR deviated by {max_snr_deviation_db:.3g} dB")

    realization_means = [
        row["mean_auroc_change_vs_zero_noise_pp"] for row in realization_rows
    ]
    t_critical = float(student_t.ppf(0.975, df=len(realization_means) - 1))
    between_field_sd = float(stdev(realization_means))
    between_field_mean = float(mean(realization_means))
    half_width = t_critical * between_field_sd / np.sqrt(len(realization_means))
    ci = [between_field_mean - half_width, between_field_mean + half_width]
    patient_ci_lowers = [
        row["auroc_interaction_change_vs_zero_noise_ci95_pp"][0]
        for row in condition_rows
    ]
    patient_ci_uppers = [
        row["auroc_interaction_change_vs_zero_noise_ci95_pp"][1]
        for row in condition_rows
    ]
    return {
        "experiment": "recorded_noise_afe_adc_input_analog_noise_independent_realizations",
        "protocol": "notes/runs/2026-12-15-recorded-noise-analog-noise-realizations-protocol.md",
        "dataset": {
            "records": int(reference["records"]),
            "patients": int(reference["patients"]),
            "sampling_rate_hz": core.FS,
            "lead": core.LEAD,
            "fold": 10,
        },
        "fixed_grid": {
            "model_seeds": core.MODEL_SEEDS,
            "assignment_seeds": DEFAULT_ASSIGNMENTS,
            "sources": DEFAULT_SOURCES,
            "condition_count_per_realization": 45,
            "noise_seeds": args.noise_seeds,
            "added_analog_noise_rms_uv": ADDED_NOISE_RMS_UV,
            "highpass_cutoff_hz": 0.05,
            "lowpass_cutoff_hz": 150.0,
            "adc_bits": core.ADC_BITS,
            "adc_half_range_mv": 1_000.0 * core.ADC_FULL_SCALE_V,
            "target_pooled_snr_db_before_added_noise": core.TARGET_SNR_DB,
        },
        "noise_model": (
            "Independent zero-mean Gaussian sample arrays, one per ECG record and "
            "500 Hz sample, added after the nominal analog filters/resampling and "
            "immediately before ideal quantization. Each field is shared across the "
            "clean and recorded-noise conditions, assignments, NSTDB sources, and "
            "model seeds within its realization. This is a simplified simulated "
            "input-noise stress model, not measured component noise."
        ),
        "realization_fields": field_metadata,
        "sampled_pairwise_field_correlations": field_correlations,
        "zero_noise_reference": {
            "path": str(args.reference_results),
            "assignment_hashes_reproduced": True,
            "model_checkpoint_sha256": reference.get("afe_chain", {}).get(
                "model_checkpoint_sha256"
            ),
            "nstdb_sha256": reference.get("nstdb_sha256"),
        },
        "primary_estimand": (
            "For each assignment/source/model condition, the 64 µV versus zero-noise "
            "change in the recorded-noise-by-AFE macro-AUROC interaction."
        ),
        "bootstrap": {
            "replicates": args.replicates,
            "unit": "PTB-XL patient cluster",
            "paired_across_added_noise_levels": True,
            "intervals": "pointwise percentile 95% intervals; unadjusted",
            "raw_prediction_repeat_max_abs_error": float(max_raw_prediction_error),
            "max_pooled_snr_deviation_db": float(max_snr_deviation_db),
            "max_adc_clipped_fraction_clean": float(max_clipped_clean),
            "max_adc_clipped_fraction_recorded_noise": float(max_clipped_recorded_noise),
            "auroc_intervals_excluding_zero": int(
                sum(
                    (lower > 0) or (upper < 0)
                    for lower, upper in zip(
                        patient_ci_lowers, patient_ci_uppers, strict=True
                    )
                )
            ),
            "auroc_intervals_with_endpoints_outside_approx_1pct_margin": int(
                sum(
                    (lower < -AUROC_MARGIN_PP) or (upper > AUROC_MARGIN_PP)
                    for lower, upper in zip(patient_ci_lowers, patient_ci_uppers, strict=True)
                )
            ),
            "approx_relative_1pct_auroc_margin_pp": AUROC_MARGIN_PP,
        },
        "between_realization_summary": {
            "n_independent_gaussian_fields": len(realization_means),
            "degrees_of_freedom": len(realization_means) - 1,
            "equal_weight_per_condition": True,
            "condition_count_per_field": 45,
            "mean_auroc_change_vs_zero_noise_pp": between_field_mean,
            "sample_sd_across_fields_pp": between_field_sd,
            "student_t_critical_95pct": t_critical,
            "student_t_ci95_pp": [float(ci[0]), float(ci[1])],
            "realization_level_means_pp": realization_means,
        },
        "realization_summaries": realization_rows,
        "paired_condition_results": condition_rows,
        "inference_limits": (
            "The five-field Student-t interval has four degrees of freedom and is "
            "exploratory. Patient-cluster intervals are conditional on each simulated "
            "field and pointwise across conditions. The NSTDB assignments reuse the "
            "same three recordings. The analysis does not measure physical AFE noise "
            "and does not establish formal equivalence or hardware/clinical performance."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ptbxl", type=Path, required=True)
    parser.add_argument("--nstdb", type=Path, required=True)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--reference-results", type=Path, required=True)
    parser.add_argument("--reference-predictions-dir", type=Path, required=True)
    parser.add_argument("--predictions-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--noise-seeds", nargs="+", type=int, default=DEFAULT_NOISE_SEEDS)
    parser.add_argument("--replicates", type=int, default=5_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261220)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    result = evaluate(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    _atomic_json_write(result, args.output)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "records": result["dataset"]["records"],
                "patients": result["dataset"]["patients"],
                "between_realization_summary": result["between_realization_summary"],
                "bootstrap": result["bootstrap"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
