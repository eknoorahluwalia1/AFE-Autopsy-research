"""Measure amplifier-input Gaussian noise in the recorded-noise AFE study."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np
import recorded_noise_afe_adc_interaction as core
import recorded_noise_afe_analog_noise as analog
from scipy import signal

from train_baseline import _atomic_json_write

LEVELS_UV = [0.0, 1.0, 4.0, 16.0, 20.0]
NOISE_SEED = 20261221
ASSIGNMENTS = [20261209, 20261210, 20261211, 20261212, 20261213]
SOURCES = ["bw", "em", "ma"]


def filter_with_input_noise(
    signals_mv: np.ndarray,
    noise_unit: np.ndarray,
    noise_uv: float,
    *,
    hp_cutoff_hz: float,
    lp_cutoff_hz: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Add input-referred noise on the 1 kHz grid before causal filters."""
    signals_v = np.asarray(signals_mv, dtype=np.float32) / 1_000.0
    if signals_v.ndim != 2 or signals_v.shape[-1] != 10 * core.FS:
        raise ValueError("expected records-by-5000 500 Hz signals")
    analog_v = core._resample_rows(signals_v, core.FS, core.ANALOG_FS)
    if analog_v.shape != noise_unit.shape:
        raise ValueError("input noise field does not align with the ECG grid")
    if noise_uv < 0 or not np.isfinite(noise_uv):
        raise ValueError("noise RMS must be finite and non-negative")
    if noise_uv:
        analog_v = analog_v + noise_unit * (noise_uv * 1e-6)
    highpass = core.design_butter_sos(core.HP_ORDER, hp_cutoff_hz, core.ANALOG_FS, "highpass")
    lowpass = core.design_butter_sos(core.LP_ORDER, lp_cutoff_hz, core.ANALOG_FS, "lowpass")
    filtered = signal.sosfilt(highpass, analog_v, axis=-1)
    filtered = signal.sosfilt(lowpass, filtered, axis=-1)
    sampled_v = core._resample_rows(filtered, core.ANALOG_FS, core.FS).astype(
        np.float32, copy=False
    )
    lsb_v = 2 * core.ADC_FULL_SCALE_V / (2**core.ADC_BITS)
    clipped = float(
        np.mean((sampled_v < -core.ADC_FULL_SCALE_V) | (sampled_v >= core.ADC_FULL_SCALE_V - lsb_v))
    )
    quantized = (core.quantize(sampled_v, core.ADC_BITS, core.ADC_FULL_SCALE_V) * 1_000.0).astype(
        np.float32, copy=False
    )
    filtered_mv = sampled_v * 1_000.0
    if not np.isfinite(filtered_mv).all() or not np.isfinite(quantized).all():
        raise ValueError("the AFE chain produced non-finite samples")
    return filtered_mv, quantized, clipped


def _check_zero_filter() -> None:
    rng = np.random.default_rng(7)
    example = rng.normal(0, 0.4, (2, 10 * core.FS)).astype(np.float32)
    field = np.zeros((2, int(10 * core.ANALOG_FS)), dtype=np.float32)
    expected = core._filter_and_quantize(example, hp_cutoff_hz=0.05, lp_cutoff_hz=150.0)
    actual = filter_with_input_noise(example, field, 0.0, hp_cutoff_hz=0.05, lp_cutoff_hz=150.0)
    if any(not np.array_equal(a, b) for a, b in zip(actual, expected, strict=True)):
        raise ValueError("zero-noise filter does not exactly reproduce the original chain")


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    _check_zero_filter()
    reference = json.loads(args.reference_results.read_text(encoding="utf-8"))
    expected_grid = {
        (assignment, source, model)
        for assignment in ASSIGNMENTS
        for source in SOURCES
        for model in core.MODEL_SEEDS
    }
    ref_rows = {
        (r["assignment_seed"], r["source"], r["model_seed"]): r
        for r in reference["assignment_results"]
    }
    if (
        ref_rows.keys() != expected_grid
        or reference["records"] != 2158
        or reference["patients"] != 1877
        or reference["assignment_seeds"] != ASSIGNMENTS
        or reference["sources"] != SOURCES
        or reference["model_seeds"] != core.MODEL_SEEDS
    ):
        raise ValueError("reference does not match the locked grid")

    field = (
        np.random.default_rng(NOISE_SEED)
        .standard_normal((reference["records"], int(10 * core.ANALOG_FS)))
        .astype(np.float32)
    )
    field_hash = hashlib.sha256(field.tobytes()).hexdigest()
    original_filter = core._filter_and_quantize
    results = {0.0: reference}
    prediction_roots = {0.0: args.reference_predictions_dir}
    max_raw_error = 0.0
    max_snr_error = 0.0
    try:
        for level in LEVELS_UV[1:]:
            print(f"Evaluating {level:g} uV RMS amplifier-input noise", flush=True)

            def filtered(
                signals_mv: np.ndarray,
                *,
                hp_cutoff_hz: float,
                lp_cutoff_hz: float,
                noise_uv: float = level,
            ) -> tuple[np.ndarray, np.ndarray, float]:
                return filter_with_input_noise(
                    signals_mv,
                    field,
                    noise_uv,
                    hp_cutoff_hz=hp_cutoff_hz,
                    lp_cutoff_hz=lp_cutoff_hz,
                )

            core._filter_and_quantize = filtered
            pred_dir = args.predictions_dir / analog._noise_slug(level)
            run_args = argparse.Namespace(
                ptbxl=args.ptbxl,
                nstdb=args.nstdb,
                baseline_dir=args.baseline_dir,
                predictions_dir=pred_dir,
                assignment_seeds=ASSIGNMENTS,
                sources=SOURCES,
                replicates=1,
                bootstrap_seed=20261222,
                hp_cutoff_hz=0.05,
                lp_cutoff_hz=150.0,
                device=args.device,
                batch_size=args.batch_size,
            )
            result = core.evaluate(run_args)
            if result["assignments"] != reference["assignments"]:
                raise ValueError("NSTDB assignment hashes changed")
            for key in (
                "records",
                "patients",
                "model_seeds",
                "assignment_seeds",
                "sources",
                "nstdb_sha256",
            ):
                if result[key] != reference[key]:
                    raise ValueError(f"reference mismatch in {key}")
            if (
                result["afe_chain"]["model_checkpoint_sha256"]
                != reference["afe_chain"]["model_checkpoint_sha256"]
            ):
                raise ValueError("model checkpoints differ from the reference")
            keys = {
                (r["assignment_seed"], r["source"], r["model_seed"])
                for r in result["assignment_results"]
            }
            if keys != expected_grid:
                raise ValueError("run does not cover the locked grid")
            for row in result["assignment_results"]:
                key = (row["assignment_seed"], row["source"], row["model_seed"])
                if row["assignment_sha256"] != ref_rows[key]["assignment_sha256"]:
                    raise ValueError("assignment hash mismatch")
                max_snr_error = max(
                    max_snr_error,
                    abs(row["achieved_pooled_snr_db"] - core.TARGET_SNR_DB),
                )
            results[level] = result
            prediction_roots[level] = pred_dir
            print(f"Completed input-noise level {level:g} uV", flush=True)
    finally:
        core._filter_and_quantize = original_filter

    conditions = []
    for assignment in ASSIGNMENTS:
        for source_index, source in enumerate(SOURCES):
            for model in core.MODEL_SEEDS:
                bundles: dict[float, dict[str, dict[str, np.ndarray]]] = {}
                # The reference has a 0uv directory. New runs store each level directly.
                for level in LEVELS_UV:
                    root = prediction_roots[level]
                    if level == 0:
                        bundles[level] = analog._load_bundle(root, 0.0, assignment, source, model)
                    else:
                        prefix = f"seed_{model}"
                        assignment_root = root / f"assignment_{assignment}"
                        bundles[level] = {
                            "clean": core._load(root / "clean" / f"{prefix}_raw.npz"),
                            "chain_clean": core._load(root / "clean" / f"{prefix}_chain.npz"),
                            "noisy": core._load(assignment_root / f"{prefix}_{source}_raw.npz"),
                            "chain_noisy": core._load(
                                assignment_root / f"{prefix}_{source}_chain.npz"
                            ),
                        }
                for bundle in bundles.values():
                    for key in ("clean", "noisy"):
                        max_raw_error = max(
                            max_raw_error,
                            float(
                                np.max(
                                    np.abs(
                                        bundle[key]["predictions"]
                                        - bundles[0.0][key]["predictions"]
                                    )
                                )
                            ),
                        )
                bootstrap_seed = 20261222 + assignment + model * 1000 + source_index * 100
                intervals = analog._paired_noise_bootstrap(
                    bundles, LEVELS_UV, replicates=args.replicates, seed=bootstrap_seed
                )
                for level in LEVELS_UV:
                    row = next(
                        r
                        for r in results[level]["assignment_results"]
                        if (r["assignment_seed"], r["source"], r["model_seed"])
                        == (assignment, source, model)
                    )
                    conditions.append(
                        {
                            "amplifier_input_noise_rms_uv": level,
                            "assignment_seed": assignment,
                            "source": source,
                            "model_seed": model,
                            "assignment_sha256": row["assignment_sha256"],
                            "achieved_pooled_snr_db": row["achieved_pooled_snr_db"],
                            "adc_clipped_fraction_clean": row["adc_clipped_fraction_clean"],
                            "adc_clipped_fraction_noisy": row["adc_clipped_fraction_noisy"],
                            **intervals[level],
                        }
                    )
                print(
                    f"Paired bootstrap assignment={assignment} source={source} model={model}",
                    flush=True,
                )
    if max_raw_error > 1e-5 or max_snr_error > 1e-3 or len(conditions) != 225:
        raise ValueError("prediction, SNR, or grid alignment check failed")
    summaries = []
    for level in LEVELS_UV:
        rows = [r for r in conditions if r["amplifier_input_noise_rms_uv"] == level]
        changes = [r["auroc_change_vs_zero_noise_pp"] for r in rows]
        intervals = [r["auroc_change_vs_zero_noise_ci95_pp"] for r in rows]
        summaries.append(
            {
                "amplifier_input_noise_rms_uv": level,
                "condition_count": len(rows),
                "mean_auroc_change_vs_zero_noise_pp": float(mean(changes)),
                "range_auroc_change_vs_zero_noise_pp": [float(min(changes)), float(max(changes))],
                "auroc_change_intervals_excluding_zero": sum(
                    lo > 0 or hi < 0 for lo, hi in intervals
                ),
                "auroc_change_intervals_outside_approx_margin": sum(
                    lo < -0.853 or hi > 0.853 for lo, hi in intervals
                ),
                "mean_macro_f1_change_vs_zero_noise_pp": float(
                    mean(r["macro_f1_change_vs_zero_noise_pp"] for r in rows)
                ),
                "max_adc_clipped_fraction_clean": max(
                    r["adc_clipped_fraction_clean"] for r in rows
                ),
                "max_adc_clipped_fraction_noisy": max(
                    r["adc_clipped_fraction_noisy"] for r in rows
                ),
            }
        )
    return {
        "experiment": "recorded_noise_afe_amplifier_input_noise",
        "protocol": "notes/runs/2026-12-16-amplifier-input-noise-protocol.md",
        "records": reference["records"],
        "patients": reference["patients"],
        "model_seeds": core.MODEL_SEEDS,
        "assignment_seeds": ASSIGNMENTS,
        "sources": SOURCES,
        "levels_uv": LEVELS_UV,
        "noise_seed": NOISE_SEED,
        "noise_field_sha256": field_hash,
        "noise_field_empirical_rms_uv_at_20uv": float(np.std(field, dtype=np.float64) * 20),
        "noise_grid_hz": core.ANALOG_FS,
        "bootstrap_replicates": args.replicates,
        "max_raw_prediction_repeat_error": max_raw_error,
        "max_pooled_snr_error_db": max_snr_error,
        "model_checkpoint_sha256": reference["afe_chain"]["model_checkpoint_sha256"],
        "nstdb_sha256": reference["nstdb_sha256"],
        "assignments": reference["assignments"],
        "interpretation": (
            "One shared white Gaussian field is added on the 1 kHz simulator grid before "
            "the causal filters. RMS is defined on this grid. This simplified input-noise "
            "stress does not model a measured amplifier spectrum. Patient intervals are "
            "pointwise and conditional on the field, models, and recordings. The five "
            "assignments reuse the same three NSTDB recordings."
        ),
        "summaries_by_level": summaries,
        "condition_results": conditions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "ptbxl",
        "nstdb",
        "baseline-dir",
        "reference-results",
        "reference-predictions-dir",
        "predictions-dir",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--replicates", type=int, default=5000)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.replicates < 1:
        parser.error("--replicates must be positive")
    result = evaluate(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    _atomic_json_write(result, args.output)
    print(f"Saved amplifier-input noise results to {args.output}", flush=True)


if __name__ == "__main__":
    main()
