"""Replicate the recorded-noise by 8-bit ADC interaction on Ningbo ECGs."""

from __future__ import annotations

import argparse
import hashlib
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

import numpy as np

from afe.adc import quantize
from analysis.evaluate_ningbo import CODES, load_cohort
from analysis.evaluate_recorded_noise import FS, LEAD, match_pooled_snr, recorded_windows
from analysis.patient_bootstrap import _WeightedBinaryAUC, macro_auc
from run import _evaluate, _load_models
from train_baseline import _atomic_json_write, _device_for

DEFAULT_ASSIGNMENTS = [20261209, 20261210, 20261211, 20261212, 20261213]
DEFAULT_SOURCES = ["bw", "em", "ma"]
MODEL_SEEDS = [0, 1, 2]
ADC_BITS = 8
ADC_FULL_SCALE_V = 5e-3
TARGET_SNR_DB = 12.0
EXPECTED_RECORDS = 16_787
EXPECTED_HEADERS = 34_905


def _condition_key(source: str) -> str:
    return f"{source}_{TARGET_SNR_DB}db"


def _check_aligned(reference: dict[str, np.ndarray], current: dict[str, np.ndarray]) -> None:
    for key in ("record_ids", "patient_ids", "labels"):
        if key not in reference or key not in current:
            raise ValueError(f"prediction archives must include {key}")
        if not np.array_equal(reference[key], current[key]):
            raise ValueError(f"prediction archives disagree on {key}")


def _save_predictions(
    path: Path,
    labels: np.ndarray,
    probabilities: np.ndarray,
    record_ids: np.ndarray,
    patient_ids: np.ndarray,
) -> dict[str, np.ndarray]:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        labels=labels,
        predictions=probabilities,
        record_ids=record_ids,
        patient_ids=patient_ids,
    )
    return {
        "labels": labels,
        "predictions": probabilities,
        "record_ids": record_ids,
        "patient_ids": patient_ids,
    }


def _quantize_millivolts(signals_mv: np.ndarray) -> tuple[np.ndarray, float]:
    signals_v = np.asarray(signals_mv, dtype=np.float32) / 1_000.0
    lsb_v = 2 * ADC_FULL_SCALE_V / (2**ADC_BITS)
    upper_limit_v = ADC_FULL_SCALE_V - lsb_v
    clipped_fraction = float(
        np.mean((signals_v < -ADC_FULL_SCALE_V) | (signals_v >= upper_limit_v))
    )
    quantized_mv = quantize(signals_v, ADC_BITS, ADC_FULL_SCALE_V) * 1_000.0
    return quantized_mv.astype(np.float32), clipped_fraction


def _macro_f1(
    labels: np.ndarray, predictions: np.ndarray, record_weights: np.ndarray | None = None
) -> float:
    binary = predictions >= 0.5
    weights = (
        np.ones(labels.shape[0], dtype=np.float64)
        if record_weights is None
        else np.asarray(record_weights, dtype=np.float64)
    )
    labels_float = labels.astype(np.float64)
    binary_float = binary.astype(np.float64)
    tp = np.sum(weights[:, None] * labels_float * binary_float, axis=0)
    fp = np.sum(weights[:, None] * (1 - labels_float) * binary_float, axis=0)
    fn = np.sum(weights[:, None] * labels_float * (1 - binary_float), axis=0)
    denominator = 2 * tp + fp + fn
    scores = np.divide(2 * tp, denominator, out=np.zeros_like(tp), where=denominator > 0)
    return float(np.mean(scores))


def _weighted_macro_auc(
    specifications: list[_WeightedBinaryAUC], record_weights: np.ndarray
) -> float:
    scores = [spec.score(record_weights) for spec in specifications]
    valid = [score for score in scores if score is not None]
    if not valid:
        raise ValueError("this bootstrap draw has no label with both classes")
    return float(np.mean(valid))


def _interaction_interval(
    clean: dict[str, np.ndarray],
    adc_clean: dict[str, np.ndarray],
    noisy: dict[str, np.ndarray],
    adc_noisy: dict[str, np.ndarray],
    *,
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    for current in (adc_clean, noisy, adc_noisy):
        _check_aligned(clean, current)

    labels = clean["labels"]
    patient_ids = clean["patient_ids"]
    unique_patients, patient_index = np.unique(patient_ids, return_inverse=True)
    class_indices = [
        index
        for index in range(labels.shape[1])
        if np.unique(labels[:, index]).size == 2
    ]
    predictions = {
        "clean": clean["predictions"],
        "adc_clean": adc_clean["predictions"],
        "noisy": noisy["predictions"],
        "adc_noisy": adc_noisy["predictions"],
    }
    auc_specs = {
        condition: [
            _WeightedBinaryAUC(labels[:, index], values[:, index])
            for index in class_indices
        ]
        for condition, values in predictions.items()
    }
    point_auc = {
        condition: macro_auc(labels, values) for condition, values in predictions.items()
    }
    point_f1 = {
        condition: _macro_f1(labels, values) for condition, values in predictions.items()
    }

    rng = np.random.default_rng(seed)
    auc_interactions = np.full(replicates, np.nan, dtype=np.float64)
    f1_interactions = np.full(replicates, np.nan, dtype=np.float64)
    auc_adc_clean = np.full(replicates, np.nan, dtype=np.float64)
    auc_adc_noisy = np.full(replicates, np.nan, dtype=np.float64)
    f1_adc_clean = np.empty(replicates, dtype=np.float64)
    f1_adc_noisy = np.empty(replicates, dtype=np.float64)

    for draw in range(replicates):
        sampled_patients = rng.integers(
            0, len(unique_patients), size=len(unique_patients)
        )
        patient_weights = np.bincount(sampled_patients, minlength=len(unique_patients))
        record_weights = patient_weights[patient_index]
        draw_f1 = {
            condition: _macro_f1(labels, values, record_weights)
            for condition, values in predictions.items()
        }
        f1_adc_clean[draw] = draw_f1["adc_clean"] - draw_f1["clean"]
        f1_adc_noisy[draw] = draw_f1["adc_noisy"] - draw_f1["noisy"]
        f1_interactions[draw] = f1_adc_noisy[draw] - f1_adc_clean[draw]
        try:
            draw_auc = {
                condition: _weighted_macro_auc(specs, record_weights)
                for condition, specs in auc_specs.items()
            }
            auc_adc_clean[draw] = draw_auc["adc_clean"] - draw_auc["clean"]
            auc_adc_noisy[draw] = draw_auc["adc_noisy"] - draw_auc["noisy"]
            auc_interactions[draw] = auc_adc_noisy[draw] - auc_adc_clean[draw]
        except ValueError:
            continue

    valid_auc = np.isfinite(auc_interactions)
    if not np.any(valid_auc):
        raise ValueError("all bootstrap draws lacked both classes for every label")

    def interval_pp(values: np.ndarray) -> list[float]:
        return (100 * np.percentile(values[np.isfinite(values)], [2.5, 97.5])).tolist()

    point_adc_clean = point_auc["adc_clean"] - point_auc["clean"]
    point_adc_noisy = point_auc["adc_noisy"] - point_auc["noisy"]
    point_f1_adc_clean = point_f1["adc_clean"] - point_f1["clean"]
    point_f1_adc_noisy = point_f1["adc_noisy"] - point_f1["noisy"]
    return {
        "macro_auroc": point_auc,
        "macro_f1": point_f1,
        "adc_effect_without_noise_pp": 100 * point_adc_clean,
        "adc_effect_without_noise_ci95_pp": interval_pp(auc_adc_clean),
        "adc_effect_with_noise_pp": 100 * point_adc_noisy,
        "adc_effect_with_noise_ci95_pp": interval_pp(auc_adc_noisy),
        "auroc_interaction_pp": 100 * (point_adc_noisy - point_adc_clean),
        "auroc_interaction_ci95_pp": interval_pp(auc_interactions),
        "macro_f1_adc_effect_without_noise_pp": 100 * point_f1_adc_clean,
        "macro_f1_adc_effect_with_noise_pp": 100 * point_f1_adc_noisy,
        "macro_f1_interaction_pp": 100 * (point_f1_adc_noisy - point_f1_adc_clean),
        "macro_f1_interaction_ci95_pp": interval_pp(f1_interactions),
        "patient_clusters": int(len(unique_patients)),
        "valid_bootstrap_replicates": int(np.count_nonzero(valid_auc)),
        "macro_f1_valid_bootstrap_replicates": int(
            np.count_nonzero(np.isfinite(f1_interactions))
        ),
        "bootstrap_seed": int(seed),
    }


def _predict(
    model: Any,
    signals_mv: np.ndarray,
    labels: np.ndarray,
    *,
    batch_size: int,
    device: Any,
    record_ids: np.ndarray,
    patient_ids: np.ndarray,
    output_path: Path,
) -> dict[str, np.ndarray]:
    _, probabilities = _evaluate(
        model, signals_mv, labels, batch_size, device, return_predictions=True
    )
    return _save_predictions(output_path, labels, probabilities, record_ids, patient_ids)


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    if args.replicates < 1:
        raise ValueError("--replicates must be positive")
    if len(set(args.assignment_seeds)) != len(args.assignment_seeds):
        raise ValueError("--assignment-seeds must be distinct")
    if not args.sources or len(set(args.sources)) != len(args.sources):
        raise ValueError("--sources must be nonempty and distinct")
    if any(source not in {"bw", "em", "ma"} for source in args.sources):
        raise ValueError("--sources must be one or more of bw, em, and ma")

    device = _device_for(args.device)
    models = _load_models(MODEL_SEEDS, args.baseline_dir, device, LEAD, FS)
    inputs_v, labels, record_ids, cohort = load_cohort(args.ningbo)
    if cohort["total_records"] != EXPECTED_HEADERS:
        raise ValueError(f"expected {EXPECTED_HEADERS} Ningbo source headers")
    if len(inputs_v) != EXPECTED_RECORDS or len(np.unique(record_ids)) != EXPECTED_RECORDS:
        raise ValueError(f"expected {EXPECTED_RECORDS} labeled unique Ningbo patients")
    patient_ids = record_ids.copy()
    if len(np.unique(patient_ids)) != len(record_ids):
        raise ValueError("Ningbo record IDs must be the patient clusters")

    clean_mv = inputs_v * 1_000.0
    clean_reference = {
        "labels": labels,
        "record_ids": record_ids,
        "patient_ids": patient_ids,
    }
    args.predictions_dir.mkdir(parents=True, exist_ok=True)
    adc_clean_mv, adc_clean_clip_fraction = _quantize_millivolts(clean_mv)
    clean_archives: dict[int, dict[str, np.ndarray]] = {}
    adc_clean_archives: dict[int, dict[str, np.ndarray]] = {}

    for model_seed in MODEL_SEEDS:
        clean_archives[model_seed] = _predict(
            models[model_seed],
            clean_mv,
            labels,
            batch_size=args.batch_size,
            device=device,
            record_ids=record_ids,
            patient_ids=patient_ids,
            output_path=args.predictions_dir / "clean" / f"seed_{model_seed}.npz",
        )
        adc_clean_archives[model_seed] = _predict(
            models[model_seed],
            adc_clean_mv,
            labels,
            batch_size=args.batch_size,
            device=device,
            record_ids=record_ids,
            patient_ids=patient_ids,
            output_path=args.predictions_dir
            / "adc8_clean"
            / f"seed_{model_seed}.npz",
        )
        _check_aligned(clean_reference, clean_archives[model_seed])
        _check_aligned(clean_reference, adc_clean_archives[model_seed])

    checkpoint_hashes = {
        str(model_seed): hashlib.sha256(
            (args.baseline_dir / f"seed_{model_seed}" / "best.pt").read_bytes()
        ).hexdigest()
        for model_seed in MODEL_SEEDS
    }
    nstdb_hashes = {
        f"{source}.{extension}": hashlib.sha256(
            (args.nstdb / f"{source}.{extension}").read_bytes()
        ).hexdigest()
        for source in args.sources
        for extension in ("hea", "dat")
    }

    assignment_rows: list[dict[str, Any]] = []
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    assignment_hashes: set[str] = set()
    for assignment_seed in args.assignment_seeds:
        rng = np.random.default_rng(assignment_seed)
        assignments: np.ndarray | None = None
        n_window_counts: set[int] = set()
        noise_by_source: dict[str, np.ndarray] = {}

        for source in args.sources:
            windows = recorded_windows(args.nstdb, source, clean_mv.shape[1])
            n_window_counts.add(len(windows))
            if assignments is None:
                window_count = len(windows)
                assignments = np.concatenate(
                    [
                        rng.permutation(window_count)
                        for _ in range((len(clean_mv) + window_count - 1) // window_count)
                    ]
                )[: len(clean_mv)]
                assignment_hash = hashlib.sha256(
                    np.asarray(assignments, dtype=np.int64).tobytes()
                ).hexdigest()
                if assignment_hash in assignment_hashes:
                    raise ValueError("two assignment seeds produced the same permutation")
                assignment_hashes.add(assignment_hash)
            noise_by_source[source] = windows[assignments]

        if len(n_window_counts) != 1:
            raise ValueError("NSTDB sources must have the same number of windows")
        recorded_window_count = next(iter(n_window_counts))

        for source in args.sources:
            noisy_mv, achieved_snr_db = match_pooled_snr(
                clean_mv, noise_by_source[source], TARGET_SNR_DB
            )
            if abs(achieved_snr_db - TARGET_SNR_DB) > 1e-6:
                raise ValueError(f"{source} assignment {assignment_seed} missed 12 dB SNR")
            adc_noisy_mv, adc_noisy_clip_fraction = _quantize_millivolts(noisy_mv)
            print(
                f"Inference assignment={assignment_seed} source={source} "
                f"snr={achieved_snr_db:.9f} dB",
                flush=True,
            )

            for model_seed in MODEL_SEEDS:
                noise_archive = _predict(
                    models[model_seed],
                    noisy_mv,
                    labels,
                    batch_size=args.batch_size,
                    device=device,
                    record_ids=record_ids,
                    patient_ids=patient_ids,
                    output_path=args.predictions_dir
                    / f"assignment_{assignment_seed}"
                    / f"seed_{model_seed}_{source}_12.0db.npz",
                )
                adc_noisy_archive = _predict(
                    models[model_seed],
                    adc_noisy_mv,
                    labels,
                    batch_size=args.batch_size,
                    device=device,
                    record_ids=record_ids,
                    patient_ids=patient_ids,
                    output_path=args.predictions_dir
                    / f"assignment_{assignment_seed}"
                    / f"seed_{model_seed}_{source}_12.0db_adc8.npz",
                )
                _check_aligned(clean_archives[model_seed], noise_archive)
                _check_aligned(clean_archives[model_seed], adc_noisy_archive)
                print(
                    f"Bootstrap assignment={assignment_seed} source={source} "
                    f"model_seed={model_seed}",
                    flush=True,
                )
                interval = _interaction_interval(
                    clean_archives[model_seed],
                    adc_clean_archives[model_seed],
                    noise_archive,
                    adc_noisy_archive,
                    replicates=args.replicates,
                    seed=(
                        args.bootstrap_seed
                        + assignment_seed
                        + model_seed * 1_000
                        + args.sources.index(source) * 100
                    ),
                )
                row = {
                    "assignment_seed": int(assignment_seed),
                    "assignment_sha256": assignment_hash,
                    "source": source,
                    "target_pooled_snr_db": TARGET_SNR_DB,
                    "achieved_pooled_snr_db": float(achieved_snr_db),
                    "model_seed": model_seed,
                    "adc_bits": ADC_BITS,
                    "adc_half_range_mv": ADC_FULL_SCALE_V * 1_000.0,
                    "adc_lsb_uv": 1e6 * 2 * ADC_FULL_SCALE_V / (2**ADC_BITS),
                    "adc_clean_clipped_fraction": adc_clean_clip_fraction,
                    "adc_noisy_clipped_fraction": adc_noisy_clip_fraction,
                    "archive_metrics": {
                        "clean": macro_auc(labels, clean_archives[model_seed]["predictions"]),
                        "adc_clean": macro_auc(
                            labels, adc_clean_archives[model_seed]["predictions"]
                        ),
                        "noise_only": macro_auc(labels, noise_archive["predictions"]),
                        "noise_adc": macro_auc(labels, adc_noisy_archive["predictions"]),
                    },
                    **interval,
                }
                assignment_rows.append(row)
                grouped[(source, model_seed)].append(row)

            del noisy_mv, adc_noisy_mv, noise_by_source[source]

        if len(assignment_hashes) != len(assignment_rows) // (
            len(args.sources) * len(MODEL_SEEDS)
        ):
            raise ValueError("assignment hash count does not match completed assignments")

    summaries = []
    for (source, model_seed), rows in sorted(grouped.items()):
        effects = np.asarray(
            [row["auroc_interaction_pp"] for row in rows], dtype=np.float64
        )
        lower = np.asarray(
            [row["auroc_interaction_ci95_pp"][0] for row in rows], dtype=np.float64
        )
        upper = np.asarray(
            [row["auroc_interaction_ci95_pp"][1] for row in rows], dtype=np.float64
        )
        summaries.append(
            {
                "source": source,
                "model_seed": model_seed,
                "assignment_count": len(rows),
                "mean_assignment_interaction_pp": float(mean(effects)),
                "sd_across_assignments_pp": float(pstdev(effects)),
                "assignment_range_interaction_pp": [
                    float(np.min(effects)),
                    float(np.max(effects)),
                ],
                "patient_intervals_excluding_zero": int(
                    np.count_nonzero((lower > 0) | (upper < 0))
                ),
                "patient_intervals_including_zero": int(
                    np.count_nonzero((lower <= 0) & (upper >= 0))
                ),
            }
        )

    return {
        "experiment": "ningbo_recorded_noise_by_8bit_adc_interaction",
        "dataset": "PhysioNet ECG Arrhythmia v1.0.0, Ningbo First Hospital",
        "sampling_rate_hz": FS,
        "lead": LEAD,
        "records": len(labels),
        "patients": len(np.unique(patient_ids)),
        "cohort_counts": cohort,
        "class_order": ["NORM", "MI", "STTC", "CD", "HYP"],
        "diagnosis_codes": {name: sorted(codes) for name, codes in CODES.items()},
        "model_seeds": MODEL_SEEDS,
        "evaluator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "checkpoint_sha256": checkpoint_hashes,
        "assignment_seeds": args.assignment_seeds,
        "assignment_count": len(args.assignment_seeds),
        "sources": args.sources,
        "recorded_window_count": recorded_window_count,
        "nstdb_sha256": nstdb_hashes,
        "target_pooled_snr_db": TARGET_SNR_DB,
        "adc_bits": ADC_BITS,
        "adc_half_range_mv": ADC_FULL_SCALE_V * 1_000.0,
        "adc_lsb_uv": 1e6 * 2 * ADC_FULL_SCALE_V / (2**ADC_BITS),
        "adc_clean_clipped_fraction": adc_clean_clip_fraction,
        "patient_bootstrap_replicates": args.replicates,
        "patient_bootstrap_seed_policy": (
            "The same patient resample is used for all four paired conditions "
            "within each source, assignment, and model seed."
        ),
        "assignment_interpretation": (
            "The five assignments permute the same NSTDB recordings. Patient "
            "intervals are conditional on each assignment; assignment ranges "
            "are descriptive and are not independent session-level replicates."
        ),
        "primary_contrast": (
            "(noise plus ADC minus noise only) minus "
            "(clean plus ADC minus clean), in macro-AUROC percentage points."
        ),
        "assignment_results": assignment_rows,
        "summaries_by_source_and_model_seed": summaries,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ningbo", type=Path, required=True)
    parser.add_argument("--nstdb", type=Path, required=True)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--predictions-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--assignment-seeds", type=int, nargs="+", default=DEFAULT_ASSIGNMENTS)
    parser.add_argument("--sources", choices=("bw", "em", "ma"), nargs="+", default=DEFAULT_SOURCES)
    parser.add_argument("--replicates", type=int, default=5_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261217)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    _atomic_json_write(evaluate(args), args.output)


if __name__ == "__main__":
    main()
