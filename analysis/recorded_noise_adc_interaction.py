"""Measure the patient-level interaction between recorded noise and 8-bit ADC."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

import numpy as np

from afe.adc import quantize
from analysis.evaluate_recorded_noise import FS, LEAD, match_pooled_snr, recorded_windows
from analysis.patient_bootstrap import _load, _WeightedBinaryAUC, macro_auc
from data.ptbxl import load_ptbxl
from run import _evaluate, _load_models
from train_baseline import _atomic_json_write, _device_for

DEFAULT_ASSIGNMENTS = [20261209, 20261210, 20261211, 20261212, 20261213]
DEFAULT_SOURCES = ["bw", "em", "ma"]
MODEL_SEEDS = [0, 1, 2]
ADC_BITS = 8
ADC_FULL_SCALE_V = 5e-3
TARGET_SNR_DB = 12.0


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
        return (
            100 * np.percentile(values[np.isfinite(values)], [2.5, 97.5])
        ).tolist()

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


def _load_archive(path: Path) -> dict[str, np.ndarray]:
    data = _load(path)
    if "record_ids" not in data:
        raise ValueError(f"{path} does not contain record_ids")
    return data


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    if args.replicates < 1:
        raise ValueError("--replicates must be positive")
    if len(set(args.assignment_seeds)) != len(args.assignment_seeds):
        raise ValueError("--assignment-seeds must be distinct")
    if len(set(args.sources)) != len(args.sources):
        raise ValueError("--sources must not contain duplicates")
    if not args.sources or any(source not in {"bw", "em", "ma"} for source in args.sources):
        raise ValueError("--sources must be one or more of bw, em, and ma")

    device = _device_for(args.device)
    models = (
        {}
        if args.reuse_predictions
        else _load_models(MODEL_SEEDS, args.baseline_dir, device, LEAD, FS)
    )
    data = load_ptbxl(
        args.ptbxl,
        LEAD,
        FS,
        10.0,
        cache_dir=args.data_cache,
        cache_mode="read" if args.data_cache is not None else None,
    )
    test = data.folds == 10
    clean_v = data.signals_v[test]
    clean_mv = clean_v * 1_000.0
    labels = data.labels[test]
    record_ids = data.record_ids[test]
    patient_ids = data.patient_ids[test]
    if len(clean_v) != 2_158 or len(np.unique(patient_ids)) != 1_877:
        raise ValueError("expected the 2,158-record, 1,877-patient PTB-XL fold-10 cohort")
    if not np.array_equal(np.unique(data.folds[test]), np.asarray([10])):
        raise ValueError("the evaluation cohort must be official fold 10")

    args.predictions_dir.mkdir(parents=True, exist_ok=True)
    adc_clean_mv, adc_clean_clip_fraction = _quantize_millivolts(clean_mv)
    adc_clean_by_seed: dict[int, dict[str, np.ndarray]] = {}
    clean_reference = {
        "labels": labels,
        "record_ids": record_ids,
        "patient_ids": patient_ids,
    }
    for model_seed in MODEL_SEEDS:
        output_path = args.predictions_dir / "adc8_clean" / f"seed_{model_seed}.npz"
        if args.reuse_predictions:
            adc_clean_by_seed[model_seed] = _load_archive(output_path)
            _check_aligned(clean_reference, adc_clean_by_seed[model_seed])
        else:
            _, probabilities = _evaluate(
                models[model_seed],
                adc_clean_mv,
                labels,
                args.batch_size,
                device,
                return_predictions=True,
            )
            adc_clean_by_seed[model_seed] = _save_predictions(
                output_path, labels, probabilities, record_ids, patient_ids
            )

    assignments_seen: set[str] = set()
    nstdb_hashes = {
        f"{source}.{extension}": hashlib.sha256(
            (args.nstdb / f"{source}.{extension}").read_bytes()
        ).hexdigest()
        for source in args.sources
        for extension in ("hea", "dat")
    }
    assignment_rows: list[dict[str, Any]] = []
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for assignment_seed in args.assignment_seeds:
        prior_run_dir = args.noise_results_root / f"assignment_{assignment_seed}"
        prior_metadata_path = prior_run_dir / "results.json"
        if not prior_metadata_path.is_file():
            raise FileNotFoundError(f"missing completed recorded-noise run: {prior_metadata_path}")
        prior = json.loads(prior_metadata_path.read_text(encoding="utf-8"))
        if int(prior.get("noise_seed", -1)) != assignment_seed:
            raise ValueError(f"noise seed does not match directory: {prior_metadata_path}")
        if prior.get("fold") != 10 or prior.get("sampling_rate_hz") != FS:
            raise ValueError(f"unexpected cohort or sampling rate: {prior_metadata_path}")
        if prior.get("model_seeds") != MODEL_SEEDS:
            raise ValueError(f"unexpected model seeds: {prior_metadata_path}")
        if not all(source in prior.get("sources", []) for source in args.sources):
            raise ValueError(f"requested noise source missing from {prior_metadata_path}")
        prior_hashes = prior.get("nstdb_sha256", {})
        for filename, digest in nstdb_hashes.items():
            if prior_hashes.get(filename) != digest:
                raise ValueError(f"NSTDB checksum mismatch for {filename}")
        if TARGET_SNR_DB not in [float(value) for value in prior.get("snr_db", [])]:
            raise ValueError(f"the 12 dB condition is missing from {prior_metadata_path}")

        assignment_hash = prior.get("recorded_window_assignment_sha256")
        if not assignment_hash or assignment_hash in assignments_seen:
            raise ValueError("missing or repeated NSTDB window assignment hash")
        assignments_seen.add(assignment_hash)

        prediction_dir = prior_run_dir / "predictions"
        clean_by_seed = {
            model_seed: _load_archive(prediction_dir / f"seed_{model_seed}_clean.npz")
            for model_seed in MODEL_SEEDS
        }
        for model_seed in MODEL_SEEDS:
            _check_aligned(adc_clean_by_seed[model_seed], clean_by_seed[model_seed])

        rng = np.random.default_rng(assignment_seed)
        assignments: np.ndarray | None = None
        window_counts: set[int] = set()
        noise_windows: dict[str, np.ndarray] = {}
        n_records, n_samples = clean_mv.shape
        for source in args.sources:
            windows = recorded_windows(args.nstdb, source, n_samples)
            window_counts.add(len(windows))
            if assignments is None:
                assignments = np.concatenate(
                    [
                        rng.permutation(len(windows))
                        for _ in range((n_records + len(windows) - 1) // len(windows))
                    ]
                )[:n_records]
                calculated_hash = hashlib.sha256(
                    np.asarray(assignments, dtype=np.int64).tobytes()
                ).hexdigest()
                if calculated_hash != assignment_hash:
                    raise ValueError(
                        f"assignment {assignment_seed} does not reproduce its saved window hash"
                    )
            noise_windows[source] = windows[assignments]
        if len(window_counts) != 1:
            raise ValueError("NSTDB sources must have the same number of windows")
        if int(prior.get("recorded_window_count", -1)) != next(iter(window_counts)):
            raise ValueError(f"recorded window count differs in {prior_metadata_path}")

        for source in args.sources:
            noisy_mv, achieved_snr_db = match_pooled_snr(
                clean_mv, noise_windows[source], TARGET_SNR_DB
            )
            prior_condition = prior["conditions"][f"{source}_{TARGET_SNR_DB}db"]
            if not np.isclose(
                achieved_snr_db,
                prior_condition["achieved_pooled_snr_db"],
                rtol=0.0,
                atol=1e-9,
            ):
                raise ValueError(f"recomputed SNR differs from saved {source} condition")
            adc_noisy_mv, clipped_fraction = _quantize_millivolts(noisy_mv)

            for model_seed in MODEL_SEEDS:
                noise_path = prediction_dir / (
                    f"seed_{model_seed}_{source}_{TARGET_SNR_DB}db.npz"
                )
                noise_only = _load_archive(noise_path)
                _check_aligned(clean_by_seed[model_seed], noise_only)
                output_path = (
                    args.predictions_dir
                    / f"assignment_{assignment_seed}"
                    / f"seed_{model_seed}_{source}_12.0db_adc8.npz"
                )
                if args.reuse_predictions:
                    adc_noisy = _load_archive(output_path)
                    _check_aligned(clean_by_seed[model_seed], adc_noisy)
                else:
                    _, adc_noisy_probabilities = _evaluate(
                        models[model_seed],
                        adc_noisy_mv,
                        labels,
                        args.batch_size,
                        device,
                        return_predictions=True,
                    )
                    adc_noisy = _save_predictions(
                        output_path,
                        labels,
                        adc_noisy_probabilities,
                        record_ids,
                        patient_ids,
                    )
                print(
                    f"Bootstrapping assignment={assignment_seed} "
                    f"source={source} model_seed={model_seed}",
                    flush=True,
                )
                interval = _interaction_interval(
                    clean_by_seed[model_seed],
                    adc_clean_by_seed[model_seed],
                    noise_only,
                    adc_noisy,
                    replicates=args.replicates,
                    seed=args.bootstrap_seed
                    + assignment_seed
                    + int(model_seed) * 1_000
                    + args.sources.index(source) * 100,
                )
                row = {
                    "assignment_seed": int(assignment_seed),
                    "assignment_sha256": assignment_hash,
                    "source": source,
                    "target_pooled_snr_db": TARGET_SNR_DB,
                    "achieved_pooled_snr_db": float(achieved_snr_db),
                    "model_seed": int(model_seed),
                    "adc_bits": ADC_BITS,
                    "adc_half_range_mv": 1_000 * ADC_FULL_SCALE_V,
                    "adc_lsb_uv": 1e6 * 2 * ADC_FULL_SCALE_V / (2**ADC_BITS),
                    "adc_clipped_fraction": clipped_fraction,
                    "archive_metrics": {
                        "clean": macro_auc(
                            labels, clean_by_seed[model_seed]["predictions"]
                        ),
                        "noise_only": macro_auc(labels, noise_only["predictions"]),
                        "adc_clean": macro_auc(
                            labels, adc_clean_by_seed[model_seed]["predictions"]
                        ),
                        "noise_adc": macro_auc(labels, adc_noisy["predictions"]),
                    },
                    **interval,
                }
                assignment_rows.append(row)
                grouped[(source, int(model_seed))].append(row)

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
        "experiment": "recorded_noise_by_8bit_adc_interaction",
        "sampling_rate_hz": FS,
        "lead": LEAD,
        "fold": 10,
        "records": int(len(labels)),
        "patients": int(len(np.unique(patient_ids))),
        "model_seeds": MODEL_SEEDS,
        "assignment_seeds": args.assignment_seeds,
        "assignment_count": len(args.assignment_seeds),
        "sources": args.sources,
        "nstdb_sha256": nstdb_hashes,
        "target_pooled_snr_db": TARGET_SNR_DB,
        "adc_bits": ADC_BITS,
        "adc_half_range_mv": 1_000 * ADC_FULL_SCALE_V,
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
            "(noise plus ADC minus ADC only) minus (noise only minus clean), "
            "reported in macro-AUROC percentage points."
        ),
        "assignment_results": assignment_rows,
        "summaries_by_source_and_model_seed": summaries,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ptbxl", type=Path, required=True)
    parser.add_argument("--nstdb", type=Path, required=True)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--data-cache", type=Path)
    parser.add_argument("--noise-results-root", type=Path, required=True)
    parser.add_argument("--predictions-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--assignment-seeds", type=int, nargs="+", default=DEFAULT_ASSIGNMENTS
    )
    parser.add_argument(
        "--sources", choices=("bw", "em", "ma"), nargs="+", default=DEFAULT_SOURCES
    )
    parser.add_argument("--replicates", type=int, default=5_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261216)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--reuse-predictions",
        action="store_true",
        help="Use saved ADC prediction archives and recompute the paired intervals only",
    )
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = evaluate(args)
    _atomic_json_write(result, args.output)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
