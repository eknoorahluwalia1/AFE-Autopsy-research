"""Measure recorded-noise interaction with a filtered, quantized AFE chain."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

import numpy as np
import pandas as pd
from scipy import signal

from afe.adc import quantize
from afe.filters import design_butter_sos
from analysis.evaluate_recorded_noise import FS, LEAD, match_pooled_snr, recorded_windows
from analysis.patient_bootstrap import _WeightedBinaryAUC, _load, macro_auc
from data.ptbxl import CLASSES, _parse_scp_codes, _read_record_signal
from run import _evaluate, _load_models
from train_baseline import _atomic_json_write, _device_for

DEFAULT_ASSIGNMENTS = [20261209, 20261210, 20261211, 20261212, 20261213]
DEFAULT_SOURCES = ["bw", "em", "ma"]
MODEL_SEEDS = [0, 1, 2]
TARGET_SNR_DB = 12.0
ANALOG_FS = 1_000.0
HP_ORDER = 1
LP_ORDER = 2
ADC_BITS = 8
ADC_FULL_SCALE_V = 5e-3


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_fold10(root: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load only labeled fold-10 lead-II waveforms needed by this experiment."""
    database_file = root / "ptbxl_database.csv"
    statements_file = root / "scp_statements.csv"
    if not database_file.is_file() or not statements_file.is_file():
        raise FileNotFoundError(f"PTB-XL metadata was not found under {root}")

    metadata = pd.read_csv(database_file)
    statements = pd.read_csv(statements_file)
    if "scp_code" in statements.columns:
        statements = statements.set_index("scp_code")
    elif statements.columns[0].startswith("Unnamed:"):
        statements = statements.set_index(statements.columns[0])
    for required in ("diagnostic", "diagnostic_class"):
        if required not in statements.columns:
            raise ValueError(f"{statements_file} is missing {required!r}")
    for required in ("ecg_id", "patient_id", "strat_fold", "scp_codes", "filename_hr"):
        if required not in metadata.columns:
            raise ValueError(f"{database_file} is missing {required!r}")

    is_diagnostic = pd.to_numeric(statements["diagnostic"], errors="coerce").fillna(0).astype(bool)
    superclass_by_code = {
        str(code): str(row["diagnostic_class"])
        for code, row in statements.loc[is_diagnostic].iterrows()
        if pd.notna(row["diagnostic_class"])
        and str(row["diagnostic_class"]) in CLASSES
    }

    fold10_rows = metadata.loc[pd.to_numeric(metadata["strat_fold"], errors="raise") == 10]
    records: list[tuple[str, int, int, np.ndarray]] = []
    for row in fold10_rows.itertuples(index=False):
        labels = np.zeros(len(CLASSES), dtype=np.float32)
        for code in _parse_scp_codes(row.scp_codes):
            superclass = superclass_by_code.get(str(code))
            if superclass is not None:
                labels[CLASSES.index(superclass)] = 1.0
        if labels.any():
            records.append(
                (str(row.filename_hr), int(row.ecg_id), int(row.patient_id), labels)
            )

    if not records:
        raise ValueError("PTB-XL fold 10 contains no labeled records")
    signals = np.empty((len(records), 10 * FS), dtype=np.float32)
    for index, (relative_path, _, _, _) in enumerate(records):
        signals[index] = _read_record_signal(
            root, relative_path, LEAD, FS, 10 * FS
        )
        if (index + 1) % 250 == 0 or index + 1 == len(records):
            print(f"Loaded {index + 1}/{len(records)} fold-10 signals", flush=True)
    labels = np.stack([row[3] for row in records]).astype(np.float32, copy=False)
    record_ids = np.fromiter((row[1] for row in records), dtype=np.int32, count=len(records))
    patient_ids = np.fromiter((row[2] for row in records), dtype=np.int32, count=len(records))
    return signals, labels, record_ids, patient_ids


def _resample_rows(values: np.ndarray, fs_in: float, fs_out: float) -> np.ndarray:
    """Linear interpolation matching afe.filters.resample for a batch of rows."""
    if values.ndim != 2 or fs_in <= 0 or fs_out <= 0:
        raise ValueError("resampling expects a records-by-samples array and positive rates")
    n_out = int(np.floor(values.shape[-1] * fs_out / fs_in))
    positions = np.arange(n_out, dtype=np.float64) * fs_in / fs_out
    left = np.floor(positions).astype(np.int64)
    right = np.minimum(left + 1, values.shape[-1] - 1)
    fraction = (positions - left).astype(np.float32)
    return values[:, left] * (1.0 - fraction) + values[:, right] * fraction


def _filter_and_quantize(
    signals_mv: np.ndarray,
    *,
    hp_cutoff_hz: float,
    lp_cutoff_hz: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run 500 Hz ECGs through a 1 kHz analog-grid filter, sampler, and ADC."""
    signals_v = np.asarray(signals_mv, dtype=np.float32) / 1_000.0
    n_samples = signals_v.shape[-1]
    if signals_v.ndim != 2 or n_samples != 10 * FS:
        raise ValueError(f"expected records-by-{10 * FS} 500 Hz signals")

    # The 500 Hz inputs and recorded noise are linearly interpolated onto the
    # simulator's 1 kHz analog grid before the causal filters are applied.
    analog = _resample_rows(signals_v, FS, ANALOG_FS)
    highpass_sos = design_butter_sos(HP_ORDER, hp_cutoff_hz, ANALOG_FS, "highpass")
    lowpass_sos = design_butter_sos(LP_ORDER, lp_cutoff_hz, ANALOG_FS, "lowpass")
    filtered = signal.sosfilt(highpass_sos, analog, axis=-1)
    filtered = signal.sosfilt(lowpass_sos, filtered, axis=-1)
    sampled_v = _resample_rows(filtered, ANALOG_FS, FS).astype(np.float32, copy=False)

    lsb_v = 2 * ADC_FULL_SCALE_V / (2**ADC_BITS)
    upper_limit_v = ADC_FULL_SCALE_V - lsb_v
    clipped_fraction = float(
        np.mean((sampled_v < -ADC_FULL_SCALE_V) | (sampled_v >= upper_limit_v))
    )
    filtered_mv = sampled_v * 1_000.0
    quantized_mv = (
        quantize(sampled_v, ADC_BITS, ADC_FULL_SCALE_V) * 1_000.0
    ).astype(np.float32, copy=False)
    if not np.isfinite(filtered_mv).all() or not np.isfinite(quantized_mv).all():
        raise ValueError("the AFE chain produced non-finite samples")
    return filtered_mv, quantized_mv, clipped_fraction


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


def _check_aligned(reference: dict[str, np.ndarray], current: dict[str, np.ndarray]) -> None:
    for key in ("record_ids", "patient_ids", "labels"):
        if key not in reference or key not in current:
            raise ValueError(f"prediction archives must include {key}")
        if not np.array_equal(reference[key], current[key]):
            raise ValueError(f"prediction archives disagree on {key}")


def _load_archive(path: Path) -> dict[str, np.ndarray]:
    data = _load(path)
    if "record_ids" not in data:
        raise ValueError(f"{path} does not contain record_ids")
    return data


def _macro_f1(
    labels: np.ndarray,
    predictions: np.ndarray,
    record_weights: np.ndarray | None = None,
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
    chain_clean: dict[str, np.ndarray],
    noisy: dict[str, np.ndarray],
    chain_noisy: dict[str, np.ndarray],
    *,
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    for current in (chain_clean, noisy, chain_noisy):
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
        "chain_clean": chain_clean["predictions"],
        "noisy": noisy["predictions"],
        "chain_noisy": chain_noisy["predictions"],
    }
    auc_specs = {
        name: [
            _WeightedBinaryAUC(labels[:, index], values[:, index])
            for index in class_indices
        ]
        for name, values in predictions.items()
    }
    point_auc = {
        name: macro_auc(labels, values) for name, values in predictions.items()
    }
    point_f1 = {
        name: _macro_f1(labels, values) for name, values in predictions.items()
    }

    rng = np.random.default_rng(seed)
    auc_interactions = np.full(replicates, np.nan, dtype=np.float64)
    f1_interactions = np.empty(replicates, dtype=np.float64)
    for draw in range(replicates):
        sampled_patients = rng.integers(
            0, len(unique_patients), size=len(unique_patients)
        )
        patient_weights = np.bincount(sampled_patients, minlength=len(unique_patients))
        record_weights = patient_weights[patient_index]
        f1 = {
            name: _macro_f1(labels, values, record_weights)
            for name, values in predictions.items()
        }
        f1_interactions[draw] = (f1["chain_noisy"] - f1["noisy"]) - (
            f1["chain_clean"] - f1["clean"]
        )
        try:
            auc = {
                name: _weighted_macro_auc(specs, record_weights)
                for name, specs in auc_specs.items()
            }
            auc_interactions[draw] = (auc["chain_noisy"] - auc["noisy"]) - (
                auc["chain_clean"] - auc["clean"]
            )
        except ValueError:
            continue

    valid_auc = np.isfinite(auc_interactions)
    if not np.any(valid_auc):
        raise ValueError("all bootstrap draws lacked both classes for every label")

    def interval_pp(values: np.ndarray) -> list[float]:
        return (100 * np.percentile(values[np.isfinite(values)], [2.5, 97.5])).tolist()

    effect_clean = point_auc["chain_clean"] - point_auc["clean"]
    effect_noisy = point_auc["chain_noisy"] - point_auc["noisy"]
    effect_clean_f1 = point_f1["chain_clean"] - point_f1["clean"]
    effect_noisy_f1 = point_f1["chain_noisy"] - point_f1["noisy"]
    return {
        "macro_auroc": point_auc,
        "macro_f1": point_f1,
        "chain_effect_without_noise_pp": 100 * effect_clean,
        "chain_effect_with_noise_pp": 100 * effect_noisy,
        "auroc_interaction_pp": 100 * (effect_noisy - effect_clean),
        "auroc_interaction_ci95_pp": interval_pp(auc_interactions),
        "chain_effect_without_noise_macro_f1_pp": 100 * effect_clean_f1,
        "chain_effect_with_noise_macro_f1_pp": 100 * effect_noisy_f1,
        "macro_f1_interaction_pp": 100 * (effect_noisy_f1 - effect_clean_f1),
        "macro_f1_interaction_ci95_pp": interval_pp(f1_interactions),
        "patient_clusters": int(len(unique_patients)),
        "valid_bootstrap_replicates": int(np.count_nonzero(valid_auc)),
        "macro_f1_valid_bootstrap_replicates": int(
            np.count_nonzero(np.isfinite(f1_interactions))
        ),
        "bootstrap_seed": int(seed),
    }


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    if args.replicates < 1:
        raise ValueError("--replicates must be positive")
    if len(set(args.assignment_seeds)) != len(args.assignment_seeds):
        raise ValueError("--assignment-seeds must be distinct")
    if len(set(args.sources)) != len(args.sources) or not args.sources:
        raise ValueError("--sources must be non-empty and contain no duplicates")
    if any(source not in {"bw", "em", "ma"} for source in args.sources):
        raise ValueError("--sources must be selected from bw, em, and ma")

    device = _device_for(args.device)
    models = _load_models(MODEL_SEEDS, args.baseline_dir, device, LEAD, FS)
    signals_v, labels, record_ids, patient_ids = _load_fold10(args.ptbxl)
    clean_mv = signals_v * 1_000.0
    if len(clean_mv) != 2_158 or len(np.unique(patient_ids)) != 1_877:
        raise ValueError("expected the 2,158-record, 1,877-patient PTB-XL fold-10 cohort")

    clean_reference = {
        "labels": labels,
        "record_ids": record_ids,
        "patient_ids": patient_ids,
    }
    args.predictions_dir.mkdir(parents=True, exist_ok=True)
    raw_clean_by_seed: dict[int, dict[str, np.ndarray]] = {}
    chain_clean_by_seed: dict[int, dict[str, np.ndarray]] = {}
    checkpoint_hashes = {}
    clean_reference_max_abs_error = {}

    print(f"Evaluating {len(clean_mv)} fold-10 records on {device}", flush=True)
    _, chain_clean_mv, clean_clip_fraction = _filter_and_quantize(
        clean_mv,
        hp_cutoff_hz=args.hp_cutoff_hz,
        lp_cutoff_hz=args.lp_cutoff_hz,
    )
    for model_seed, model in models.items():
        checkpoint_path = args.baseline_dir / f"seed_{model_seed}" / "best.pt"
        checkpoint_hashes[str(model_seed)] = _sha256(checkpoint_path)
        _, clean_probabilities = _evaluate(
            model, clean_mv, labels, args.batch_size, device, return_predictions=True
        )
        raw_clean = _save_predictions(
            args.predictions_dir / "clean" / f"seed_{model_seed}_raw.npz",
            labels,
            clean_probabilities,
            record_ids,
            patient_ids,
        )
        reference_path = args.baseline_dir / f"seed_{model_seed}" / "fold10_predictions.npz"
        if reference_path.is_file():
            reference = _load_archive(reference_path)
            _check_aligned(raw_clean, reference)
            max_error = float(
                np.max(np.abs(raw_clean["predictions"] - reference["predictions"]))
            )
            if max_error > 1e-5:
                raise ValueError(
                    f"seed {model_seed} clean predictions differ from the archived baseline "
                    f"by {max_error:.3g}"
                )
            clean_reference_max_abs_error[str(model_seed)] = max_error
        else:
            clean_reference_max_abs_error[str(model_seed)] = None
        raw_clean_by_seed[model_seed] = raw_clean

        _, chain_clean_probabilities = _evaluate(
            model,
            chain_clean_mv,
            labels,
            args.batch_size,
            device,
            return_predictions=True,
        )
        chain_clean_by_seed[model_seed] = _save_predictions(
            args.predictions_dir / "clean" / f"seed_{model_seed}_chain.npz",
            labels,
            chain_clean_probabilities,
            record_ids,
            patient_ids,
        )

    noise_hashes = {
        f"{source}.{extension}": _sha256(args.nstdb / f"{source}.{extension}")
        for source in args.sources
        for extension in ("hea", "dat")
    }
    noise_windows = {
        source: recorded_windows(args.nstdb, source, clean_mv.shape[-1])
        for source in args.sources
    }
    window_counts = {len(windows) for windows in noise_windows.values()}
    if len(window_counts) != 1:
        raise ValueError("NSTDB sources must have the same number of windows")
    window_count = next(iter(window_counts))

    assignment_rows: list[dict[str, Any]] = []
    assignment_metadata: list[dict[str, Any]] = []
    assignments_seen: set[str] = set()
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for assignment_seed in args.assignment_seeds:
        rng = np.random.default_rng(assignment_seed)
        assignments = np.concatenate(
            [
                rng.permutation(window_count)
                for _ in range((len(clean_mv) + window_count - 1) // window_count)
            ]
        )[: len(clean_mv)]
        assignment_hash = hashlib.sha256(
            np.asarray(assignments, dtype=np.int64).tobytes()
        ).hexdigest()
        if assignment_hash in assignments_seen:
            raise ValueError("assignment seeds generated a repeated NSTDB window assignment")
        assignments_seen.add(assignment_hash)
        assignment_metadata.append(
            {"seed": int(assignment_seed), "sha256": assignment_hash}
        )

        for source_index, source in enumerate(args.sources):
            print(
                f"Evaluating assignment={assignment_seed} source={source}", flush=True
            )
            noise = noise_windows[source][assignments]
            noisy_mv, achieved_snr_db = match_pooled_snr(
                clean_mv, noise, TARGET_SNR_DB
            )
            _, chain_noisy_mv, clipped_fraction = _filter_and_quantize(
                noisy_mv,
                hp_cutoff_hz=args.hp_cutoff_hz,
                lp_cutoff_hz=args.lp_cutoff_hz,
            )

            for model_seed, model in models.items():
                _, noisy_probabilities = _evaluate(
                    model,
                    noisy_mv,
                    labels,
                    args.batch_size,
                    device,
                    return_predictions=True,
                )
                noisy = _save_predictions(
                    args.predictions_dir
                    / f"assignment_{assignment_seed}"
                    / f"seed_{model_seed}_{source}_raw.npz",
                    labels,
                    noisy_probabilities,
                    record_ids,
                    patient_ids,
                )
                _, chain_noisy_probabilities = _evaluate(
                    model,
                    chain_noisy_mv,
                    labels,
                    args.batch_size,
                    device,
                    return_predictions=True,
                )
                chain_noisy = _save_predictions(
                    args.predictions_dir
                    / f"assignment_{assignment_seed}"
                    / f"seed_{model_seed}_{source}_chain.npz",
                    labels,
                    chain_noisy_probabilities,
                    record_ids,
                    patient_ids,
                )
                _check_aligned(raw_clean_by_seed[model_seed], noisy)
                _check_aligned(raw_clean_by_seed[model_seed], chain_noisy)

                interval = _interaction_interval(
                    raw_clean_by_seed[model_seed],
                    chain_clean_by_seed[model_seed],
                    noisy,
                    chain_noisy,
                    replicates=args.replicates,
                    seed=(
                        args.bootstrap_seed
                        + assignment_seed
                        + model_seed * 1_000
                        + source_index * 100
                    ),
                )
                row = {
                    "assignment_seed": int(assignment_seed),
                    "assignment_sha256": assignment_hash,
                    "source": source,
                    "target_pooled_snr_db": TARGET_SNR_DB,
                    "achieved_pooled_snr_db": float(achieved_snr_db),
                    "model_seed": int(model_seed),
                    "hp_cutoff_hz": float(args.hp_cutoff_hz),
                    "hp_order": HP_ORDER,
                    "lp_cutoff_hz": float(args.lp_cutoff_hz),
                    "lp_order": LP_ORDER,
                    "analog_fs_hz": ANALOG_FS,
                    "adc_bits": ADC_BITS,
                    "adc_half_range_mv": 1_000 * ADC_FULL_SCALE_V,
                    "adc_lsb_uv": 1e6 * 2 * ADC_FULL_SCALE_V / (2**ADC_BITS),
                    "adc_clipped_fraction_clean": clean_clip_fraction,
                    "adc_clipped_fraction_noisy": clipped_fraction,
                    **interval,
                }
                assignment_rows.append(row)
                grouped[(source, model_seed)].append(row)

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
        "experiment": "recorded_noise_by_nominal_afe_chain_interaction",
        "sampling_rate_hz": FS,
        "lead": LEAD,
        "fold": 10,
        "records": int(len(labels)),
        "patients": int(len(np.unique(patient_ids))),
        "model_seeds": MODEL_SEEDS,
        "assignment_seeds": args.assignment_seeds,
        "assignment_count": len(args.assignment_seeds),
        "assignments": assignment_metadata,
        "sources": args.sources,
        "nstdb_sha256": noise_hashes,
        "recorded_window_count": int(window_count),
        "target_pooled_snr_db": TARGET_SNR_DB,
        "afe_chain": {
            "analog_fs_hz": ANALOG_FS,
            "input_fs_hz": FS,
            "interpolation": "linear",
            "highpass_cutoff_hz": float(args.hp_cutoff_hz),
            "highpass_order": HP_ORDER,
            "lowpass_cutoff_hz": float(args.lp_cutoff_hz),
            "lowpass_order": LP_ORDER,
            "filtering": "causal Butterworth SOS from zero state",
            "output_fs_hz": FS,
            "adc_bits": ADC_BITS,
            "adc_half_range_mv": 1_000 * ADC_FULL_SCALE_V,
            "adc_lsb_uv": 1e6 * 2 * ADC_FULL_SCALE_V / (2**ADC_BITS),
            "model_checkpoint_sha256": checkpoint_hashes,
            "clean_prediction_max_abs_error_vs_archived": clean_reference_max_abs_error,
        },
        "patient_bootstrap_replicates": args.replicates,
        "patient_bootstrap_seed_policy": (
            "Each patient resample is paired across clean, chain-clean, noisy, and "
            "chain-noisy predictions within an assignment, source, and model seed."
        ),
        "assignment_interpretation": (
            "The five assignments permute the same NSTDB recordings. Patient "
            "intervals are conditional on each assignment and model seed; assignment "
            "ranges are descriptive and are not independent session-level replicates."
        ),
        "primary_contrast": (
            "(AFE-chain effect with recorded noise) minus (AFE-chain effect without "
            "recorded noise), in macro-AUROC percentage points."
        ),
        "assignment_results": assignment_rows,
        "summaries_by_source_and_model_seed": summaries,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ptbxl", type=Path, required=True)
    parser.add_argument("--nstdb", type=Path, required=True)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--predictions-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--assignment-seeds", type=int, nargs="+", default=DEFAULT_ASSIGNMENTS
    )
    parser.add_argument(
        "--sources", choices=("bw", "em", "ma"), nargs="+", default=DEFAULT_SOURCES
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
                "assignments": result["assignment_count"],
                "sources": result["sources"],
                "summaries_by_source_and_model_seed": result[
                    "summaries_by_source_and_model_seed"
                ],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
