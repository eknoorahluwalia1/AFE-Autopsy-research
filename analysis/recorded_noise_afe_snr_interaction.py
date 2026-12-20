"""Measure recorded-noise interaction with the nominal AFE chain across SNRs."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np
import recorded_noise_afe_adc_interaction as core

from analysis.evaluate_recorded_noise import match_pooled_snr, recorded_windows
from train_baseline import _atomic_json_write

DEFAULT_ASSIGNMENTS = [20261209, 20261210, 20261211, 20261212, 20261213]
DEFAULT_SOURCES = ["bw", "em", "ma"]
DEFAULT_SNRS = [6.0, 12.0, 18.0]
NOMINAL_SNR_DB = 12.0


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _snr_slug(snr_db: float) -> str:
    return f"{float(snr_db):.1f}db"


def _interval_pp(values: np.ndarray) -> list[float]:
    finite = values[np.isfinite(values)]
    if not finite.size:
        raise ValueError("no valid patient-bootstrap draws")
    return (100.0 * np.percentile(finite, [2.5, 97.5])).tolist()


def _bootstrap_interactions(
    clean: dict[str, np.ndarray],
    chain_clean: dict[str, np.ndarray],
    noisy_by_snr: dict[float, dict[str, np.ndarray]],
    chain_noisy_by_snr: dict[float, dict[str, np.ndarray]],
    snrs: list[float],
    *,
    replicates: int,
    seed: int,
) -> dict[float, dict[str, Any]]:
    """Use shared patient resamples for SNR effects and paired SNR contrasts."""
    if NOMINAL_SNR_DB not in snrs:
        raise ValueError("the SNR comparison must include the 12 dB reference")
    for snr_db in snrs:
        core._check_aligned(clean, noisy_by_snr[snr_db])
        core._check_aligned(clean, chain_noisy_by_snr[snr_db])
    core._check_aligned(clean, chain_clean)

    labels = clean["labels"]
    patient_ids = clean["patient_ids"]
    unique_patients, patient_index = np.unique(patient_ids, return_inverse=True)
    class_indices = [
        index
        for index in range(labels.shape[1])
        if np.unique(labels[:, index]).size == 2
    ]
    predictions: dict[str, np.ndarray] = {
        "clean": clean["predictions"],
        "chain_clean": chain_clean["predictions"],
    }
    for snr_db in snrs:
        slug = _snr_slug(snr_db)
        predictions[f"noisy_{slug}"] = noisy_by_snr[snr_db]["predictions"]
        predictions[f"chain_noisy_{slug}"] = chain_noisy_by_snr[snr_db]["predictions"]

    auc_specs = {
        name: [
            core._WeightedBinaryAUC(labels[:, index], values[:, index])
            for index in class_indices
        ]
        for name, values in predictions.items()
    }
    point_auc = {
        name: core.macro_auc(labels, values) for name, values in predictions.items()
    }
    point_f1 = {
        name: core._macro_f1(labels, values) for name, values in predictions.items()
    }

    point_interaction_auc: dict[float, float] = {}
    point_interaction_f1: dict[float, float] = {}
    draws_interaction_auc = {
        snr_db: np.full(replicates, np.nan, dtype=np.float64) for snr_db in snrs
    }
    draws_delta_auc = {
        snr_db: np.full(replicates, np.nan, dtype=np.float64) for snr_db in snrs
    }
    draws_interaction_f1 = {
        snr_db: np.full(replicates, np.nan, dtype=np.float64) for snr_db in snrs
    }
    draws_delta_f1 = {
        snr_db: np.full(replicates, np.nan, dtype=np.float64) for snr_db in snrs
    }

    def interaction(scores: dict[str, float], metric_snr: float, metric: str) -> float:
        slug = _snr_slug(metric_snr)
        noisy_key = f"{metric}_{slug}"
        chain_noisy_key = f"chain_{metric}_{slug}"
        return (scores[chain_noisy_key] - scores[noisy_key]) - (
            scores["chain_clean"] - scores["clean"]
        )

    for snr_db in snrs:
        point_interaction_auc[snr_db] = interaction(point_auc, snr_db, "noisy")
        point_interaction_f1[snr_db] = interaction(point_f1, snr_db, "noisy")

    rng = np.random.default_rng(seed)
    for draw in range(replicates):
        sampled_patients = rng.integers(
            0, len(unique_patients), size=len(unique_patients)
        )
        patient_weights = np.bincount(sampled_patients, minlength=len(unique_patients))
        record_weights = patient_weights[patient_index]
        f1_scores = {
            name: core._macro_f1(labels, values, record_weights)
            for name, values in predictions.items()
        }
        f1_reference = interaction(f1_scores, NOMINAL_SNR_DB, "noisy")
        for snr_db in snrs:
            current_f1 = interaction(f1_scores, snr_db, "noisy")
            draws_interaction_f1[snr_db][draw] = current_f1
            draws_delta_f1[snr_db][draw] = current_f1 - f1_reference

        try:
            auc_scores = {
                name: core._weighted_macro_auc(specs, record_weights)
                for name, specs in auc_specs.items()
            }
        except ValueError:
            continue
        auc_reference = interaction(auc_scores, NOMINAL_SNR_DB, "noisy")
        for snr_db in snrs:
            current_auc = interaction(auc_scores, snr_db, "noisy")
            draws_interaction_auc[snr_db][draw] = current_auc
            draws_delta_auc[snr_db][draw] = current_auc - auc_reference

    output: dict[float, dict[str, Any]] = {}
    for snr_db in snrs:
        output[snr_db] = {
            "macro_auroc_interaction_pp": 100.0 * point_interaction_auc[snr_db],
            "macro_auroc_interaction_ci95_pp": _interval_pp(
                draws_interaction_auc[snr_db]
            ),
            "macro_auroc_delta_vs_12db_pp": 100.0
            * (point_interaction_auc[snr_db] - point_interaction_auc[NOMINAL_SNR_DB]),
            "macro_auroc_delta_vs_12db_ci95_pp": _interval_pp(
                draws_delta_auc[snr_db]
            ),
            "macro_f1_interaction_pp": 100.0 * point_interaction_f1[snr_db],
            "macro_f1_interaction_ci95_pp": _interval_pp(
                draws_interaction_f1[snr_db]
            ),
            "macro_f1_delta_vs_12db_pp": 100.0
            * (point_interaction_f1[snr_db] - point_interaction_f1[NOMINAL_SNR_DB]),
            "macro_f1_delta_vs_12db_ci95_pp": _interval_pp(draws_delta_f1[snr_db]),
            "valid_bootstrap_replicates": int(
                np.count_nonzero(np.isfinite(draws_interaction_auc[snr_db]))
            ),
            "macro_f1_valid_bootstrap_replicates": int(
                np.count_nonzero(np.isfinite(draws_interaction_f1[snr_db]))
            ),
            "bootstrap_seed": int(seed),
        }
    return output


def _load_reference_prediction(
    directory: Path,
    assignment_seed: int | None,
    model_seed: int,
    source: str | None,
    *,
    chain: bool = False,
) -> dict[str, np.ndarray]:
    if assignment_seed is None:
        suffix = "chain" if chain else "raw"
        path = directory / "clean" / f"seed_{model_seed}_{suffix}.npz"
    else:
        suffix = "chain" if chain else "raw"
        path = (
            directory
            / f"assignment_{assignment_seed}"
            / f"seed_{model_seed}_{source}_{suffix}.npz"
        )
    if not path.is_file():
        raise FileNotFoundError(f"the nominal 12 dB prediction is missing: {path}")
    return core._load_archive(path)


def _load_noise_prediction(
    root: Path, assignment_seed: int, model_seed: int, source: str, snr_db: float
) -> dict[str, np.ndarray]:
    path = (
        root
        / f"assignment_{assignment_seed}"
        / "predictions"
        / f"seed_{model_seed}_{source}_{_snr_slug(snr_db)}.npz"
    )
    if not path.is_file():
        raise FileNotFoundError(f"the recorded-noise prediction is missing: {path}")
    return core._load_archive(path)


def _validate_robustness_metadata(
    metadata: dict[str, Any],
    assignment_seed: int,
    assignment_hash: str,
    reference_results: dict[str, Any],
    sources: list[str],
    snrs: list[float],
) -> None:
    if metadata.get("noise_seed") != assignment_seed:
        raise ValueError("recorded-noise assignment directory has the wrong seed")
    if metadata.get("recorded_window_assignment_sha256") != assignment_hash:
        raise ValueError("recorded-noise assignment hash differs from the nominal run")
    if metadata.get("sources") != sources or metadata.get("snr_db") != snrs:
        raise ValueError("recorded-noise source or SNR settings differ from this run")
    for key in ("sampling_rate_hz", "lead", "fold", "records", "patients", "model_seeds"):
        if metadata.get(key) != reference_results.get(key):
            raise ValueError(f"recorded-noise reference differs on {key}")
    if metadata.get("nstdb_sha256") != reference_results.get("nstdb_sha256"):
        raise ValueError("recorded-noise reference NSTDB hashes differ")


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    if args.replicates < 1:
        raise ValueError("--replicates must be positive")
    if len(set(args.assignment_seeds)) != len(args.assignment_seeds):
        raise ValueError("--assignment-seeds must be distinct")
    if not args.sources or len(set(args.sources)) != len(args.sources):
        raise ValueError("--sources must be non-empty and contain no duplicates")
    if any(source not in {"bw", "em", "ma"} for source in args.sources):
        raise ValueError("--sources must be selected from bw, em, and ma")
    if (
        not args.snr_db
        or len(set(args.snr_db)) != len(args.snr_db)
        or not np.all(np.isfinite(args.snr_db))
        or any(value <= 0 for value in args.snr_db)
    ):
        raise ValueError("--snr-db must contain distinct, positive finite values")
    if NOMINAL_SNR_DB not in args.snr_db:
        raise ValueError("--snr-db must include the nominal 12 dB condition")

    reference_results = json.loads(args.reference_results.read_text(encoding="utf-8"))
    expected_chain = {
        "highpass_cutoff_hz": 0.05,
        "lowpass_cutoff_hz": 150.0,
        "adc_bits": 8,
        "adc_half_range_mv": 5.0,
    }
    for key, value in expected_chain.items():
        if reference_results["afe_chain"].get(key) != value:
            raise ValueError(f"nominal reference AFE setting {key} is not {value}")
    if reference_results.get("target_pooled_snr_db") != NOMINAL_SNR_DB:
        raise ValueError("nominal reference aggregate is not the 12 dB run")
    if reference_results.get("sources") != args.sources:
        raise ValueError("--sources differ from the nominal 12 dB run")
    if reference_results.get("assignment_seeds") != args.assignment_seeds:
        raise ValueError("--assignment-seeds differ from the nominal 12 dB run")

    device = core._device_for(args.device)
    models = core._load_models(core.MODEL_SEEDS, args.baseline_dir, device, core.LEAD, core.FS)
    checkpoint_hashes = {
        str(seed): _sha256(args.baseline_dir / f"seed_{seed}" / "best.pt")
        for seed in core.MODEL_SEEDS
    }
    if checkpoint_hashes != reference_results["afe_chain"]["model_checkpoint_sha256"]:
        raise ValueError("checkpoint hashes differ from the nominal 12 dB run")

    signals_v, labels, record_ids, patient_ids = core._load_fold10(args.ptbxl)
    clean_mv = signals_v * 1_000.0
    if (len(labels), len(np.unique(patient_ids))) != (2_158, 1_877):
        raise ValueError("expected the 2,158-record, 1,877-patient PTB-XL fold-10 cohort")

    source_hashes = {
        f"{source}.{extension}": _sha256(args.nstdb / f"{source}.{extension}")
        for source in args.sources
        for extension in ("hea", "dat")
    }
    if source_hashes != reference_results["nstdb_sha256"]:
        raise ValueError("NSTDB files differ from the nominal 12 dB run")

    assignment_hashes = {
        item["seed"]: item["sha256"] for item in reference_results["assignments"]
    }
    base_rows = {
        (row["assignment_seed"], row["source"], row["model_seed"]): row
        for row in reference_results["assignment_results"]
    }
    noise_windows = {
        source: recorded_windows(args.nstdb, source, clean_mv.shape[-1])
        for source in args.sources
    }
    window_counts = {len(windows) for windows in noise_windows.values()}
    if window_counts != {reference_results["recorded_window_count"]}:
        raise ValueError("NSTDB window counts differ from the nominal run")
    window_count = next(iter(window_counts))

    assignments: dict[int, np.ndarray] = {}
    for assignment_seed in args.assignment_seeds:
        rng = np.random.default_rng(assignment_seed)
        current = np.concatenate(
            [
                rng.permutation(window_count)
                for _ in range((len(clean_mv) + window_count - 1) // window_count)
            ]
        )[: len(clean_mv)]
        current_hash = hashlib.sha256(
            np.asarray(current, dtype=np.int64).tobytes()
        ).hexdigest()
        if current_hash != assignment_hashes[assignment_seed]:
            raise ValueError("reconstructed NSTDB assignment differs from the nominal run")
        assignments[assignment_seed] = current

    raw_clean = {
        seed: _load_reference_prediction(args.reference_predictions, None, seed, None)
        for seed in core.MODEL_SEEDS
    }
    chain_clean = {
        seed: _load_reference_prediction(
            args.reference_predictions, None, seed, None, chain=True
        )
        for seed in core.MODEL_SEEDS
    }
    expected_metadata = {
        "labels": labels,
        "record_ids": record_ids,
        "patient_ids": patient_ids,
    }
    for seed in core.MODEL_SEEDS:
        for predictions in (raw_clean[seed], chain_clean[seed]):
            for key, value in expected_metadata.items():
                if not np.array_equal(predictions[key], value):
                    raise ValueError(f"nominal clean prediction does not match {key}")

    args.predictions_dir.mkdir(parents=True, exist_ok=True)
    chain_clip_clean = float(
        reference_results["assignment_results"][0]["adc_clipped_fraction_clean"]
    )
    rows: list[dict[str, Any]] = []
    raw_12_crosscheck_max = 0.0
    nominal_reproduction_max_error = 0.0
    maximum_snr_deviation = 0.0
    robustness_metadata_hashes: dict[str, str] = {}

    for assignment_seed in args.assignment_seeds:
        assignment_dir = args.robustness_root / f"assignment_{assignment_seed}"
        metadata_path = assignment_dir / "results.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        _validate_robustness_metadata(
            metadata,
            assignment_seed,
            assignment_hashes[assignment_seed],
            reference_results,
            args.sources,
            args.snr_db,
        )
        robustness_metadata_hashes[str(assignment_seed)] = _sha256(metadata_path)

        for source_index, source in enumerate(args.sources):
            noise = noise_windows[source][assignments[assignment_seed]]
            raw_noisy_by_snr: dict[float, dict[int, dict[str, np.ndarray]]] = {}
            chain_noisy_by_snr: dict[float, dict[int, dict[str, np.ndarray]]] = {}
            clipped_by_snr: dict[float, float] = {}
            achieved_by_snr: dict[float, float] = {}

            for snr_db in args.snr_db:
                noisy_mv, achieved_snr_db = match_pooled_snr(clean_mv, noise, snr_db)
                key = f"{source}_{_snr_slug(snr_db)}"
                condition = metadata["conditions"].get(key)
                if condition is None:
                    raise ValueError(f"missing condition {key} in {metadata_path}")
                recorded_snr = float(condition["achieved_pooled_snr_db"])
                if abs(achieved_snr_db - recorded_snr) > 1e-6:
                    raise ValueError(
                        f"reconstructed {snr_db:g} dB SNR differs from saved metadata"
                    )
                maximum_snr_deviation = max(
                    maximum_snr_deviation, abs(achieved_snr_db - snr_db)
                )
                achieved_by_snr[snr_db] = float(achieved_snr_db)

                raw_noisy_by_snr[snr_db] = {}
                chain_noisy_by_snr[snr_db] = {}
                if snr_db == NOMINAL_SNR_DB:
                    clipped_by_snr[snr_db] = float(
                        base_rows[(assignment_seed, source, core.MODEL_SEEDS[0])][
                            "adc_clipped_fraction_noisy"
                        ]
                    )
                    for model_seed, _model in models.items():
                        nominal_raw = _load_reference_prediction(
                            args.reference_predictions,
                            assignment_seed,
                            model_seed,
                            source,
                        )
                        robustness_raw = _load_noise_prediction(
                            args.robustness_root,
                            assignment_seed,
                            model_seed,
                            source,
                            snr_db,
                        )
                        core._check_aligned(nominal_raw, robustness_raw)
                        max_error = float(
                            np.max(
                                np.abs(
                                    nominal_raw["predictions"]
                                    - robustness_raw["predictions"]
                                )
                            )
                        )
                        raw_12_crosscheck_max = max(raw_12_crosscheck_max, max_error)
                        if max_error > 1e-5:
                            raise ValueError(
                                "the 12 dB robustness predictions do not reproduce "
                                "the nominal AFE experiment's raw predictions"
                            )
                        raw_noisy_by_snr[snr_db][model_seed] = nominal_raw
                        chain_noisy_by_snr[snr_db][model_seed] = (
                            _load_reference_prediction(
                                args.reference_predictions,
                                assignment_seed,
                                model_seed,
                                source,
                                chain=True,
                            )
                        )
                        core._check_aligned(nominal_raw, chain_noisy_by_snr[snr_db][model_seed])
                    continue

                _, quantized_mv, clipped_fraction = core._filter_and_quantize(
                    noisy_mv, hp_cutoff_hz=0.05, lp_cutoff_hz=150.0
                )
                clipped_by_snr[snr_db] = clipped_fraction
                for model_seed, model in models.items():
                    noisy_path = (
                        args.predictions_dir
                        / f"assignment_{assignment_seed}"
                        / f"seed_{model_seed}_{source}_{_snr_slug(snr_db)}_chain.npz"
                    )
                    _, probabilities = core._evaluate(
                        model,
                        quantized_mv,
                        labels,
                        args.batch_size,
                        device,
                        return_predictions=True,
                    )
                    chain = core._save_predictions(
                        noisy_path, labels, probabilities, record_ids, patient_ids
                    )
                    chain_noisy_by_snr[snr_db][model_seed] = chain
                    raw_noisy_by_snr[snr_db][model_seed] = _load_noise_prediction(
                        args.robustness_root,
                        assignment_seed,
                        model_seed,
                        source,
                        snr_db,
                    )
                    core._check_aligned(
                        raw_clean[model_seed], raw_noisy_by_snr[snr_db][model_seed]
                    )
                    core._check_aligned(
                        raw_clean[model_seed], chain_noisy_by_snr[snr_db][model_seed]
                    )

            for model_seed in core.MODEL_SEEDS:
                bootstrap_seed = (
                    args.bootstrap_seed
                    + assignment_seed
                    + model_seed * 1_000
                    + source_index * 100
                )
                contrasts = _bootstrap_interactions(
                    raw_clean[model_seed],
                    chain_clean[model_seed],
                    {
                        snr_db: raw_noisy_by_snr[snr_db][model_seed]
                        for snr_db in args.snr_db
                    },
                    {
                        snr_db: chain_noisy_by_snr[snr_db][model_seed]
                        for snr_db in args.snr_db
                    },
                    args.snr_db,
                    replicates=args.replicates,
                    seed=bootstrap_seed,
                )
                nominal = contrasts[NOMINAL_SNR_DB]
                baseline = base_rows[(assignment_seed, source, model_seed)]
                nominal_checks = (
                    ("macro_auroc_interaction_pp", "auroc_interaction_pp"),
                    ("macro_auroc_interaction_ci95_pp", "auroc_interaction_ci95_pp"),
                    ("macro_f1_interaction_pp", "macro_f1_interaction_pp"),
                    ("macro_f1_interaction_ci95_pp", "macro_f1_interaction_ci95_pp"),
                )
                for actual_key, expected_key in nominal_checks:
                    error = float(
                        np.max(
                            np.abs(
                                np.asarray(nominal[actual_key], dtype=np.float64)
                                - np.asarray(baseline[expected_key], dtype=np.float64)
                            )
                        )
                    )
                    nominal_reproduction_max_error = max(
                        nominal_reproduction_max_error, error
                    )
                    if error > 1e-10:
                        raise ValueError(
                            f"12 dB result {actual_key} does not reproduce the nominal run"
                        )
                if nominal["bootstrap_seed"] != baseline["bootstrap_seed"]:
                    raise ValueError("12 dB bootstrap seed differs from the nominal run")

                for snr_db in args.snr_db:
                    contrast = contrasts[snr_db]
                    rows.append(
                        {
                            "assignment_seed": int(assignment_seed),
                            "assignment_sha256": assignment_hashes[assignment_seed],
                            "source": source,
                            "model_seed": int(model_seed),
                            "target_pooled_snr_db": float(snr_db),
                            "achieved_pooled_snr_db": achieved_by_snr[snr_db],
                            "highpass_cutoff_hz": 0.05,
                            "lowpass_cutoff_hz": 150.0,
                            "adc_bits": core.ADC_BITS,
                            "adc_half_range_mv": 1_000 * core.ADC_FULL_SCALE_V,
                            "adc_lsb_uv": 1e6
                            * 2
                            * core.ADC_FULL_SCALE_V
                            / (2**core.ADC_BITS),
                            "adc_clipped_fraction_clean": chain_clip_clean,
                            "adc_clipped_fraction_noisy": clipped_by_snr[snr_db],
                            **contrast,
                        }
                    )

    expected_rows = (
        len(args.assignment_seeds)
        * len(args.sources)
        * len(core.MODEL_SEEDS)
        * len(args.snr_db)
    )
    if len(rows) != expected_rows:
        raise ValueError(f"expected {expected_rows} rows, found {len(rows)}")

    grouped: dict[tuple[str, float], list[dict[str, Any]]] = defaultdict(list)
    grouped_by_seed: dict[tuple[str, int, float], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["source"], row["target_pooled_snr_db"])].append(row)
        grouped_by_seed[
            (row["source"], row["model_seed"], row["target_pooled_snr_db"])
        ].append(row)

    summaries = []
    for (source, snr_db), current_rows in sorted(grouped.items()):
        effects = [row["macro_auroc_interaction_pp"] for row in current_rows]
        intervals = [row["macro_auroc_interaction_ci95_pp"] for row in current_rows]
        deltas = [row["macro_auroc_delta_vs_12db_pp"] for row in current_rows]
        delta_intervals = [row["macro_auroc_delta_vs_12db_ci95_pp"] for row in current_rows]
        summaries.append(
            {
                "source": source,
                "target_pooled_snr_db": snr_db,
                "assignment_seed_model_contrast_count": len(current_rows),
                "mean_interaction_pp": float(mean(effects)),
                "interaction_point_range_pp": [float(min(effects)), float(max(effects))],
                "interaction_ci_endpoint_envelope_pp": [
                    float(min(interval[0] for interval in intervals)),
                    float(max(interval[1] for interval in intervals)),
                ],
                "interaction_intervals_excluding_zero": sum(
                    interval[0] > 0 or interval[1] < 0 for interval in intervals
                ),
                "mean_delta_vs_12db_pp": float(mean(deltas)),
                "delta_point_range_vs_12db_pp": [float(min(deltas)), float(max(deltas))],
                "delta_ci_endpoint_envelope_vs_12db_pp": [
                    float(min(interval[0] for interval in delta_intervals)),
                    float(max(interval[1] for interval in delta_intervals)),
                ],
                "delta_intervals_excluding_zero": sum(
                    interval[0] > 0 or interval[1] < 0 for interval in delta_intervals
                ),
            }
        )

    summaries_by_seed = []
    for (source, model_seed, snr_db), current_rows in sorted(grouped_by_seed.items()):
        effects = [row["macro_auroc_interaction_pp"] for row in current_rows]
        deltas = [row["macro_auroc_delta_vs_12db_pp"] for row in current_rows]
        summaries_by_seed.append(
            {
                "source": source,
                "model_seed": model_seed,
                "target_pooled_snr_db": snr_db,
                "assignment_count": len(current_rows),
                "mean_interaction_pp": float(mean(effects)),
                "interaction_point_range_pp": [float(min(effects)), float(max(effects))],
                "mean_delta_vs_12db_pp": float(mean(deltas)),
                "delta_point_range_vs_12db_pp": [float(min(deltas)), float(max(deltas))],
                "interaction_intervals_excluding_zero": sum(
                    row["macro_auroc_interaction_ci95_pp"][0] > 0
                    or row["macro_auroc_interaction_ci95_pp"][1] < 0
                    for row in current_rows
                ),
                "delta_intervals_excluding_zero": sum(
                    row["macro_auroc_delta_vs_12db_ci95_pp"][0] > 0
                    or row["macro_auroc_delta_vs_12db_ci95_pp"][1] < 0
                    for row in current_rows
                ),
            }
        )

    return {
        "experiment": "recorded_noise_afe_chain_snr_interaction",
        "input_experiment": "recorded_noise_by_nominal_afe_chain_interaction",
        "input_results_sha256": _sha256(args.reference_results),
        "robustness_results_sha256": robustness_metadata_hashes,
        "records": int(len(labels)),
        "patients": int(len(np.unique(patient_ids))),
        "sampling_rate_hz": core.FS,
        "lead": core.LEAD,
        "fold": 10,
        "model_seeds": core.MODEL_SEEDS,
        "assignment_seeds": args.assignment_seeds,
        "assignment_count": len(args.assignment_seeds),
        "assignments": [
            {"seed": int(seed), "sha256": assignment_hashes[seed]}
            for seed in args.assignment_seeds
        ],
        "sources": args.sources,
        "nstdb_sha256": source_hashes,
        "recorded_window_count": int(window_count),
        "pooled_snr_levels_db": args.snr_db,
        "nominal_comparison_snr_db": NOMINAL_SNR_DB,
        "afe_chain": {
            "analog_fs_hz": core.ANALOG_FS,
            "input_fs_hz": core.FS,
            "interpolation": "linear",
            "highpass_cutoff_hz": 0.05,
            "highpass_order": core.HP_ORDER,
            "lowpass_cutoff_hz": 150.0,
            "lowpass_order": core.LP_ORDER,
            "filtering": "causal Butterworth SOS from zero state",
            "output_fs_hz": core.FS,
            "adc_bits": core.ADC_BITS,
            "adc_half_range_mv": 1_000 * core.ADC_FULL_SCALE_V,
            "adc_lsb_uv": 1e6 * 2 * core.ADC_FULL_SCALE_V / (2**core.ADC_BITS),
            "model_checkpoint_sha256": checkpoint_hashes,
        },
        "patient_bootstrap_replicates": args.replicates,
        "bootstrap_seed_policy": (
            "The same 5,000 patient-cluster resamples are used for 6, 12, and 18 dB "
            "within each assignment, source, and model seed. The 12 dB intervals "
            "reproduce the nominal chain run."
        ),
        "assignment_interpretation": (
            "The five assignments permute the same NSTDB recordings. Patient "
            "intervals are conditional on one assignment and model seed; they are "
            "not independent recording-session or test-cohort replicates."
        ),
        "primary_contrast": (
            "At each SNR: (AFE-chain effect with recorded noise) minus "
            "(AFE-chain effect without recorded noise), in macro-AUROC percentage points."
        ),
        "paired_snr_comparison": (
            "For 6 and 18 dB, subtract the 12 dB interaction using the same "
            "patient-cluster bootstrap resamples."
        ),
        "pointwise_intervals_unadjusted": True,
        "nominal_12db_max_abs_reproduction_error": nominal_reproduction_max_error,
        "nominal_12db_raw_prediction_max_abs_delta_vs_robustness": raw_12_crosscheck_max,
        "max_abs_snr_deviation_db": maximum_snr_deviation,
        "max_adc_clipped_fraction_clean": chain_clip_clean,
        "max_adc_clipped_fraction_noisy": max(
            row["adc_clipped_fraction_noisy"] for row in rows
        ),
        "assignment_results": rows,
        "summaries_by_source_and_snr": summaries,
        "summaries_by_source_seed_and_snr": summaries_by_seed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ptbxl", type=Path, required=True)
    parser.add_argument("--nstdb", type=Path, required=True)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--reference-results", type=Path, required=True)
    parser.add_argument("--reference-predictions", type=Path, required=True)
    parser.add_argument("--robustness-root", type=Path, required=True)
    parser.add_argument("--predictions-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--assignment-seeds", type=int, nargs="+", default=DEFAULT_ASSIGNMENTS
    )
    parser.add_argument(
        "--sources", choices=("bw", "em", "ma"), nargs="+", default=DEFAULT_SOURCES
    )
    parser.add_argument("--snr-db", type=float, nargs="+", default=DEFAULT_SNRS)
    parser.add_argument("--replicates", type=int, default=5_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261212)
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
                "snrs_db": result["pooled_snr_levels_db"],
                "nominal_12db_max_abs_reproduction_error": result[
                    "nominal_12db_max_abs_reproduction_error"
                ],
                "summaries_by_source_and_snr": result["summaries_by_source_and_snr"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
