"""Compare the saved DSP classifier and ResNets on matched AFE inputs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import recorded_noise_afe_adc_interaction as core

from analysis.evaluate_recorded_noise import match_pooled_snr, recorded_windows
from data.ptbxl import CLASSES, load_ptbxl
from models.dsp_baseline import feature_names, handcrafted_features
from train_baseline import _atomic_json_write

ASSIGNMENTS = [20261209, 20261210, 20261211, 20261212, 20261213]
SOURCES = ["bw", "em", "ma"]
MODEL_SEEDS = [0, 1, 2]
BOOTSTRAP_SEED = 20261221
REPLICATES = 5_000
METRICS = ("macro_auroc", "macro_f1")


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _archive_path(root: Path, condition: str, seed: int, kind: str) -> Path:
    if condition == "clean":
        return root / "clean" / f"seed_{seed}_{kind}.npz"
    assignment, source = condition.split("_")
    return root / f"assignment_{assignment}" / f"seed_{seed}_{source}_{kind}.npz"


def _save_dsp(
    path: Path,
    labels: np.ndarray,
    record_ids: np.ndarray,
    patient_ids: np.ndarray,
    predictions: np.ndarray,
) -> None:
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        temporary,
        labels=labels,
        record_ids=record_ids,
        patient_ids=patient_ids,
        predictions=predictions,
    )
    temporary.replace(path)


def _dsp_predict(signals_v: np.ndarray, saved: dict[str, Any], name: str) -> np.ndarray:
    detector = saved["detector"]
    features = saved["features"]
    detector_options = {
        "low_hz": float(detector.get("low_hz", 5.0)),
        "high_hz": float(detector.get("high_hz", 18.0)),
        "integration_window_ms": float(detector.get("integration_window_ms", 150.0)),
        "refractory_period_ms": float(detector.get("refractory_period_ms", 200.0)),
    }
    feature_options = {
        "pre_seconds": float(features.get("pre_seconds", 0.2)),
        "post_seconds": float(features.get("post_seconds", 0.4)),
        "morphology_points": int(features.get("morphology_points", 61)),
    }
    if list(saved["feature_names"]) != feature_names(feature_options["morphology_points"]):
        raise ValueError("saved DSP feature order differs from the extractor")
    values = np.empty((len(signals_v), len(saved["feature_names"])), dtype=np.float32)
    for index, signal in enumerate(signals_v):
        values[index] = handcrafted_features(signal, core.FS, **detector_options, **feature_options)
        if (index + 1) % 512 == 0:
            print(f"DSP {name}: {index + 1}/{len(signals_v)} records", flush=True)
    return np.asarray(saved["pipeline"].predict_proba(values), dtype=np.float64)


def _check_archive(
    archive: dict[str, np.ndarray], labels: np.ndarray, records: np.ndarray, patients: np.ndarray
) -> None:
    core._check_aligned({"labels": labels, "record_ids": records, "patient_ids": patients}, archive)
    predictions = archive["predictions"]
    if predictions.shape != labels.shape or not np.isfinite(predictions).all():
        raise ValueError("invalid prediction shape or nonfinite predictions")
    if np.any((predictions < 0) | (predictions > 1)):
        raise ValueError("predictions must be probabilities")


def _check_archived_clean(
    path: Path, records: np.ndarray, labels: np.ndarray, predictions: np.ndarray
) -> float:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    ids = np.asarray([int(row["record_id"]) for row in rows])
    targets = np.asarray([[int(row[f"target_{c}"]) for c in CLASSES] for row in rows])
    scores = np.asarray([[float(row[f"probability_{c}"]) for c in CLASSES] for row in rows])
    if not np.array_equal(ids, records) or not np.array_equal(targets, labels):
        raise ValueError("archived DSP clean records or labels differ")
    error = float(np.max(np.abs(scores - predictions)))
    if error > 1e-7:
        raise ValueError(f"DSP clean predictions differ from archive by {error:.3g}")
    return error


def _patient_weights(patients: np.ndarray, replicates: int, seed: int) -> np.ndarray:
    unique, inverse = np.unique(patients, return_inverse=True)
    rng = np.random.default_rng(seed)
    weights = np.empty((replicates + 1, len(patients)), dtype=np.uint16)
    weights[0] = 1  # The first row is the unweighted point estimate.
    for start in range(1, replicates + 1, 64):
        count = min(64, replicates + 1 - start)
        draws = rng.integers(0, len(unique), size=(count, len(unique)))
        for offset, draw in enumerate(draws):
            multiplicity = np.bincount(draw, minlength=len(unique))
            if multiplicity.max() > np.iinfo(np.uint16).max:
                raise ValueError("patient multiplicity exceeds weight dtype")
            weights[start + offset] = multiplicity[inverse]
    return weights


def _metric_draws(labels: np.ndarray, predictions: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Compute weighted AUROC and F1 for all shared patient draws in chunks."""
    specs = []
    for column in range(labels.shape[1]):
        order = np.argsort(predictions[:, column], kind="stable")
        scores = predictions[order, column]
        starts = np.flatnonzero(np.r_[True, scores[1:] != scores[:-1]])
        specs.append((order, starts, labels[order, column].astype(np.float64)))
    positive = labels.astype(np.float64)
    binary = (predictions >= 0.5).astype(np.float64)
    tp = positive * binary
    fp = (1.0 - positive) * binary
    fn = positive * (1.0 - binary)
    result = np.empty((2, len(weights)), dtype=np.float64)
    for start in range(0, len(weights), 64):
        stop = min(start + 64, len(weights))
        w = weights[start:stop].astype(np.float64)
        aucs = []
        for order, groups, sorted_labels in specs:
            ordered = w[:, order]
            pos = np.add.reduceat(ordered * sorted_labels, groups, axis=1)
            neg = np.add.reduceat(ordered * (1.0 - sorted_labels), groups, axis=1)
            denom = pos.sum(axis=1) * neg.sum(axis=1)
            if np.any(denom == 0):
                raise ValueError("a patient draw lacks both classes for an AUROC label")
            below = np.cumsum(neg, axis=1) - neg
            aucs.append(np.sum(pos * (below + 0.5 * neg), axis=1) / denom)
        result[0, start:stop] = np.mean(aucs, axis=0)
        true_positive, false_positive, false_negative = w @ tp, w @ fp, w @ fn
        denominator = 2 * true_positive + false_positive + false_negative
        f1 = np.divide(
            2 * true_positive, denominator, out=np.zeros_like(denominator), where=denominator > 0
        )
        result[1, start:stop] = f1.mean(axis=1)
    return result


def _estimate(draws: np.ndarray) -> dict[str, Any]:
    return {
        metric: {
            "point": float(draws[index, 0]),
            "ci95": np.percentile(draws[index, 1:], [2.5, 97.5]).tolist(),
        }
        for index, metric in enumerate(METRICS)
    }


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    reference = json.loads(args.reference_results.read_text(encoding="utf-8"))
    if (
        reference["records"],
        reference["patients"],
        reference["model_seeds"],
        reference["assignment_seeds"],
        reference["sources"],
    ) != (2158, 1877, MODEL_SEEDS, ASSIGNMENTS, SOURCES):
        raise ValueError("reference does not match the locked comparison grid")
    chain = reference["afe_chain"]
    if (
        chain["highpass_cutoff_hz"],
        chain["lowpass_cutoff_hz"],
        chain["adc_bits"],
        chain["adc_half_range_mv"],
        reference["target_pooled_snr_db"],
    ) != (0.05, 150, 8, 5, 12):
        raise ValueError("reference does not use the nominal AFE and 12 dB SNR")

    data = load_ptbxl(
        args.ptbxl, core.LEAD, core.FS, 10.0, cache_dir=args.data_cache, cache_mode="read"
    )
    fold = data.folds == 10
    signals_v, labels = data.signals_v[fold], data.labels[fold]
    records, patients = data.record_ids[fold], data.patient_ids[fold]
    if len(records) != 2158 or len(np.unique(patients)) != 1877:
        raise ValueError("unexpected fold-10 cohort")
    if not np.all(np.isfinite(signals_v)):
        raise ValueError("nonfinite input signal")
    saved = joblib.load(args.dsp_model)
    if tuple(saved["classes"]) != CLASSES or saved["threshold"] != 0.5:
        raise ValueError("DSP class order or threshold differs from the protocol")
    noise_hashes = {
        f"{source}.{ext}": _sha(args.nstdb / f"{source}.{ext}")
        for source in SOURCES
        for ext in ("hea", "dat")
    }
    if noise_hashes != reference["nstdb_sha256"]:
        raise ValueError("NSTDB files differ from the reference")

    conditions = ["clean"] + [
        f"{assignment}_{source}" for assignment in ASSIGNMENTS for source in SOURCES
    ]
    archive_hashes = {}
    resnet = {}
    for condition in conditions:
        for kind in ("raw", "chain"):
            for seed in MODEL_SEEDS:
                path = _archive_path(args.reference_predictions, condition, seed, kind)
                key = f"{condition}/{kind}/seed_{seed}"
                archive_hashes[key] = _sha(path)
                archive = core._load(path)
                _check_archive(archive, labels, records, patients)
                resnet[(condition, kind, seed)] = archive["predictions"]
    manifest = {
        "format_version": 1,
        "reference_results_sha256": _sha(args.reference_results),
        "reference_prediction_hashes": archive_hashes,
        "dsp_model_sha256": _sha(args.dsp_model),
        "dsp_clean_csv_sha256": _sha(args.dsp_clean_csv),
        "nstdb_sha256": noise_hashes,
        "cache_manifest_sha256": _sha(args.data_cache / "manifest.json"),
        "records": len(records),
        "patients": len(np.unique(patients)),
        "assignment_seeds": ASSIGNMENTS,
        "sources": SOURCES,
        "model_seeds": MODEL_SEEDS,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "replicates": REPLICATES,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            raise ValueError("output directory belongs to different inputs; preserve it")
    elif any(args.output_dir.iterdir()):
        raise ValueError("output directory has files but no manifest; preserve it")
    else:
        _atomic_json_write(manifest, manifest_path)
    prediction_dir = args.output_dir / "dsp_predictions"
    prediction_dir.mkdir(exist_ok=True)

    def dsp_scores(condition: str, kind: str, signal_v: np.ndarray) -> np.ndarray:
        path = prediction_dir / f"{condition}_{kind}.npz"
        if path.exists():
            archive = core._load(path)
            _check_archive(archive, labels, records, patients)
            return archive["predictions"]
        predictions = _dsp_predict(signal_v, saved, f"{condition}_{kind}")
        archive = {
            "labels": labels,
            "record_ids": records,
            "patient_ids": patients,
            "predictions": predictions,
        }
        _check_archive(archive, labels, records, patients)
        _save_dsp(path, labels, records, patients, predictions)
        return predictions

    dsp = {("clean", "raw"): dsp_scores("clean", "raw", signals_v)}
    clean_error = _check_archived_clean(args.dsp_clean_csv, records, labels, dsp[("clean", "raw")])
    clean_mv = signals_v * 1_000.0
    _, clean_chain, clean_clip = core._filter_and_quantize(
        clean_mv, hp_cutoff_hz=0.05, lp_cutoff_hz=150.0
    )
    dsp[("clean", "chain")] = dsp_scores("clean", "chain", clean_chain / 1_000.0)
    del clean_chain
    windows = {
        source: recorded_windows(args.nstdb, source, clean_mv.shape[-1]) for source in SOURCES
    }
    if len({len(value) for value in windows.values()}) != 1:
        raise ValueError("NSTDB sources have different window counts")
    window_count = len(windows[SOURCES[0]])
    assignment_hashes = []
    max_snr_error = 0.0
    max_clip = clean_clip
    for assignment_seed in ASSIGNMENTS:
        rng = np.random.default_rng(assignment_seed)
        assignment = np.concatenate(
            [
                rng.permutation(window_count)
                for _ in range((len(records) + window_count - 1) // window_count)
            ]
        )[: len(records)]
        digest = hashlib.sha256(assignment.astype(np.int64).tobytes()).hexdigest()
        assignment_hashes.append({"seed": assignment_seed, "sha256": digest})
        if assignment_hashes[-1] != reference["assignments"][len(assignment_hashes) - 1]:
            raise ValueError("assignment hashes differ from the reference")
        for source in SOURCES:
            condition = f"{assignment_seed}_{source}"
            print(f"Evaluating DSP {condition}", flush=True)
            noisy_mv, snr = match_pooled_snr(clean_mv, windows[source][assignment], 12.0)
            max_snr_error = max(max_snr_error, abs(snr - 12.0))
            _, chain_mv, clip = core._filter_and_quantize(
                noisy_mv, hp_cutoff_hz=0.05, lp_cutoff_hz=150.0
            )
            max_clip = max(max_clip, clip)
            dsp[(condition, "raw")] = dsp_scores(condition, "raw", noisy_mv / 1_000.0)
            dsp[(condition, "chain")] = dsp_scores(condition, "chain", chain_mv / 1_000.0)
    if assignment_hashes != reference["assignments"] or max_snr_error > 1e-3:
        raise ValueError("assignment hashes or pooled SNR differ from the reference")

    print(f"Computing {REPLICATES} shared patient bootstrap draws", flush=True)
    weights = _patient_weights(patients, REPLICATES, BOOTSTRAP_SEED)
    scores = {}
    for condition in conditions:
        for kind in ("raw", "chain"):
            scores[("dsp", condition, kind)] = _metric_draws(
                labels, dsp[(condition, kind)], weights
            )
            for seed in MODEL_SEEDS:
                scores[(seed, condition, kind)] = _metric_draws(
                    labels, resnet[(condition, kind, seed)], weights
                )
        print(f"Scored {condition}", flush=True)

    def family(condition: str, kind: str) -> tuple[np.ndarray, np.ndarray]:
        return (
            scores[("dsp", condition, kind)],
            np.mean([scores[(seed, condition, kind)] for seed in MODEL_SEEDS], axis=0),
        )

    def seed_scores(condition: str, kind: str) -> dict[str, Any]:
        return {
            str(seed): {
                "metrics": _estimate(scores[(seed, condition, kind)]),
                "change_vs_raw_clean": _estimate(
                    scores[(seed, condition, kind)] - scores[(seed, "clean", "raw")]
                ),
            }
            for seed in MODEL_SEEDS
        }

    def family_changes(pair: tuple[np.ndarray, np.ndarray]) -> dict[str, Any]:
        return {
            "dsp": _estimate(pair[0] - scores[("dsp", "clean", "raw")]),
            "resnet_mean": _estimate(
                pair[1] - np.mean([scores[(seed, "clean", "raw")] for seed in MODEL_SEEDS], axis=0)
            ),
        }

    clean_raw = family("clean", "raw")
    clean_chain = family("clean", "chain")
    clean_effect = tuple(
        chain_score - raw_score
        for chain_score, raw_score in zip(clean_chain, clean_raw, strict=True)
    )
    rows = []
    for condition in conditions[1:]:
        raw, chained = family(condition, "raw"), family(condition, "chain")
        interactions = tuple(chained[i] - raw[i] - clean_effect[i] for i in range(2))
        assignment, source = condition.split("_")
        rows.append(
            {
                "assignment_seed": int(assignment),
                "source": source,
                "raw": {
                    "dsp": _estimate(raw[0]),
                    "resnet_mean": _estimate(raw[1]),
                    "dsp_minus_resnet": _estimate(raw[0] - raw[1]),
                },
                "chain": {
                    "dsp": _estimate(chained[0]),
                    "resnet_mean": _estimate(chained[1]),
                    "dsp_minus_resnet": _estimate(chained[0] - chained[1]),
                },
                "change_vs_raw_clean": {
                    "raw": family_changes(raw),
                    "chain": family_changes(chained),
                },
                "resnet_seeds": {
                    "raw": seed_scores(condition, "raw"),
                    "chain": seed_scores(condition, "chain"),
                },
                "interaction": {
                    "dsp": _estimate(interactions[0]),
                    "resnet_mean": _estimate(interactions[1]),
                    "dsp_minus_resnet": _estimate(interactions[0] - interactions[1]),
                },
            }
        )

    summaries = []
    for source in [*SOURCES, "all"]:
        selected = [
            condition
            for condition in conditions[1:]
            if source == "all" or condition.endswith(f"_{source}")
        ]
        raw = tuple(np.mean([family(c, "raw")[i] for c in selected], axis=0) for i in range(2))
        chained = tuple(
            np.mean([family(c, "chain")[i] for c in selected], axis=0) for i in range(2)
        )
        interaction = tuple(chained[i] - raw[i] - clean_effect[i] for i in range(2))
        summaries.append(
            {
                "source": source,
                "condition_count": len(selected),
                **{
                    name: {
                        "dsp": _estimate(pair[0]),
                        "resnet_mean": _estimate(pair[1]),
                        "dsp_minus_resnet": _estimate(pair[0] - pair[1]),
                    }
                    for name, pair in (
                        ("raw", raw),
                        ("chain", chained),
                        ("interaction", interaction),
                    )
                },
            }
        )
    return {
        "experiment": "recorded_noise_classifier_family_comparison",
        "manifest": manifest,
        "protocol": "notes/runs/2026-12-16-recorded-noise-classifier-family-protocol.md",
        "metric_units": "fractions; multiply differences by 100 for percentage points",
        "clean": {
            kind: {
                "dsp": _estimate(pair[0]),
                "resnet_mean": _estimate(pair[1]),
                "dsp_minus_resnet": _estimate(pair[0] - pair[1]),
                "resnet_seeds": seed_scores("clean", kind),
            }
            for kind, pair in (("raw", clean_raw), ("chain", clean_chain))
        },
        "clean_effect": {
            "dsp": _estimate(clean_effect[0]),
            "resnet_mean": _estimate(clean_effect[1]),
        },
        "condition_results": rows,
        "source_summaries": summaries,
        "checks": {
            "dsp_clean_max_abs_error": clean_error,
            "assignment_hashes": assignment_hashes,
            "max_snr_deviation_db": max_snr_error,
            "max_clipped_fraction": max_clip,
        },
        "limits": "Pointwise patient intervals condition on fixed models and three NSTDB "
        "recordings. "
        "The five assignments reuse those recordings; the DSP model is one fitted model. "
        "No multiplicity correction or clinical or hardware validation is implied.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "ptbxl",
        "data-cache",
        "nstdb",
        "reference-results",
        "reference-predictions",
        "dsp-model",
        "dsp-clean-csv",
        "output-dir",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args)
    output = args.output_dir / "results.json"
    _atomic_json_write(result, output)
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
