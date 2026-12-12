"""Paired patient-cluster uncertainty for the PTB-XL denoiser pilot."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import f1_score

from analysis.patient_bootstrap import _WeightedBinaryAUC, macro_auc
from data.ptbxl import CLASSES as PTBXL_CLASSES

CONDITIONS = ("clean", "corrupted", "denoised")
EXPECTED_SEEDS = (0, 1, 2)


def _read_patient_map(metadata_csv: Path) -> dict[int, int]:
    patient_by_record: dict[int, int] = {}
    with metadata_csv.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        required = {"ecg_id", "patient_id"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"{metadata_csv} must contain ecg_id and patient_id")
        for row in reader:
            try:
                record_id = int(float(row["ecg_id"]))
                patient_id = int(float(row["patient_id"]))
            except (TypeError, ValueError) as exc:
                raise ValueError("PTB-XL metadata has a missing or invalid ID") from exc
            existing = patient_by_record.setdefault(record_id, patient_id)
            if existing != patient_id:
                raise ValueError(f"record {record_id} maps to multiple patients")
    return patient_by_record


def _load_predictions(
    predictions_csv: Path, patient_by_record: dict[int, int]
) -> dict[int, dict[str, np.ndarray]]:
    label_fields = [f"true_{name}" for name in PTBXL_CLASSES]
    probability_fields = [
        f"{condition}_{name}" for condition in CONDITIONS for name in PTBXL_CLASSES
    ]
    required = {"model_seed", "record_id", *label_fields, *probability_fields}
    grouped: dict[int, list[dict[str, str]]] = {}
    with predictions_csv.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{predictions_csv} is missing columns: {sorted(missing)}")
        for row in reader:
            seed = int(row["model_seed"])
            grouped.setdefault(seed, []).append(row)

    if tuple(sorted(grouped)) != EXPECTED_SEEDS:
        raise ValueError(f"Expected model seeds {EXPECTED_SEEDS}, got {tuple(sorted(grouped))}")

    result: dict[int, dict[str, np.ndarray]] = {}
    reference_records: np.ndarray | None = None
    reference_labels: np.ndarray | None = None
    reference_patients: np.ndarray | None = None
    for seed in EXPECTED_SEEDS:
        rows = grouped[seed]
        record_ids = np.asarray([int(row["record_id"]) for row in rows], dtype=np.int64)
        if len(record_ids) != len(np.unique(record_ids)):
            raise ValueError(f"seed {seed} has duplicate test record IDs")
        missing_records = sorted(set(record_ids.tolist()).difference(patient_by_record))
        if missing_records:
            raise ValueError(f"PTB-XL metadata is missing records: {missing_records[:10]}")
        labels = np.asarray(
            [[int(row[field]) for field in label_fields] for row in rows], dtype=np.uint8
        )
        if not np.isin(labels, [0, 1]).all():
            raise ValueError(f"seed {seed} contains non-binary labels")
        patient_ids = np.asarray(
            [patient_by_record[int(record_id)] for record_id in record_ids], dtype=np.int64
        )
        predictions = {
            condition: np.asarray(
                [[float(row[f"{condition}_{name}"]) for name in PTBXL_CLASSES] for row in rows],
                dtype=np.float64,
            )
            for condition in CONDITIONS
        }
        if any(
            not np.isfinite(values).all() or np.any(values < 0.0) or np.any(values > 1.0)
            for values in predictions.values()
        ):
            raise ValueError(f"seed {seed} has invalid class probabilities")

        if reference_records is None:
            reference_records = record_ids
            reference_labels = labels
            reference_patients = patient_ids
        elif not (
            np.array_equal(record_ids, reference_records)
            and np.array_equal(labels, reference_labels)
            and np.array_equal(patient_ids, reference_patients)
        ):
            raise ValueError("seeds do not share identical record, label, and patient order")
        result[seed] = {
            "record_ids": record_ids,
            "patient_ids": patient_ids,
            "labels": labels,
            **predictions,
        }
    return result


def _macro_f1(
    labels: np.ndarray, predictions: np.ndarray, sample_weights: np.ndarray | None = None
) -> float:
    predicted_labels = predictions >= 0.5
    weights = (
        np.ones(labels.shape[0], dtype=np.float64)
        if sample_weights is None
        else np.asarray(sample_weights, dtype=np.float64)
    )
    weighted_true = weights[:, None] * labels
    true_positive = np.sum(weighted_true * predicted_labels, axis=0)
    false_positive = np.sum(weights[:, None] * (1 - labels) * predicted_labels, axis=0)
    false_negative = np.sum(weighted_true * (1 - predicted_labels), axis=0)
    denominator = 2 * true_positive + false_positive + false_negative
    scores = np.divide(
        2 * true_positive,
        denominator,
        out=np.zeros_like(denominator, dtype=np.float64),
        where=denominator > 0,
    )
    return float(np.mean(scores))


def _weighted_macro_auc_batch(
    aucs: list[_WeightedBinaryAUC], record_weights: np.ndarray
) -> np.ndarray:
    batch_size = record_weights.shape[0]
    row_offsets = np.arange(batch_size, dtype=np.int64)[:, None]
    class_scores = []
    for auc in aucs:
        ordered_weights = record_weights[:, auc.order]
        group_ids = row_offsets * auc.group_count + auc.groups[None, :]
        positive_mass = np.bincount(
            group_ids.ravel(),
            weights=(ordered_weights * auc.labels[None, :]).ravel(),
            minlength=batch_size * auc.group_count,
        ).reshape(batch_size, auc.group_count)
        negative_mass = np.bincount(
            group_ids.ravel(),
            weights=(ordered_weights * (1.0 - auc.labels[None, :])).ravel(),
            minlength=batch_size * auc.group_count,
        ).reshape(batch_size, auc.group_count)
        positive_total = np.sum(positive_mass, axis=1)
        negative_total = np.sum(negative_mass, axis=1)
        negative_below = np.cumsum(negative_mass, axis=1) - negative_mass
        numerator = np.sum(positive_mass * (negative_below + 0.5 * negative_mass), axis=1)
        denominator = positive_total * negative_total
        class_scores.append(
            np.divide(
                numerator,
                denominator,
                out=np.full(batch_size, np.nan, dtype=np.float64),
                where=denominator > 0,
            )
        )
    with np.errstate(invalid="ignore"):
        scores = np.nanmean(np.stack(class_scores), axis=0)
    if not np.isfinite(scores).all():
        raise ValueError("a bootstrap sample had no valid class AUROC")
    return scores


def _macro_f1_batch(
    labels: np.ndarray, predictions: np.ndarray, record_weights: np.ndarray
) -> np.ndarray:
    predicted_labels = predictions >= 0.5
    true_positive = record_weights @ (labels * predicted_labels)
    false_positive = record_weights @ ((1 - labels) * predicted_labels)
    false_negative = record_weights @ (labels * (1 - predicted_labels))
    denominator = 2 * true_positive + false_positive + false_negative
    class_scores = np.divide(
        2 * true_positive,
        denominator,
        out=np.zeros_like(denominator, dtype=np.float64),
        where=denominator > 0,
    )
    return np.mean(class_scores, axis=1)


def _summarize_draws(estimate: float, draws: np.ndarray, *, scale: float = 100.0) -> dict[str, Any]:
    valid = draws[np.isfinite(draws)]
    if not len(valid):
        raise ValueError("no valid bootstrap draws for a contrast")
    interval = np.percentile(valid, [2.5, 97.5]) * scale
    return {
        "estimate": float(estimate * scale),
        "ci95": [float(interval[0]), float(interval[1])],
        "valid_bootstrap_replicates": int(len(valid)),
    }


def analyze(
    predictions_csv: Path,
    metadata_csv: Path,
    *,
    replicates: int = 10_000,
    seed: int = 20261210,
) -> dict[str, Any]:
    if replicates < 1:
        raise ValueError("replicates must be positive")
    patient_by_record = _read_patient_map(metadata_csv)
    data = _load_predictions(predictions_csv, patient_by_record)
    first = data[EXPECTED_SEEDS[0]]
    labels = first["labels"]
    patient_ids = first["patient_ids"]
    unique_patients, patient_index = np.unique(patient_ids, return_inverse=True)
    if labels.shape[0] != 2_158 or len(unique_patients) != 1_877:
        raise ValueError(
            "expected PTB-XL fold 10 to contain 2,158 records from 1,877 patients; "
            f"found {labels.shape[0]} records from {len(unique_patients)} patients"
        )

    point_metrics: dict[int, dict[str, dict[str, float]]] = {}
    auc_specs: dict[int, dict[str, list[_WeightedBinaryAUC]]] = {}
    f1_values: dict[int, dict[str, np.ndarray]] = {}
    for model_seed, values in data.items():
        point_metrics[model_seed] = {}
        auc_specs[model_seed] = {}
        f1_values[model_seed] = {}
        for condition in CONDITIONS:
            probabilities = values[condition]
            point_auc = macro_auc(labels, probabilities)
            point_f1 = float(
                f1_score(labels, probabilities >= 0.5, average="macro", zero_division=0)
            )
            if abs(point_f1 - _macro_f1(labels, probabilities)) > 1e-12:
                raise AssertionError(
                    "weighted F1 implementation differs from sklearn at unit weights"
                )
            point_metrics[model_seed][condition] = {
                "macro_auroc": point_auc,
                "macro_f1_at_0_5": point_f1,
            }
            auc_specs[model_seed][condition] = [
                _WeightedBinaryAUC(labels[:, index], probabilities[:, index])
                for index in range(labels.shape[1])
            ]
            f1_values[model_seed][condition] = probabilities

    rng = np.random.default_rng(seed)
    auc_draws = {
        model_seed: {condition: np.empty(replicates, dtype=np.float64) for condition in CONDITIONS}
        for model_seed in EXPECTED_SEEDS
    }
    f1_draws = {
        model_seed: {condition: np.empty(replicates, dtype=np.float64) for condition in CONDITIONS}
        for model_seed in EXPECTED_SEEDS
    }
    batch_size = 256
    for batch_start in range(0, replicates, batch_size):
        batch_stop = min(batch_start + batch_size, replicates)
        draw_count = batch_stop - batch_start
        sampled_patient_indices = rng.integers(
            0, len(unique_patients), size=(draw_count, len(unique_patients))
        )
        patient_row_ids = np.arange(draw_count, dtype=np.int64)[:, None]
        patient_weights = np.bincount(
            (patient_row_ids * len(unique_patients) + sampled_patient_indices).ravel(),
            minlength=draw_count * len(unique_patients),
        ).reshape(draw_count, len(unique_patients))
        record_weights = patient_weights[:, patient_index]
        for model_seed in EXPECTED_SEEDS:
            for condition in CONDITIONS:
                auc_draws[model_seed][condition][batch_start:batch_stop] = (
                    _weighted_macro_auc_batch(auc_specs[model_seed][condition], record_weights)
                )
                f1_draws[model_seed][condition][batch_start:batch_stop] = _macro_f1_batch(
                    labels, f1_values[model_seed][condition], record_weights
                )

    seed_results: dict[str, Any] = {}
    pooled_estimates: dict[str, dict[str, float]] = {}
    pooled_auc_draws: dict[str, np.ndarray] = {}
    pooled_f1_draws: dict[str, np.ndarray] = {}
    for condition in CONDITIONS:
        pooled_estimates[condition] = {
            metric: float(
                np.mean(
                    [point_metrics[model_seed][condition][metric] for model_seed in EXPECTED_SEEDS]
                )
            )
            for metric in ("macro_auroc", "macro_f1_at_0_5")
        }
        pooled_auc_draws[condition] = np.mean(
            [auc_draws[model_seed][condition] for model_seed in EXPECTED_SEEDS], axis=0
        )
        pooled_f1_draws[condition] = np.mean(
            [f1_draws[model_seed][condition] for model_seed in EXPECTED_SEEDS], axis=0
        )

    pooled_gap_draws = pooled_auc_draws["clean"] - pooled_auc_draws["corrupted"]
    pooled_recovery_draws = np.full(replicates, np.nan, dtype=np.float64)
    positive_pooled_gap = pooled_gap_draws > 0
    pooled_recovery_draws[positive_pooled_gap] = (
        pooled_auc_draws["denoised"][positive_pooled_gap]
        - pooled_auc_draws["corrupted"][positive_pooled_gap]
    ) / pooled_gap_draws[positive_pooled_gap]

    seed_recovery_draws: list[np.ndarray] = []
    for model_seed in EXPECTED_SEEDS:
        seed_values = point_metrics[model_seed]
        point_gap = seed_values["clean"]["macro_auroc"] - seed_values["corrupted"]["macro_auroc"]
        point_gain = (
            seed_values["denoised"]["macro_auroc"] - seed_values["corrupted"]["macro_auroc"]
        )
        point_half_gap_excess = seed_values["denoised"]["macro_auroc"] - 0.5 * (
            seed_values["clean"]["macro_auroc"] + seed_values["corrupted"]["macro_auroc"]
        )
        seed_gap_draws = auc_draws[model_seed]["clean"] - auc_draws[model_seed]["corrupted"]
        seed_recovery = np.full(replicates, np.nan, dtype=np.float64)
        positive_gap = seed_gap_draws > 0
        seed_recovery[positive_gap] = (
            auc_draws[model_seed]["denoised"][positive_gap]
            - auc_draws[model_seed]["corrupted"][positive_gap]
        ) / seed_gap_draws[positive_gap]
        seed_recovery_draws.append(seed_recovery)

        contrast_estimates = {
            "clean_minus_corrupted_macro_auroc_pp": point_gap,
            "denoised_minus_corrupted_macro_auroc_pp": point_gain,
            "denoised_minus_clean_macro_auroc_pp": (
                seed_values["denoised"]["macro_auroc"] - seed_values["clean"]["macro_auroc"]
            ),
            "denoised_minus_halfway_macro_auroc_pp": point_half_gap_excess,
            "denoised_minus_corrupted_macro_f1_pp": (
                seed_values["denoised"]["macro_f1_at_0_5"]
                - seed_values["corrupted"]["macro_f1_at_0_5"]
            ),
            "denoised_minus_clean_macro_f1_pp": (
                seed_values["denoised"]["macro_f1_at_0_5"] - seed_values["clean"]["macro_f1_at_0_5"]
            ),
        }
        draw_contrasts = {
            "clean_minus_corrupted_macro_auroc_pp": (
                auc_draws[model_seed]["clean"] - auc_draws[model_seed]["corrupted"]
            ),
            "denoised_minus_corrupted_macro_auroc_pp": (
                auc_draws[model_seed]["denoised"] - auc_draws[model_seed]["corrupted"]
            ),
            "denoised_minus_clean_macro_auroc_pp": (
                auc_draws[model_seed]["denoised"] - auc_draws[model_seed]["clean"]
            ),
            "denoised_minus_halfway_macro_auroc_pp": (
                auc_draws[model_seed]["denoised"]
                - 0.5 * (auc_draws[model_seed]["clean"] + auc_draws[model_seed]["corrupted"])
            ),
            "denoised_minus_corrupted_macro_f1_pp": (
                f1_draws[model_seed]["denoised"] - f1_draws[model_seed]["corrupted"]
            ),
            "denoised_minus_clean_macro_f1_pp": (
                f1_draws[model_seed]["denoised"] - f1_draws[model_seed]["clean"]
            ),
        }
        seed_results[str(model_seed)] = {
            "condition_metrics": seed_values,
            "contrasts": {
                name: _summarize_draws(value, draw_contrasts[name])
                for name, value in contrast_estimates.items()
            },
            "recovery_fraction_of_positive_clean_gap": {
                "estimate": float(point_gain / point_gap) if point_gap > 0 else None,
                "ci95": (
                    np.percentile(seed_recovery[np.isfinite(seed_recovery)], [2.5, 97.5]).tolist()
                    if np.isfinite(seed_recovery).any()
                    else None
                ),
                "valid_bootstrap_replicates": int(np.isfinite(seed_recovery).sum()),
                "positive_clean_gap_bootstrap_fraction": float(np.mean(positive_gap)),
            },
        }

    pooled_contrast_estimates = {
        "clean_minus_corrupted_macro_auroc_pp": (
            pooled_estimates["clean"]["macro_auroc"] - pooled_estimates["corrupted"]["macro_auroc"]
        ),
        "denoised_minus_corrupted_macro_auroc_pp": (
            pooled_estimates["denoised"]["macro_auroc"]
            - pooled_estimates["corrupted"]["macro_auroc"]
        ),
        "denoised_minus_clean_macro_auroc_pp": (
            pooled_estimates["denoised"]["macro_auroc"] - pooled_estimates["clean"]["macro_auroc"]
        ),
        "denoised_minus_halfway_macro_auroc_pp": (
            pooled_estimates["denoised"]["macro_auroc"]
            - 0.5
            * (
                pooled_estimates["clean"]["macro_auroc"]
                + pooled_estimates["corrupted"]["macro_auroc"]
            )
        ),
        "denoised_minus_corrupted_macro_f1_pp": (
            pooled_estimates["denoised"]["macro_f1_at_0_5"]
            - pooled_estimates["corrupted"]["macro_f1_at_0_5"]
        ),
        "denoised_minus_clean_macro_f1_pp": (
            pooled_estimates["denoised"]["macro_f1_at_0_5"]
            - pooled_estimates["clean"]["macro_f1_at_0_5"]
        ),
    }
    pooled_draw_contrasts = {
        "clean_minus_corrupted_macro_auroc_pp": pooled_auc_draws["clean"]
        - pooled_auc_draws["corrupted"],
        "denoised_minus_corrupted_macro_auroc_pp": pooled_auc_draws["denoised"]
        - pooled_auc_draws["corrupted"],
        "denoised_minus_clean_macro_auroc_pp": pooled_auc_draws["denoised"]
        - pooled_auc_draws["clean"],
        "denoised_minus_halfway_macro_auroc_pp": pooled_auc_draws["denoised"]
        - 0.5 * (pooled_auc_draws["clean"] + pooled_auc_draws["corrupted"]),
        "denoised_minus_corrupted_macro_f1_pp": pooled_f1_draws["denoised"]
        - pooled_f1_draws["corrupted"],
        "denoised_minus_clean_macro_f1_pp": pooled_f1_draws["denoised"] - pooled_f1_draws["clean"],
    }
    mean_seed_recovery = np.full(replicates, np.nan, dtype=np.float64)
    all_positive_seed_gaps = np.logical_and.reduce(
        [np.isfinite(values) for values in seed_recovery_draws]
    )
    for draw in np.flatnonzero(all_positive_seed_gaps):
        mean_seed_recovery[draw] = float(np.mean([values[draw] for values in seed_recovery_draws]))
    point_seed_recoveries = [
        seed_results[str(model_seed)]["recovery_fraction_of_positive_clean_gap"]["estimate"]
        for model_seed in EXPECTED_SEEDS
    ]
    point_mean_seed_recovery = float(np.mean(point_seed_recoveries))
    mean_seed_recovery_ci = (
        np.percentile(mean_seed_recovery[np.isfinite(mean_seed_recovery)], [2.5, 97.5]).tolist()
        if np.isfinite(mean_seed_recovery).any()
        else None
    )
    if mean_seed_recovery_ci is None:
        h4_verdict = "not estimable: no draw had positive gaps for all seeds"
    elif mean_seed_recovery_ci[0] > 0.5:
        h4_verdict = "patient-bootstrap interval supports more than half the mean seed-specific gap"
    elif mean_seed_recovery_ci[1] < 0.5:
        h4_verdict = (
            "patient-bootstrap interval places mean seed-specific recovery below half the gap"
        )
    else:
        h4_verdict = "patient-bootstrap interval includes the half-recovery threshold"

    pooled_result = {
        "condition_metrics": pooled_estimates,
        "contrasts": {
            name: _summarize_draws(value, pooled_draw_contrasts[name])
            for name, value in pooled_contrast_estimates.items()
        },
        "recovery_fraction_of_positive_clean_gap": {
            "ratio_of_mean_seed_metrics": _summarize_draws(
                (
                    pooled_estimates["denoised"]["macro_auroc"]
                    - pooled_estimates["corrupted"]["macro_auroc"]
                )
                / (
                    pooled_estimates["clean"]["macro_auroc"]
                    - pooled_estimates["corrupted"]["macro_auroc"]
                ),
                pooled_recovery_draws,
                scale=1.0,
            ),
            "mean_of_seed_specific_ratios": {
                "estimate": point_mean_seed_recovery,
                "ci95": mean_seed_recovery_ci,
                "valid_bootstrap_replicates": int(np.isfinite(mean_seed_recovery).sum()),
                "all_seed_gaps_positive_bootstrap_fraction": float(np.mean(all_positive_seed_gaps)),
            },
        },
    }
    return {
        "experiment": "Paired patient-cluster uncertainty for the 1 Hz high-pass denoiser pilot",
        "data": {
            "dataset": "PTB-XL 1.0.3",
            "lead": "II",
            "sampling_rate_hz": 500,
            "test_fold": 10,
            "records": int(labels.shape[0]),
            "patient_clusters": int(len(unique_patients)),
            "model_seeds": list(EXPECTED_SEEDS),
            "classes": list(PTBXL_CLASSES),
            "positive_records_by_class": {
                name: int(np.sum(labels[:, index])) for index, name in enumerate(PTBXL_CLASSES)
            },
        },
        "method": {
            "metric": "macro AUROC, primary; macro F1 at fixed 0.5 threshold, secondary",
            "bootstrap": (
                "paired patient-cluster percentile bootstrap with shared patient draws "
                "for all signal conditions and fixed model seeds"
            ),
            "replicates_requested": int(replicates),
            "bootstrap_seed": int(seed),
            "confidence_level": 0.95,
            "units": (
                "AUROC and F1 differences in percentage points; recovery fraction is dimensionless"
            ),
            "interpretation": (
                "Intervals condition on one test fold, its patients, three fixed classifier "
                "seeds, and trained denoisers. They do not measure training-seed or "
                "test-split variation."
            ),
        },
        "point_estimates_by_seed": seed_results,
        "mean_across_fixed_seeds": pooled_result,
        "h4_pilot_follow_up": {
            "original_pilot_rule": (
                "mean seed-specific recovery fraction >= 0.5 when each "
                "clean-to-corrupted macro-AUROC gap is positive"
            ),
            "point_estimate_mean_seed_recovery_fraction": point_mean_seed_recovery,
            "bootstrap_ci95_mean_seed_recovery_fraction": pooled_result[
                "recovery_fraction_of_positive_clean_gap"
            ]["mean_of_seed_specific_ratios"]["ci95"],
            "halfway_excess_ci95_pp": pooled_result["contrasts"][
                "denoised_minus_halfway_macro_auroc_pp"
            ]["ci95"],
            "verdict": h4_verdict,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions-csv", type=Path, required=True)
    parser.add_argument("--metadata-csv", type=Path, required=True)
    parser.add_argument("--replicates", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    result = analyze(
        args.predictions_csv,
        args.metadata_csv,
        replicates=args.replicates,
        seed=args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result["h4_pilot_follow_up"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
