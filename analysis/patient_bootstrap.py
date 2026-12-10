"""Paired patient-cluster bootstrap for recovery and ADC comparisons.

Input NPZ files must contain aligned ``patient_ids``, ``labels`` and
``predictions`` arrays. Labels and predictions have shape
(records, classes); patient IDs group records into bootstrap clusters.
``predictions`` has values in [0, 1]. Model predictions from different
conditions/seeds must use the exact same patient and record order.
Bootstrap multiplicities are represented as per-record integer weights, which
is equivalent to explicitly repeating every record for each sampled patient.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score


def macro_auc(labels: np.ndarray, predictions: np.ndarray) -> float:
    values = [
        roc_auc_score(labels[:, index], predictions[:, index])
        for index in range(labels.shape[-1])
        if np.unique(labels[:, index]).size == 2
    ]
    if not values:
        raise ValueError("this sample has no label with both classes")
    return float(np.mean(values))


class _WeightedBinaryAUC:
    """Evaluate weighted binary AUROC without sorting the scores per resample."""

    def __init__(self, labels: np.ndarray, predictions: np.ndarray) -> None:
        self.order = np.argsort(predictions, kind="mergesort")
        sorted_scores = predictions[self.order]
        group_starts = np.r_[True, sorted_scores[1:] != sorted_scores[:-1]]
        self.groups = np.cumsum(group_starts, dtype=np.int64) - 1
        self.group_count = int(self.groups[-1]) + 1
        self.labels = np.asarray(labels[self.order], dtype=np.float64)

    def score(self, sample_weights: np.ndarray) -> float | None:
        ordered_weights = np.asarray(sample_weights[self.order], dtype=np.float64)
        positive_mass = np.bincount(
            self.groups,
            weights=ordered_weights * self.labels,
            minlength=self.group_count,
        )
        negative_mass = np.bincount(
            self.groups,
            weights=ordered_weights * (1.0 - self.labels),
            minlength=self.group_count,
        )
        positive_total = float(np.sum(positive_mass))
        negative_total = float(np.sum(negative_mass))
        if positive_total == 0 or negative_total == 0:
            return None
        negative_below = np.cumsum(negative_mass) - negative_mass
        numerator = np.sum(positive_mass * (negative_below + 0.5 * negative_mass))
        return float(numerator / (positive_total * negative_total))


def _weighted_macro_auc(
    aucs: list[_WeightedBinaryAUC], sample_weights: np.ndarray
) -> float:
    values = [value for auc in aucs if (value := auc.score(sample_weights)) is not None]
    if not values:
        raise ValueError("this bootstrap sample has no label with both classes")
    return float(np.mean(values))


def _load(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        required = {"patient_ids", "labels", "predictions"}
        if not required.issubset(data.files):
            raise ValueError(f"{path} must contain {sorted(required)}")
        result = {key: data[key] for key in required}
        if "record_ids" in data.files:
            result["record_ids"] = data["record_ids"]
    if result["labels"].shape != result["predictions"].shape:
        raise ValueError(f"label/prediction shapes do not match in {path}")
    if result["labels"].ndim != 2 or len(result["patient_ids"]) != result["labels"].shape[0]:
        raise ValueError(
            f"arrays in {path} must be records x classes with one patient ID per record"
        )
    return result


def _paired_interval(
    first: dict[str, np.ndarray],
    second: dict[str, np.ndarray],
    *,
    replicates: int,
    seed: int,
    compare_first_to_second: bool = False,
) -> dict[str, Any]:
    for key in ("patient_ids", "labels"):
        if not np.array_equal(first[key], second[key]):
            raise ValueError(f"paired files disagree on {key}")
    if "record_ids" in first and "record_ids" in second and not np.array_equal(
        first["record_ids"], second["record_ids"]
    ):
        raise ValueError("paired files disagree on record_ids")
    patient_ids = first["patient_ids"]
    labels = first["labels"]
    differences = np.empty(replicates, dtype=float)
    rng = np.random.default_rng(seed)
    unique_patients, patient_index = np.unique(patient_ids, return_inverse=True)
    class_indices = [
        index
        for index in range(labels.shape[-1])
        if np.unique(labels[:, index]).size == 2
    ]
    first_auc_specs = [
        _WeightedBinaryAUC(labels[:, index], first["predictions"][:, index])
        for index in class_indices
    ]
    second_auc_specs = [
        _WeightedBinaryAUC(labels[:, index], second["predictions"][:, index])
        for index in class_indices
    ]
    for draw in range(replicates):
        sampled_patients = rng.integers(
            0, len(unique_patients), size=len(unique_patients)
        )
        patient_weights = np.bincount(sampled_patients, minlength=len(unique_patients))
        record_weights = patient_weights[patient_index]
        try:
            first_auc = _weighted_macro_auc(first_auc_specs, record_weights)
            second_auc = _weighted_macro_auc(second_auc_specs, record_weights)
            differences[draw] = (
                first_auc - second_auc
                if compare_first_to_second
                else second_auc - first_auc
            )
        except ValueError:
            differences[draw] = np.nan
    differences = differences[np.isfinite(differences)]
    if not len(differences):
        raise ValueError("all bootstrap draws lacked both classes for every label")
    first_auc = macro_auc(labels, first["predictions"])
    second_auc = macro_auc(labels, second["predictions"])
    point_difference = first_auc - second_auc if compare_first_to_second else second_auc - first_auc
    return {
        "first_macro_auroc": first_auc,
        "second_macro_auroc": second_auc,
        "paired_difference": point_difference,
        "paired_difference_pp": 100 * point_difference,
        "ci95": np.percentile(differences, [2.5, 97.5]).tolist(),
        "ci95_pp": (100 * np.percentile(differences, [2.5, 97.5])).tolist(),
        "valid_bootstrap_replicates": int(len(differences)),
        "patient_clusters": int(len(unique_patients)),
    }


def compare(
    first_path: Path,
    second_path: Path,
    replicates: int,
    seed: int,
    *,
    compare_first_to_second: bool = False,
) -> dict[str, Any]:
    return _paired_interval(
        _load(first_path),
        _load(second_path),
        replicates=replicates,
        seed=seed,
        compare_first_to_second=compare_first_to_second,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", type=Path, required=True, help="Reference prediction NPZ")
    parser.add_argument("--second", type=Path, required=True, help="Comparison prediction NPZ")
    parser.add_argument("--replicates", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = compare(args.first, args.second, args.replicates, args.seed)
    payload = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
