"""Generate paired patient-cluster intervals for the fixed-model high-pass sweep.

The saved clean checkpoints and AFE caches are reused; this script performs no training.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score

from afe.chain import AFEConfig
from data.ptbxl import CLASSES, load_ptbxl
from run import ROOT, _evaluate, _load_models, expand, load_config
from train_baseline import _device_for
from train_recovery import _fold_indices, _load_or_create_corrupted_data

METRIC_TOLERANCES = {"macro_auroc": 2e-5, "macro_f1": 5e-4}
TARGET_CLASSES = ("MI", "STTC")


class _WeightedBinaryAUC:
    """Weighted binary AUROC without sorting scores for every bootstrap draw."""

    def __init__(self, labels: np.ndarray, predictions: np.ndarray) -> None:
        labels = np.asarray(labels, dtype=np.float64)
        predictions = np.asarray(predictions, dtype=np.float64)
        if labels.shape != predictions.shape or labels.ndim != 1:
            raise ValueError("labels and predictions must be aligned one-dimensional arrays")
        if not np.isfinite(predictions).all() or not np.isin(labels, [0.0, 1.0]).all():
            raise ValueError("AUROC inputs contain non-finite predictions or non-binary labels")
        self.order = np.argsort(predictions, kind="mergesort")
        sorted_scores = predictions[self.order]
        group_starts = np.r_[True, sorted_scores[1:] != sorted_scores[:-1]]
        self.groups = np.cumsum(group_starts, dtype=np.int64) - 1
        self.group_count = int(self.groups[-1]) + 1
        self.labels = labels[self.order]

    def score(self, record_weights: np.ndarray) -> float | None:
        ordered_weights = np.asarray(record_weights[self.order], dtype=np.float64)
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
        if positive_total == 0.0 or negative_total == 0.0:
            return None
        negative_below = np.cumsum(negative_mass) - negative_mass
        numerator = np.sum(positive_mass * (negative_below + 0.5 * negative_mass))
        return float(numerator / (positive_total * negative_total))


def _check_metrics(
    actual: dict[str, Any],
    expected: dict[str, Any],
    *,
    seed: int,
    cutoff_hz: float,
) -> dict[str, float]:
    differences: dict[str, float] = {}
    for metric, tolerance in METRIC_TOLERANCES.items():
        difference = abs(float(actual[metric]) - float(expected[metric]))
        differences[metric] = difference
        if difference > tolerance:
            raise ValueError(
                f"seed {seed} {cutoff_hz:g} Hz {metric} changed: "
                f"{actual[metric]} vs archived {expected[metric]} "
                f"(absolute difference {difference:.8g}; tolerance {tolerance:.8g})"
            )
    for class_name in CLASSES:
        actual_auc = float(actual["per_class_auroc"][class_name])
        expected_auc = float(expected["per_class_auroc"][class_name])
        difference = abs(actual_auc - expected_auc)
        differences[f"per_class_auroc_{class_name}"] = difference
        if difference > METRIC_TOLERANCES["macro_auroc"]:
            raise ValueError(
                f"seed {seed} {cutoff_hz:g} Hz {class_name} AUROC changed: "
                f"{actual_auc} vs archived {expected_auc}"
            )
    return differences


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        required = {"patient_ids", "record_ids", "labels", "predictions"}
        if not required.issubset(data.files):
            raise ValueError(f"{path} must contain {sorted(required)}")
        arrays = {name: data[name] for name in required}
    if arrays["labels"].shape != arrays["predictions"].shape:
        raise ValueError(f"label/prediction shape mismatch in {path}")
    return arrays


def _point_drops(
    labels: np.ndarray, clean: np.ndarray, filtered: np.ndarray
) -> np.ndarray:
    return np.asarray(
        [
            roc_auc_score(labels[:, index], clean[:, index])
            - roc_auc_score(labels[:, index], filtered[:, index])
            for index in range(labels.shape[1])
        ],
        dtype=np.float64,
    )


def _metric_names(class_names: tuple[str, ...]) -> list[str]:
    return [
        "macro_auroc",
        *class_names,
        "MI_vs_other_class_mean",
        "STTC_vs_other_class_mean",
    ]


def _drop_vector(class_drops: np.ndarray, class_names: tuple[str, ...]) -> np.ndarray:
    values = [float(np.mean(class_drops))]
    values.extend(float(value) for value in class_drops)
    for target in TARGET_CLASSES:
        target_index = class_names.index(target)
        other = np.delete(class_drops, target_index)
        values.append(float(class_drops[target_index] - np.mean(other)))
    return np.asarray(values, dtype=np.float64)


def _interval_payload(point: float, draws: np.ndarray) -> dict[str, Any]:
    valid = np.asarray(draws, dtype=np.float64)
    valid = valid[np.isfinite(valid)]
    if not len(valid):
        raise ValueError("no valid patient-bootstrap replicates for an AUROC contrast")
    limits = np.percentile(valid, [2.5, 97.5])
    return {
        "point_drop": float(point),
        "point_drop_pp": float(100.0 * point),
        "ci95": [float(limits[0]), float(limits[1])],
        "ci95_pp": [float(100.0 * limits[0]), float(100.0 * limits[1])],
        "valid_bootstrap_replicates": int(len(valid)),
    }


def _bootstrap_condition(
    *,
    labels: np.ndarray,
    patient_ids: np.ndarray,
    class_names: tuple[str, ...],
    clean_by_seed: dict[int, np.ndarray],
    filtered_by_seed: dict[int, np.ndarray],
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    if list(clean_by_seed) != list(filtered_by_seed):
        raise ValueError("clean and filtered prediction seeds differ")
    seeds = list(clean_by_seed)
    if not seeds:
        raise ValueError("no prediction seeds supplied")
    point_by_seed = {
        model_seed: _drop_vector(
            _point_drops(labels, clean_by_seed[model_seed], filtered_by_seed[model_seed]),
            class_names,
        )
        for model_seed in seeds
    }

    unique_patients, patient_index = np.unique(patient_ids, return_inverse=True)
    if not len(unique_patients):
        raise ValueError("patient-cluster bootstrap received no patients")
    metric_names = _metric_names(class_names)
    seed_draws = {
        model_seed: np.full((replicates, len(metric_names)), np.nan, dtype=np.float64)
        for model_seed in seeds
    }
    evaluators: dict[int, tuple[list[_WeightedBinaryAUC], list[_WeightedBinaryAUC]]] = {}
    for model_seed in seeds:
        clean_specs = [
            _WeightedBinaryAUC(labels[:, index], clean_by_seed[model_seed][:, index])
            for index in range(labels.shape[1])
        ]
        filtered_specs = [
            _WeightedBinaryAUC(labels[:, index], filtered_by_seed[model_seed][:, index])
            for index in range(labels.shape[1])
        ]
        evaluators[model_seed] = (clean_specs, filtered_specs)

    rng = np.random.default_rng(seed)
    for draw in range(replicates):
        sampled = rng.integers(0, len(unique_patients), size=len(unique_patients))
        patient_weights = np.bincount(sampled, minlength=len(unique_patients))
        record_weights = patient_weights[patient_index]
        for model_seed in seeds:
            clean_specs, filtered_specs = evaluators[model_seed]
            class_drops: list[float] = []
            for clean_auc, filtered_auc in zip(clean_specs, filtered_specs, strict=True):
                clean_value = clean_auc.score(record_weights)
                filtered_value = filtered_auc.score(record_weights)
                if clean_value is None or filtered_value is None:
                    class_drops.append(float("nan"))
                else:
                    class_drops.append(clean_value - filtered_value)
            class_array = np.asarray(class_drops, dtype=np.float64)
            seed_draws[model_seed][draw] = _drop_vector(class_array, class_names)

    seed_results: dict[str, Any] = {}
    for model_seed in seeds:
        points = point_by_seed[model_seed]
        draws = seed_draws[model_seed]
        seed_results[str(model_seed)] = {
            metric: _interval_payload(points[index], draws[:, index])
            for index, metric in enumerate(metric_names)
        }

    model_points = np.mean(np.stack([point_by_seed[value] for value in seeds]), axis=0)
    model_draws = np.nanmean(np.stack([seed_draws[value] for value in seeds]), axis=0)
    model_set = {
        metric: _interval_payload(model_points[index], model_draws[:, index])
        for index, metric in enumerate(metric_names)
    }
    return {
        "bootstrap_seed": seed,
        "replicates_requested": replicates,
        "patient_clusters": int(len(unique_patients)),
        "model_seed_results": seed_results,
        "mean_of_fixed_model_seeds": {
            "interpretation": (
                "Patient-cluster interval for the mean effect across these fixed "
                "checkpoints; it does not estimate variation over model training."
            ),
            "metrics": model_set,
        },
    }


def _save_predictions(
    path: Path,
    *,
    patient_ids: np.ndarray,
    record_ids: np.ndarray,
    labels: np.ndarray,
    predictions: np.ndarray,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        patient_ids=patient_ids,
        record_ids=record_ids,
        labels=labels,
        predictions=predictions,
    )


def _plot_results(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    conditions = payload["conditions"]
    class_names = payload["class_names"]
    figure, axes = plt.subplots(2, 2, figsize=(11, 7), sharey=True)
    for axis, condition in zip(axes.flat, conditions, strict=True):
        metrics = condition["bootstrap"]["mean_of_fixed_model_seeds"]["metrics"]
        points = [metrics[name]["point_drop_pp"] for name in class_names]
        lower = [
            metrics[name]["ci95_pp"][0]
            for name in class_names
        ]
        upper = [
            metrics[name]["ci95_pp"][1]
            for name in class_names
        ]
        y_positions = np.arange(len(class_names))
        for index, class_name in enumerate(class_names):
            color = "#c43c39" if class_name in TARGET_CLASSES else "#276fbf"
            axis.errorbar(
                points[index],
                y_positions[index],
                xerr=[
                    [points[index] - lower[index]],
                    [upper[index] - points[index]],
                ],
                fmt="o",
                color=color,
                capsize=2.5,
                markersize=5,
            )
        axis.axvline(0.0, color="#555555", linewidth=0.9, linestyle="--")
        axis.set_title(f"{condition['hp_cutoff_hz']:g} Hz")
        axis.set_yticks(y_positions, class_names)
        axis.grid(axis="x", alpha=0.2)
        axis.set_xlabel("Clean minus filtered AUROC (pp)")
    figure.suptitle("High-pass filtering: per-class fold-10 AUROC loss")
    figure.text(
        0.5,
        0.01,
        "Points and 95% bars summarize the mean effect across three fixed checkpoints; "
        "bars resample patients, not model training.",
        ha="center",
        fontsize=8,
    )
    figure.tight_layout(rect=(0, 0.04, 1, 0.94))
    figure.savefig(path, dpi=180, bbox_inches="tight")
    if path.suffix.lower() == ".png":
        figure.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "sweep_highpass.yaml")
    parser.add_argument("--ptbxl", type=Path, required=True)
    parser.add_argument("--data-cache", type=Path, required=True)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--recovery-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/highpass_patient_ci")
    parser.add_argument(
        "--summary-output",
        type=Path,
        default=ROOT / "analysis/highpass_patient_bootstrap.json",
    )
    parser.add_argument(
        "--figure-output",
        type=Path,
        default=ROOT / "figures/highpass_patient_ci.png",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--replicates", type=int, default=10_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261211)
    args = parser.parse_args()
    if args.replicates < 1:
        parser.error("--replicates must be positive")

    config, _ = load_config(args.config)
    sampling_rate = int(config.get("data", {}).get("sampling_rate", 500))
    lead = str(config.get("data", {}).get("lead", "II"))
    duration = float(config.get("data", {}).get("duration_seconds", 10.0))
    seeds = [int(value) for value in config.get("seeds", [0])]
    device = _device_for(args.device)

    data = load_ptbxl(
        args.ptbxl,
        lead,
        sampling_rate,
        duration,
        cache_dir=args.data_cache,
        cache_mode="read",
    )
    _, _, test_indices, seed_offsets = _fold_indices(data)
    labels = data.labels[test_indices]
    patient_ids = data.patient_ids[test_indices]
    record_ids = data.record_ids[test_indices]
    expected_record_ids = record_ids.tolist()

    archived_path = args.recovery_root / "summary.json"
    archived = json.loads(archived_path.read_text(encoding="utf-8"))
    archived_ids = archived.get("test_data", {}).get(
        "record_ids", archived.get("data", {}).get("record_ids")
    )
    if archived_ids is not None and archived_ids != expected_record_ids:
        raise ValueError("current fold-10 record order differs from the completed sweep")
    if [int(value) for value in archived["model_seeds"]] != seeds:
        raise ValueError("sweep summary and config use different model seeds")

    expected_cutoffs = [0.05, 0.5, 0.67, 1.0]
    points = expand(config)
    matching: list[tuple[int, dict[str, Any]]] = []
    for cutoff in expected_cutoffs:
        found = [
            (index, point)
            for index, point in enumerate(points, start=1)
            if float(point.get("hp_cutoff_hz", -1.0)) == cutoff
        ]
        if len(found) != 1:
            raise ValueError(f"expected exactly one high-pass condition at {cutoff:g} Hz")
        matching.append(found[0])

    clean_data_mv = data.signals_v[test_indices] * 1_000.0
    clean_models = _load_models(seeds, args.baseline_dir, device, lead, sampling_rate)
    clean_predictions: dict[int, np.ndarray] = {}
    clean_metrics_by_seed: dict[int, dict[str, Any]] = {}
    prediction_root = args.output_dir / "predictions"
    clean_dir = prediction_root / "clean"
    expected_conditions = archived["conditions"]
    if len(expected_conditions) != len(points):
        raise ValueError("archived sweep condition count differs from the config")

    print(
        f"Regenerating fold-10 predictions for {len(test_indices)} records and "
        f"{len(np.unique(patient_ids))} patients on {device}; no training will run.",
        flush=True,
    )
    for model_seed in seeds:
        clean_metrics, predictions = _evaluate(
            clean_models[model_seed],
            clean_data_mv,
            labels,
            batch_size=64,
            device=device,
            return_predictions=True,
        )
        clean_predictions[model_seed] = predictions
        clean_metrics_by_seed[model_seed] = clean_metrics
        _save_predictions(
            clean_dir / f"seed_{model_seed}.npz",
            patient_ids=patient_ids,
            record_ids=record_ids,
            labels=labels,
            predictions=predictions,
        )
        print(
            f"clean seed={model_seed} macro_auroc={clean_metrics['macro_auroc']:.9f}",
            flush=True,
        )

    result: dict[str, Any] = {
        "experiment": "fixed clean-trained PTB-XL models under high-pass filtering",
        "cohort": "PTB-XL 1.0.3 official fold 10",
        "lead": lead,
        "sampling_rate_hz": sampling_rate,
        "records": int(len(test_indices)),
        "patient_clusters": int(len(np.unique(patient_ids))),
        "model_seeds": seeds,
        "drop_direction": "clean AUROC minus filtered AUROC; positive values are losses",
        "bootstrap_method": (
            "paired percentile bootstrap sampling patient clusters with replacement"
        ),
        "replicates": args.replicates,
        "bootstrap_seed": args.bootstrap_seed,
        "per_class_bootstrap_contrasts": (
            "MI and STTC drop minus the mean drop across the other three classes; "
            "positive values mean a larger loss than the other-class average."
        ),
        "limitations": [
            "Intervals are conditional on the official fold-10 patients and fixed checkpoints.",
            "The three model seeds share the same patients and are not independent test sets.",
            "Class-specific intervals are exploratory and are not multiplicity-adjusted.",
            "Filtering is simulated and does not establish hardware or clinical performance.",
        ],
        "class_names": list(CLASSES),
        "conditions": [],
    }

    for condition_offset, (condition_index, point) in enumerate(matching):
        cutoff = float(point["hp_cutoff_hz"])
        condition_dir = args.recovery_root / f"condition_{condition_index:03d}"
        cache_path = condition_dir / "corrupted_signals.npy"
        if not cache_path.is_file():
            raise FileNotFoundError(f"missing completed AFE cache at {cache_path}")
        filtered_data, _ = _load_or_create_corrupted_data(
            data,
            AFEConfig(**point),
            seed_offsets,
            sampling_rate,
            condition_dir,
        )
        filtered_test = filtered_data.signals_v[test_indices] * 1_000.0
        expected_runs = {
            int(run["model_seed"]): run
            for run in expected_conditions[condition_index - 1]["runs"]
        }
        filtered_predictions: dict[int, np.ndarray] = {}
        metric_differences: dict[str, Any] = {}
        for model_seed in seeds:
            metrics, predictions = _evaluate(
                clean_models[model_seed],
                filtered_test,
                labels,
                batch_size=64,
                device=device,
                return_predictions=True,
            )
            archived_run = expected_runs[model_seed]["fixed_clean_model"]
            metric_differences[str(model_seed)] = {
                "clean": _check_metrics(
                    clean_metrics_by_seed[model_seed],
                    expected_runs[model_seed]["clean_reference"],
                    seed=model_seed,
                    cutoff_hz=cutoff,
                ),
                "filtered": _check_metrics(
                    metrics,
                    archived_run["test"],
                    seed=model_seed,
                    cutoff_hz=cutoff,
                ),
            }
            filtered_predictions[model_seed] = predictions
            _save_predictions(
                prediction_root
                / f"condition_{condition_index:03d}"
                / f"seed_{model_seed}.npz",
                patient_ids=patient_ids,
                record_ids=record_ids,
                labels=labels,
                predictions=predictions,
            )
            print(
                f"hp={cutoff:g} seed={model_seed} "
                f"macro_auroc={metrics['macro_auroc']:.9f} archived metrics match",
                flush=True,
            )

        bootstrap = _bootstrap_condition(
            labels=labels,
            patient_ids=patient_ids,
            class_names=CLASSES,
            clean_by_seed=clean_predictions,
            filtered_by_seed=filtered_predictions,
            replicates=args.replicates,
            seed=args.bootstrap_seed + 100 * (condition_offset + 1),
        )
        result["conditions"].append(
            {
                "hp_cutoff_hz": cutoff,
                "archived_metric_absolute_differences": metric_differences,
                "bootstrap": bootstrap,
            }
        )
        print(f"Completed patient bootstrap for {cutoff:g} Hz", flush=True)

    args.summary_output.parent.mkdir(parents=True, exist_ok=True)
    args.summary_output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    _plot_results(result, args.figure_output)
    print(f"Saved aggregate patient intervals to {args.summary_output}", flush=True)
    print(f"Saved figure to {args.figure_output}", flush=True)


if __name__ == "__main__":
    main()
