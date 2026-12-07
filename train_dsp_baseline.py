"""Train the Pan-Tompkins-style DSP baseline on official PTB-XL folds."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from statistics import mean
from typing import Any

import joblib
import numpy as np
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data.ptbxl import CLASSES as PTBXL_CLASSES
from data.ptbxl import PTBXLData, load_ptbxl
from models.dsp_baseline import feature_names, handcrafted_features

ROOT = Path(__file__).resolve().parent
FEATURE_CACHE_VERSION = 1
FEATURE_PROGRESS_EVERY = 128


def _read_config(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return value


def _hash_dataset(data: PTBXLData) -> str:
    digest = hashlib.sha256()
    for array in (data.record_ids, data.folds, data.labels):
        digest.update(memoryview(np.ascontiguousarray(array)).cast("B"))
    return digest.hexdigest()


def _atomic_json_write(value: dict[str, Any], path: Path) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, allow_nan=False), encoding="utf-8"
    )
    os.replace(temporary, path)


def _write_progress(path: Path, manifest: dict[str, Any], next_index: int) -> None:
    _atomic_json_write(
        {"manifest": manifest, "next_index": int(next_index)}, path
    )


def _check_feature_array(
    path: Path, shape: tuple[int, int], *, mmap_mode: str
) -> np.ndarray:
    values = np.load(path, mmap_mode=mmap_mode)
    if values.shape != shape or values.dtype != np.float32:
        raise ValueError(f"DSP feature cache {path} has the wrong shape or dtype")
    return values


def _load_or_create_features(
    data: PTBXLData,
    sampling_rate: int,
    detector: dict[str, Any],
    feature_config: dict[str, Any],
    cache_dir: Path,
) -> tuple[np.ndarray, list[str]]:
    morphology_points = int(feature_config.get("morphology_points", 61))
    names = feature_names(morphology_points)
    manifest = {
        "format_version": FEATURE_CACHE_VERSION,
        "data_signature": _hash_dataset(data),
        "sampling_rate": int(sampling_rate),
        "signal_shape": list(data.signals_v.shape),
        "feature_names": names,
        "detector": detector,
        "feature_config": feature_config,
    }
    expected_shape = (len(data.signals_v), len(names))
    cache_dir.mkdir(parents=True, exist_ok=True)
    features_path = cache_dir / "features.npy"
    partial_path = cache_dir / "features.partial.npy"
    manifest_path = cache_dir / "manifest.json"
    progress_path = cache_dir / "progress.json"

    if manifest_path.is_file():
        saved = json.loads(manifest_path.read_text(encoding="utf-8"))
        if saved != manifest:
            raise ValueError(
                f"DSP feature cache {cache_dir} belongs to different data or settings; "
                "preserve it and choose a new output directory."
            )
        return _check_feature_array(features_path, expected_shape, mmap_mode="r"), names

    if features_path.is_file():
        if progress_path.is_file():
            progress = json.loads(progress_path.read_text(encoding="utf-8"))
            if (
                progress.get("manifest") == manifest
                and progress.get("next_index") == len(data.signals_v)
            ):
                features = _check_feature_array(features_path, expected_shape, mmap_mode="r")
                _atomic_json_write(manifest, manifest_path)
                return features, names
        raise FileExistsError(
            f"Unverified DSP feature file exists at {features_path}; preserve it and "
            "choose a new output directory."
        )

    if progress_path.is_file():
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        if progress.get("manifest") != manifest:
            raise ValueError(
                f"Partial DSP feature cache {cache_dir} belongs to different inputs; "
                "preserve it and choose a new output directory."
            )
        if not partial_path.is_file():
            raise FileNotFoundError(
                f"DSP feature progress exists without {partial_path}; preserve the "
                "directory and investigate."
            )
        start_index = int(progress.get("next_index", -1))
        if not 0 <= start_index <= len(data.signals_v):
            raise ValueError(f"Invalid DSP feature cache progress index {start_index}")
        features = np.load(partial_path, mmap_mode="r+")
        if features.shape != expected_shape or features.dtype != np.float32:
            raise ValueError(
                f"Partial DSP feature cache {partial_path} has the wrong shape or dtype"
            )
    else:
        if partial_path.exists():
            raise FileExistsError(
                f"Unverified partial DSP feature file exists at {partial_path}; preserve it "
                "and investigate."
            )
        start_index = 0
        features = np.lib.format.open_memmap(
            partial_path,
            mode="w+",
            dtype=np.float32,
            shape=expected_shape,
        )
        _write_progress(progress_path, manifest, 0)

    detector_options = {
        "low_hz": float(detector.get("low_hz", 5.0)),
        "high_hz": float(detector.get("high_hz", 18.0)),
        "integration_window_ms": float(detector.get("integration_window_ms", 150.0)),
        "refractory_period_ms": float(detector.get("refractory_period_ms", 200.0)),
    }
    feature_options = {
        "pre_seconds": float(feature_config.get("pre_seconds", 0.2)),
        "post_seconds": float(feature_config.get("post_seconds", 0.4)),
        "morphology_points": morphology_points,
    }

    for index in range(start_index, len(data.signals_v)):
        features[index] = handcrafted_features(
            data.signals_v[index], sampling_rate, **detector_options, **feature_options
        )
        next_index = index + 1
        if next_index % FEATURE_PROGRESS_EVERY == 0 or next_index == len(data.signals_v):
            features.flush()
            _write_progress(progress_path, manifest, next_index)
            if next_index % 1024 == 0 or next_index == len(data.signals_v):
                print(f"Extracted DSP features for {next_index}/{len(data.signals_v)} records")

    features.flush()
    _write_progress(progress_path, manifest, len(data.signals_v))
    del features
    os.replace(partial_path, features_path)
    _atomic_json_write(manifest, manifest_path)
    return _check_feature_array(features_path, expected_shape, mmap_mode="r"), names


def _metrics(targets: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict[str, Any]:
    per_class: dict[str, float | None] = {}
    for index, name in enumerate(PTBXL_CLASSES):
        if np.unique(targets[:, index]).size < 2:
            per_class[name] = None
        else:
            per_class[name] = float(roc_auc_score(targets[:, index], probabilities[:, index]))
    valid_scores = [score for score in per_class.values() if score is not None]
    return {
        "macro_auroc": float(mean(valid_scores)) if valid_scores else None,
        "macro_f1": float(
            f1_score(
                targets,
                probabilities >= threshold,
                average="macro",
                zero_division=0,
            )
        ),
        "per_class_auroc": per_class,
    }


def _write_test_predictions(
    path: Path,
    record_ids: np.ndarray,
    targets: np.ndarray,
    probabilities: np.ndarray,
) -> None:
    fields = ["record_id"]
    fields.extend(f"target_{name}" for name in PTBXL_CLASSES)
    fields.extend(f"probability_{name}" for name in PTBXL_CLASSES)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for record_id, target, probability in zip(
            record_ids, targets, probabilities, strict=True
        ):
            row: dict[str, Any] = {"record_id": int(record_id)}
            row.update(
                {f"target_{name}": int(target[index]) for index, name in enumerate(PTBXL_CLASSES)}
            )
            row.update(
                {
                    f"probability_{name}": float(probability[index])
                    for index, name in enumerate(PTBXL_CLASSES)
                }
            )
            writer.writerow(row)


def run(
    config_path: Path,
    data_dir_override: Path | None,
    output_override: Path | None,
    data_cache_override: Path | None = None,
) -> Path:
    config_path = config_path.expanduser().resolve()
    config = _read_config(config_path)
    data_config = config.get("data", {})
    data_dir = data_dir_override or Path(data_config.get("root", "data/raw/ptbxl"))
    if not data_dir.is_absolute():
        data_dir = Path.cwd() / data_dir
    output_dir = output_override or Path(config.get("output_dir", "outputs/dsp_baseline"))
    if not output_dir.is_absolute():
        output_dir = Path.cwd() / output_dir
    data_cache = data_cache_override
    if data_cache is not None and not data_cache.is_absolute():
        data_cache = Path.cwd() / data_cache

    sampling_rate = int(data_config.get("sampling_rate", 500))
    lead = str(data_config.get("lead", "II"))
    duration = float(data_config.get("duration_seconds", 10))
    print(f"Loading PTB-XL: {data_dir} ({sampling_rate} Hz, lead {lead})")
    data = load_ptbxl(
        data_dir,
        lead,
        sampling_rate,
        duration,
        cache_dir=data_cache,
        cache_mode="read" if data_cache is not None else None,
    )
    train_indices = np.flatnonzero(np.isin(data.folds, np.arange(1, 9)))
    validation_indices = np.flatnonzero(data.folds == 9)
    test_indices = np.flatnonzero(data.folds == 10)
    if min(len(train_indices), len(validation_indices), len(test_indices)) == 0:
        raise ValueError("PTB-XL folds 1-8, 9, and 10 must all contain labeled records")

    detector = config.get("detector", {})
    feature_config = config.get("features", {})
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )
    feature_matrix, names = _load_or_create_features(
        data,
        sampling_rate,
        detector,
        feature_config,
        output_dir / "feature_cache",
    )

    train_targets = data.labels[train_indices]
    validation_targets = data.labels[validation_indices]
    test_targets = data.labels[test_indices]
    classifier_config = config.get("classifier", {})
    c_values = [float(value) for value in classifier_config.get("c_values", [0.1, 1.0, 10.0])]
    if not c_values or any(not np.isfinite(value) or value <= 0 for value in c_values):
        raise ValueError("classifier.c_values must contain positive finite values")
    threshold = float(classifier_config.get("threshold", 0.5))
    if not 0 <= threshold <= 1:
        raise ValueError("classifier.threshold must be between 0 and 1")
    max_iter = int(classifier_config.get("max_iter", 2000))
    class_weight = classifier_config.get("class_weight", "balanced")
    if class_weight not in (None, "balanced"):
        raise ValueError("classifier.class_weight must be null or 'balanced'")

    train_features = np.asarray(feature_matrix[train_indices], dtype=np.float32)
    validation_features = np.asarray(feature_matrix[validation_indices], dtype=np.float32)
    test_features = np.asarray(feature_matrix[test_indices], dtype=np.float32)
    best_score = -np.inf
    best_c: float | None = None
    best_model: Pipeline | None = None
    best_validation_metrics: dict[str, Any] | None = None

    print(
        f"Fitting DSP classifier on {len(train_indices)} records; "
        f"selecting C on {len(validation_indices)} validation records."
    )
    for c_value in sorted(set(c_values)):
        model = Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "classifier",
                    OneVsRestClassifier(
                        LogisticRegression(
                            C=c_value,
                            class_weight=class_weight,
                            max_iter=max_iter,
                            solver="lbfgs",
                        )
                    ),
                ),
            ]
        )
        model.fit(train_features, train_targets)
        validation_probabilities = np.asarray(
            model.predict_proba(validation_features), dtype=np.float64
        )
        validation_metrics = _metrics(validation_targets, validation_probabilities, threshold)
        score = validation_metrics["macro_auroc"]
        if score is None:
            raise ValueError("Validation folds do not contain enough labels to select a model")
        print(
            f"C={c_value:g} validation macro AUROC={score:.6f} "
            f"macro F1={validation_metrics['macro_f1']:.6f}"
        )
        if score > best_score:
            best_score = score
            best_c = c_value
            best_model = model
            best_validation_metrics = validation_metrics

    if best_model is None or best_c is None or best_validation_metrics is None:
        raise RuntimeError("No DSP classifier candidate was fitted")

    test_probabilities = np.asarray(best_model.predict_proba(test_features), dtype=np.float64)
    test_metrics = _metrics(test_targets, test_probabilities, threshold)
    joblib.dump(
        {
            "pipeline": best_model,
            "classes": PTBXL_CLASSES,
            "feature_names": names,
            "selected_c": best_c,
            "threshold": threshold,
            "detector": detector,
            "features": feature_config,
        },
        output_dir / "model.joblib",
        compress=3,
    )
    _write_test_predictions(
        output_dir / "test_predictions.csv",
        data.record_ids[test_indices],
        test_targets,
        test_probabilities,
    )
    result = {
        "experiment": "dsp_baseline",
        "data": {
            "lead": lead,
            "sampling_rate": sampling_rate,
            "duration_seconds": duration,
            "records": len(data.signals_v),
            "train_records": len(train_indices),
            "validation_records": len(validation_indices),
            "test_records": len(test_indices),
            "test_fold": 10,
            "record_ids": data.record_ids[test_indices].tolist(),
        },
        "feature_count": len(names),
        "feature_names": names,
        "detector": detector,
        "features": feature_config,
        "classifier": {
            "type": "one-vs-rest logistic regression",
            "class_weight": class_weight,
            "c_values": sorted(set(c_values)),
            "selected_c": best_c,
            "threshold": threshold,
            "validation_selection_metric": "macro_auroc",
            "max_iter": max_iter,
        },
        "validation": best_validation_metrics,
        "test": test_metrics,
        "uncertainty_note": (
            "This is one deterministic DSP model on official fold 10; "
            "there is no across-seed or across-test-split uncertainty estimate."
        ),
    }
    _atomic_json_write(result, output_dir / "summary.json")
    print(
        f"Fold-10 test macro AUROC={test_metrics['macro_auroc']:.6f} "
        f"macro F1={test_metrics['macro_f1']:.6f} (C={best_c:g})"
    )
    print(f"Saved DSP baseline artifacts under {output_dir}")
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "config",
        nargs="?",
        type=Path,
        default=ROOT / "dsp_baseline.yaml",
    )
    parser.add_argument("--data-dir", type=Path, help="Override the PTB-XL dataset directory")
    parser.add_argument("--data-cache", type=Path, help="Read cached PTB-XL signals")
    parser.add_argument("--output-dir", type=Path, help="Override the artifact directory")
    args = parser.parse_args()
    run(args.config, args.data_dir, args.output_dir, args.data_cache)


if __name__ == "__main__":
    main()
