"""Retrain PTB-XL models on simulated AFE signals and measure recovery."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

import numpy as np
import torch
import yaml

from afe.chain import AFEConfig, run_chain
from data.ptbxl import CLASSES as PTBXL_CLASSES
from data.ptbxl import PTBXLData, load_ptbxl
from run import ROOT, _delta_vs_clean, _evaluate, _load_models, expand, load_config
from train_baseline import _device_for, _predict, _train_seed


def _fold_indices(
    data: PTBXLData,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    train_indices = np.flatnonzero(np.isin(data.folds, np.arange(1, 9)))
    validation_indices = np.flatnonzero(data.folds == 9)
    test_indices = np.flatnonzero(data.folds == 10)
    if min(len(train_indices), len(validation_indices), len(test_indices)) == 0:
        raise ValueError("PTB-XL folds 1-8, 9, and 10 must all contain labeled records")

    # Give fold 10 the same row-based AFE seeds as run.py. The other splits use
    # separate ranges so a simulated noise trace is not reused across folds.
    seed_offsets = np.empty(len(data.folds), dtype=np.int64)
    next_offset = 0
    for indices in (test_indices, validation_indices, train_indices):
        seed_offsets[indices] = np.arange(next_offset, next_offset + len(indices))
        next_offset += len(indices)
    return train_indices, validation_indices, test_indices, seed_offsets


def _corrupt_data(
    data: PTBXLData, afe_cfg: AFEConfig, seed_offsets: np.ndarray, sampling_rate: int
) -> PTBXLData:
    if afe_cfg.gain <= 0:
        raise ValueError("AFE gain must be positive for input-referred comparison")
    if afe_cfg.analog_fs != sampling_rate or afe_cfg.fs_out != sampling_rate:
        raise ValueError(
            "This experiment requires analog_fs and fs_out to match the PTB-XL "
            f"sampling rate ({sampling_rate} Hz)."
        )

    signals_v = np.empty_like(data.signals_v)
    for index, signal_v in enumerate(data.signals_v):
        record_cfg = replace(afe_cfg, seed=afe_cfg.seed + int(seed_offsets[index]))
        output_v = run_chain(signal_v, record_cfg)
        if output_v.shape != signal_v.shape:
            raise ValueError(
                f"AFE output length {len(output_v)} does not match input length "
                f"{len(signal_v)} for record {data.record_ids[index]}"
            )
        # Match the clean model's input scale while retaining other AFE effects.
        signals_v[index] = output_v / afe_cfg.gain

    return PTBXLData(
        signals_v=signals_v,
        labels=data.labels,
        folds=data.folds,
        record_ids=data.record_ids,
        patient_ids=data.patient_ids,
        skipped_unlabeled=data.skipped_unlabeled,
    )


def _load_or_create_corrupted_data(
    data: PTBXLData,
    afe_cfg: AFEConfig,
    seed_offsets: np.ndarray,
    sampling_rate: int,
    condition_dir: Path,
) -> tuple[PTBXLData, str]:
    cache_path = condition_dir / "corrupted_signals.npy"
    metadata_path = condition_dir / "corrupted_data.json"
    identity = hashlib.sha256()
    for array in (data.record_ids, data.folds, data.labels, seed_offsets):
        identity.update(memoryview(np.ascontiguousarray(array)).cast("B"))
    metadata = {
        "format_version": 1,
        "afe_config": afe_cfg.to_dict(),
        "sampling_rate": int(sampling_rate),
        "data_shape": list(data.signals_v.shape),
        "input_identity": identity.hexdigest(),
        "normalization": "divide AFE output by configured gain to match clean input scale",
    }
    cache_signature = hashlib.sha256(
        json.dumps(metadata, sort_keys=True).encode("utf-8")
    ).hexdigest()

    if metadata_path.is_file():
        cached_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if cached_metadata != metadata:
            raise ValueError(
                f"Corruption cache {cache_path} was made with different inputs or settings"
            )
        if not cache_path.is_file():
            raise FileNotFoundError(f"Corruption metadata exists without {cache_path}")
        signals_v = np.load(cache_path, mmap_mode="c")
        if list(signals_v.shape) != metadata["data_shape"] or signals_v.dtype != np.float32:
            raise ValueError(f"Corruption cache {cache_path} has the wrong shape or dtype")
        print(f"Loading cached AFE signals: {cache_path}")
        return (
            PTBXLData(
                signals_v=signals_v,
                labels=data.labels,
                folds=data.folds,
                record_ids=data.record_ids,
                patient_ids=data.patient_ids,
                skipped_unlabeled=data.skipped_unlabeled,
            ),
            cache_signature,
        )

    condition_dir.mkdir(parents=True, exist_ok=True)
    print(f"Generating AFE signals: {cache_path}")
    corrupted = _corrupt_data(data, afe_cfg, seed_offsets, sampling_rate)
    temporary_cache_path = cache_path.with_name(cache_path.name + ".tmp")
    with temporary_cache_path.open("wb") as stream:
        np.save(stream, corrupted.signals_v)
    os.replace(temporary_cache_path, cache_path)
    temporary_metadata_path = metadata_path.with_name(metadata_path.name + ".tmp")
    temporary_metadata_path.write_text(
        json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8"
    )
    os.replace(temporary_metadata_path, metadata_path)
    signals_v = np.load(cache_path, mmap_mode="c")
    return (
        PTBXLData(
            signals_v=signals_v,
            labels=data.labels,
            folds=data.folds,
            record_ids=data.record_ids,
            patient_ids=data.patient_ids,
            skipped_unlabeled=data.skipped_unlabeled,
        ),
        cache_signature,
    )


def _recovery_vs_fixed(
    fixed: dict[str, Any], retrained: dict[str, Any]
) -> dict[str, Any]:
    """Return retrained-minus-fixed gains in percentage points."""
    recovery: dict[str, Any] = {}
    for metric in ("macro_auroc", "macro_f1"):
        fixed_value = fixed[metric]
        retrained_value = retrained[metric]
        recovery[f"{metric}_recovery_pp"] = (
            100.0 * (retrained_value - fixed_value)
            if fixed_value is not None and retrained_value is not None
            else None
        )

    per_class = {}
    for name in PTBXL_CLASSES:
        fixed_value = fixed["per_class_auroc"][name]
        retrained_value = retrained["per_class_auroc"][name]
        per_class[name] = (
            100.0 * (retrained_value - fixed_value)
            if fixed_value is not None and retrained_value is not None
            else None
        )
    recovery["per_class_auroc_recovery_pp"] = per_class
    return recovery


def _mean_std(values: list[float | None]) -> dict[str, float | None]:
    valid = [float(value) for value in values if value is not None]
    return {
        "mean": float(mean(valid)) if valid else None,
        "std": float(pstdev(valid)) if len(valid) > 1 else (0.0 if valid else None),
    }


def _summarize_runs(runs: list[dict[str, Any]]) -> dict[str, dict[str, float | None]]:
    summary: dict[str, dict[str, float | None]] = {}
    for metric in ("macro_auroc", "macro_f1"):
        values = {
            f"clean_{metric}": [run["clean_reference"][metric] for run in runs],
            f"fixed_{metric}": [run["fixed_clean_model"]["test"][metric] for run in runs],
            f"fixed_{metric}_drop_pp": [
                run["fixed_clean_model"]["drop_vs_clean"][f"{metric}_drop_pp"]
                for run in runs
            ],
            f"retrained_{metric}": [run["retrained"]["test"][metric] for run in runs],
            f"retrained_{metric}_drop_pp": [
                run["retrained"]["drop_vs_clean"][f"{metric}_drop_pp"] for run in runs
            ],
            f"{metric}_recovery_pp": [
                run["recovery_vs_fixed"][f"{metric}_recovery_pp"] for run in runs
            ],
        }
        summary.update({name: _mean_std(items) for name, items in values.items()})
    return summary


def _write_results_csv(path: Path, conditions: list[dict[str, Any]]) -> None:
    fields = [
        "condition",
        "model_seed",
        "best_epoch",
        "afe_json",
        "clean_macro_auroc",
        "fixed_macro_auroc",
        "fixed_macro_auroc_drop_pp",
        "retrained_macro_auroc",
        "retrained_macro_auroc_drop_pp",
        "macro_auroc_recovery_pp",
        "clean_macro_f1",
        "fixed_macro_f1",
        "fixed_macro_f1_drop_pp",
        "retrained_macro_f1",
        "retrained_macro_f1_drop_pp",
        "macro_f1_recovery_pp",
    ]
    for name in PTBXL_CLASSES:
        fields.extend(
            [
                f"clean_auroc_{name}",
                f"fixed_auroc_{name}",
                f"fixed_auroc_drop_{name}_pp",
                f"retrained_auroc_{name}",
                f"retrained_auroc_drop_{name}_pp",
                f"auroc_recovery_{name}_pp",
            ]
        )

    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for condition_index, condition in enumerate(conditions, start=1):
            afe_json = json.dumps(condition["afe"], sort_keys=True)
            for run in condition["runs"]:
                fixed = run["fixed_clean_model"]
                retrained = run["retrained"]
                clean = run["clean_reference"]
                row: dict[str, Any] = {
                    "condition": condition_index,
                    "model_seed": run["model_seed"],
                    "best_epoch": retrained["best_epoch"],
                    "afe_json": afe_json,
                }
                for metric in ("macro_auroc", "macro_f1"):
                    row[f"clean_{metric}"] = clean[metric]
                    row[f"fixed_{metric}"] = fixed["test"][metric]
                    row[f"fixed_{metric}_drop_pp"] = fixed["drop_vs_clean"][
                        f"{metric}_drop_pp"
                    ]
                    row[f"retrained_{metric}"] = retrained["test"][metric]
                    row[f"retrained_{metric}_drop_pp"] = retrained["drop_vs_clean"][
                        f"{metric}_drop_pp"
                    ]
                    row[f"{metric}_recovery_pp"] = run["recovery_vs_fixed"][
                        f"{metric}_recovery_pp"
                    ]
                for name in PTBXL_CLASSES:
                    row[f"clean_auroc_{name}"] = clean["per_class_auroc"][name]
                    row[f"fixed_auroc_{name}"] = fixed["test"]["per_class_auroc"][name]
                    row[f"fixed_auroc_drop_{name}_pp"] = fixed["drop_vs_clean"][
                        "per_class_auroc_drop_pp"
                    ][name]
                    row[f"retrained_auroc_{name}"] = retrained["test"][
                        "per_class_auroc"
                    ][name]
                    row[f"retrained_auroc_drop_{name}_pp"] = retrained[
                        "drop_vs_clean"
                    ]["per_class_auroc_drop_pp"][name]
                    row[f"auroc_recovery_{name}_pp"] = run["recovery_vs_fixed"][
                        "per_class_auroc_recovery_pp"
                    ][name]
                writer.writerow(row)


def run(
    config_path: Path,
    baseline_dir_override: Path | None = None,
    data_dir_override: Path | None = None,
    output_dir_override: Path | None = None,
    device_override: str | None = None,
    prepare_data_only: bool = False,
    data_cache_override: Path | None = None,
) -> Path:
    config, base_path = load_config(config_path)
    data_cfg = config.get("data", {})
    lead = str(data_cfg.get("lead", "II"))
    sampling_rate = int(data_cfg.get("sampling_rate", 500))
    duration = float(data_cfg.get("duration_seconds", 10.0))

    baseline_dir = baseline_dir_override or ROOT / "outputs" / "baseline_clean"
    if not baseline_dir.is_absolute():
        baseline_dir = ROOT / baseline_dir
    data_dir = data_dir_override or Path(data_cfg.get("root", "data/raw/ptbxl"))
    if not data_dir.is_absolute():
        data_dir = ROOT / data_dir
    data_cache = data_cache_override
    if data_cache is not None and not data_cache.is_absolute():
        data_cache = ROOT / data_cache
    output_dir = output_dir_override or ROOT / "outputs" / str(
        f"{config.get('name', 'experiment')}_retrained"
    )
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir

    device = _device_for(device_override or str(config.get("device", "auto")))
    seeds = [int(seed) for seed in config.get("seeds", [0])]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must contain at least one unique model seed")

    print(f"Loading PTB-XL: {data_dir}")
    data = load_ptbxl(
        data_dir,
        lead,
        sampling_rate,
        duration,
        cache_dir=data_cache,
        cache_mode="read" if data_cache is not None else None,
    )
    _, _, test_indices, seed_offsets = _fold_indices(data)
    print(f"Loaded {len(data.signals_v)} labeled records; device={device}")

    output_dir.mkdir(parents=True, exist_ok=True)
    if prepare_data_only:
        for condition_index, point in enumerate(expand(config), start=1):
            afe_cfg = AFEConfig(**point)
            condition_dir = output_dir / f"condition_{condition_index:03d}"
            _load_or_create_corrupted_data(
                data, afe_cfg, seed_offsets, sampling_rate, condition_dir
            )
        print(f"Prepared resumable AFE data under {output_dir}")
        return output_dir

    baseline_models = _load_models(seeds, baseline_dir, device, lead, sampling_rate)
    batch_size = int(config.get("training", {}).get("batch_size", 32))
    clean_signals_mv = data.signals_v[test_indices] * 1_000.0
    test_targets = data.labels[test_indices]
    clean_reference = {
        seed: _evaluate(model, clean_signals_mv, test_targets, batch_size, device)
        for seed, model in baseline_models.items()
    }
    clean_prediction_dir = output_dir / "predictions"
    clean_prediction_dir.mkdir(parents=True, exist_ok=True)
    clean_dataset = torch.utils.data.TensorDataset(
        torch.from_numpy(np.asarray(clean_signals_mv, dtype=np.float32)[:, None, :]),
        torch.from_numpy(np.asarray(test_targets, dtype=np.float32)),
    )
    clean_loader = torch.utils.data.DataLoader(
        clean_dataset, batch_size=batch_size, shuffle=False, num_workers=0
    )
    for seed, model in baseline_models.items():
        _, probabilities = _predict(model, clean_loader, device)
        np.savez_compressed(
            clean_prediction_dir / f"seed_{seed}_condition_000_clean.npz",
            patient_ids=data.patient_ids[test_indices],
            record_ids=data.record_ids[test_indices],
            labels=test_targets,
            predictions=probabilities,
        )

    run_config = {
        **config,
        "output_dir": str(output_dir),
        "baseline_checkpoint_dir": str(baseline_dir),
        "device_used": str(device),
        "test_fold": 10,
        "afe_noise_seed_policy": (
            "fold-10 row order first to match run.py; validation and training use "
            "disjoint subsequent seed ranges; all model seeds share the same signals"
        ),
    }
    (output_dir / "config.yaml").write_text(
        yaml.safe_dump(run_config, sort_keys=False), encoding="utf-8"
    )

    conditions = []
    for condition_index, point in enumerate(expand(config), start=1):
        afe_cfg = AFEConfig(**point)
        print(f"Preparing condition {condition_index}: {afe_cfg.to_dict()}")
        condition_dir = output_dir / f"condition_{condition_index:03d}"
        corrupted_data, data_signature = _load_or_create_corrupted_data(
            data, afe_cfg, seed_offsets, sampling_rate, condition_dir
        )
        corrupted_test_mv = corrupted_data.signals_v[test_indices] * 1_000.0
        condition_dir.mkdir(parents=True, exist_ok=True)
        (condition_dir / "afe_config.yaml").write_text(
            yaml.safe_dump(afe_cfg.to_dict(), sort_keys=False), encoding="utf-8"
        )

        runs = []
        for seed in seeds:
            fixed_metrics, fixed_probabilities = _evaluate(
                baseline_models[seed],
                corrupted_test_mv,
                test_targets,
                batch_size,
                device,
                return_predictions=True,
            )
            prediction_dir = condition_dir / "predictions"
            prediction_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                prediction_dir / f"seed_{seed}_fixed.npz",
                patient_ids=data.patient_ids[test_indices],
                record_ids=data.record_ids[test_indices],
                labels=test_targets,
                predictions=fixed_probabilities,
            )
            trained = _train_seed(
                corrupted_data,
                seed,
                config.get("training", {}),
                condition_dir,
                device,
                lead,
                sampling_rate,
                data_signature,
            )
            retrained_probabilities = np.asarray(
                trained.pop("test_predictions"), dtype=np.float32
            )
            np.savez_compressed(
                prediction_dir / f"seed_{seed}_retrained.npz",
                patient_ids=data.patient_ids[test_indices],
                record_ids=data.record_ids[test_indices],
                labels=test_targets,
                predictions=retrained_probabilities,
            )
            fixed_comparison = {
                "test": fixed_metrics,
                "drop_vs_clean": _delta_vs_clean(clean_reference[seed], fixed_metrics),
            }
            trained_comparison = {
                **trained,
                "drop_vs_clean": _delta_vs_clean(clean_reference[seed], trained["test"]),
            }
            recovery = _recovery_vs_fixed(fixed_metrics, trained["test"])
            runs.append(
                {
                    "model_seed": seed,
                    "clean_reference": clean_reference[seed],
                    "fixed_clean_model": fixed_comparison,
                    "retrained": trained_comparison,
                    "recovery_vs_fixed": recovery,
                }
            )
            print(
                f"condition={condition_index} seed={seed} "
                f"fixed_auroc={fixed_metrics['macro_auroc']} "
                f"retrained_auroc={trained['test']['macro_auroc']} "
                f"recovery_pp={recovery['macro_auroc_recovery_pp']}"
            )

        conditions.append(
            {
                "afe": afe_cfg.to_dict(),
                "runs": runs,
                "summary_across_model_seeds": _summarize_runs(runs),
            }
        )
        (condition_dir / "summary.json").write_text(
            json.dumps(conditions[-1], indent=2, allow_nan=False), encoding="utf-8"
        )

    result = {
        "experiment": str(config.get("name", "training_recovery")),
        "description": (
            "Clean-trained and AFE-retrained models evaluated on the same "
            "official PTB-XL test-fold corruption."
        ),
        "base_config": (
            str(base_path.relative_to(ROOT))
            if base_path is not None and base_path.is_relative_to(ROOT)
            else str(base_path) if base_path is not None else None
        ),
        "baseline_checkpoint_dir": str(baseline_dir),
        "results_dir": str(output_dir),
        "test_data": {
            "lead": lead,
            "sampling_rate": sampling_rate,
            "duration_seconds": duration,
            "fold": 10,
            "records": len(test_indices),
            "record_ids": data.record_ids[test_indices].tolist(),
            "patient_ids": data.patient_ids[test_indices].tolist(),
        },
        "afe_noise_seed_policy": run_config["afe_noise_seed_policy"],
        "model_seeds": seeds,
        "conditions": conditions,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False), encoding="utf-8"
    )
    _write_results_csv(output_dir / "results.csv", conditions)
    print(f"Saved training-recovery results under {output_dir}")
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="Experiment YAML, such as sweep_highpass.yaml")
    parser.add_argument("--baseline-dir", type=Path, help="Clean-baseline checkpoint directory")
    parser.add_argument("--data-dir", type=Path, help="Override the PTB-XL data directory")
    parser.add_argument(
        "--data-cache", type=Path, help="Read cached PTB-XL signals prepared on a CPU job"
    )
    parser.add_argument("--output-dir", type=Path, help="Override the result directory")
    parser.add_argument("--device", help="Torch device such as cpu, cuda, or auto")
    parser.add_argument(
        "--prepare-data-only",
        action="store_true",
        help="Generate resumable AFE-corrupted signal caches without training models",
    )
    args = parser.parse_args()
    run(
        args.config,
        args.baseline_dir,
        args.data_dir,
        args.output_dir,
        args.device,
        args.prepare_data_only,
        args.data_cache,
    )


if __name__ == "__main__":
    main()
