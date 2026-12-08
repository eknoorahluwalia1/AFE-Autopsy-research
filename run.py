"""Evaluate clean-trained PTB-XL models on AFE-corrupted test signals."""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
from dataclasses import replace
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, TensorDataset

from afe.chain import AFEConfig, run_chain
from data.ptbxl import CLASSES as PTBXL_CLASSES
from data.ptbxl import load_ptbxl
from models.resnet1d import build_resnet1d
from train_baseline import _atomic_json_write, _device_for, _metrics, _predict

ROOT = Path(__file__).resolve().parent
AFE_FIELDS = set(AFEConfig.__dataclass_fields__)


def _read_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return value


def _base_config_path(config_path: Path, base: str) -> Path:
    candidate = Path(base)
    if candidate.suffix.lower() not in {".yaml", ".yml"}:
        candidate = candidate.with_suffix(".yaml")
    if candidate.is_absolute():
        choices = [candidate]
    else:
        choices = [config_path.parent / candidate, ROOT / candidate]
    for choice in choices:
        if choice.is_file():
            return choice.resolve()
    searched = ", ".join(str(choice) for choice in choices)
    raise FileNotFoundError(f"Could not find base config {base!r}; checked {searched}")


def load_config(config_path: Path) -> tuple[dict[str, Any], Path | None]:
    """Load an experiment config and merge its optional base config."""
    config_path = config_path.expanduser().resolve()
    experiment = _read_yaml(config_path)
    base_name = experiment.get("base")
    base_path = None
    if base_name is None:
        return experiment, base_path
    if not isinstance(base_name, str):
        raise ValueError("The base config must be a path or config name")

    base_path = _base_config_path(config_path, base_name)
    merged = _read_yaml(base_path)
    merged["afe"] = {**merged.get("afe", {}), **experiment.get("afe", {})}
    for key, value in experiment.items():
        if key not in {"base", "afe", "sweep"}:
            merged[key] = value
    merged["sweep"] = experiment.get("sweep", {})
    return merged, base_path


def expand(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Expand afe.* sweep settings over the base AFE config."""
    sweep = cfg.get("sweep", {})
    if not isinstance(sweep, dict):
        raise ValueError("sweep must be a mapping of AFE fields to value lists")

    keys = list(sweep)
    values: list[list[Any]] = []
    for key in keys:
        if not key.startswith("afe."):
            raise ValueError(f"Sweep key {key!r} must start with 'afe.'")
        field_name = key.split(".", 1)[1]
        if field_name not in AFE_FIELDS:
            raise ValueError(f"Unknown AFEConfig field in sweep: {field_name!r}")
        choices = sweep[key]
        if not isinstance(choices, list) or not choices:
            raise ValueError(f"Sweep values for {key!r} must be a non-empty list")
        values.append(choices)

    points = []
    for combination in itertools.product(*values):
        point = dict(cfg.get("afe", {}))
        point.update(
            {
                key.split(".", 1)[1]: value
                for key, value in zip(keys, combination, strict=True)
            }
        )
        unknown = set(point) - AFE_FIELDS
        if unknown:
            raise ValueError(f"Unknown AFEConfig fields: {sorted(unknown)}")
        points.append(point)
    return points or [dict(cfg.get("afe", {}))]


def _load_models(
    seeds: list[int], baseline_dir: Path, device: torch.device, lead: str, sampling_rate: int
) -> dict[int, torch.nn.Module]:
    models: dict[int, torch.nn.Module] = {}
    for seed in seeds:
        checkpoint_path = baseline_dir / f"seed_{seed}" / "best.pt"
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Missing clean-baseline checkpoint {checkpoint_path}. "
                "Run python train_baseline.py first, or pass --baseline-dir."
            )
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
        if tuple(checkpoint.get("classes", ())) != PTBXL_CLASSES:
            raise ValueError(f"Checkpoint {checkpoint_path} has a different class order")
        if checkpoint.get("lead") != lead:
            raise ValueError(
                f"Checkpoint {checkpoint_path} uses lead {checkpoint.get('lead')!r}, "
                f"but the experiment requests {lead!r}"
            )
        if int(checkpoint.get("sampling_rate", -1)) != sampling_rate:
            raise ValueError(f"Checkpoint {checkpoint_path} uses a different sampling rate")

        model = build_resnet1d(in_leads=1, n_classes=len(PTBXL_CLASSES)).to(device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        models[seed] = model
    return models


def _evaluate(
    model: torch.nn.Module,
    signals_mv: np.ndarray,
    targets: np.ndarray,
    batch_size: int,
    device: torch.device,
    *,
    return_predictions: bool = False,
) -> dict[str, Any] | tuple[dict[str, Any], np.ndarray]:
    dataset = TensorDataset(
        torch.from_numpy(np.asarray(signals_mv, dtype=np.float32)[:, None, :]),
        torch.from_numpy(np.asarray(targets, dtype=np.float32)),
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    actual_targets, probabilities = _predict(model, loader, device)
    metrics = _metrics(actual_targets, probabilities)
    return (metrics, probabilities) if return_predictions else metrics


def _delta_vs_clean(clean: dict[str, Any], corrupted: dict[str, Any]) -> dict[str, Any]:
    """Return clean-minus-corrupted differences in percentage points."""
    delta: dict[str, Any] = {}
    for metric in ("macro_auroc", "macro_f1"):
        clean_value = clean[metric]
        corrupted_value = corrupted[metric]
        delta[f"{metric}_drop_pp"] = (
            100.0 * (clean_value - corrupted_value)
            if clean_value is not None and corrupted_value is not None
            else None
        )
    class_drops = {}
    for name in PTBXL_CLASSES:
        clean_value = clean["per_class_auroc"][name]
        corrupted_value = corrupted["per_class_auroc"][name]
        class_drops[name] = (
            100.0 * (clean_value - corrupted_value)
            if clean_value is not None and corrupted_value is not None
            else None
        )
    delta["per_class_auroc_drop_pp"] = class_drops
    return delta


def _summarize_runs(runs: list[dict[str, Any]]) -> dict[str, dict[str, float | None]]:
    summary: dict[str, dict[str, float | None]] = {}
    metric_paths = (
        ("macro_auroc", "test", "macro_auroc"),
        ("macro_f1", "test", "macro_f1"),
        ("macro_auroc_drop_pp", "drop_vs_clean", "macro_auroc_drop_pp"),
        ("macro_f1_drop_pp", "drop_vs_clean", "macro_f1_drop_pp"),
    )
    for label, section, metric in metric_paths:
        values = [run[section][metric] for run in runs if run[section][metric] is not None]
        summary[label] = {
            "mean": float(mean(values)) if values else None,
            "std": float(pstdev(values)) if len(values) > 1 else (0.0 if values else None),
        }
    return summary


def _dataset_identity(data: Any) -> str:
    digest = hashlib.sha256()
    for array in (data.record_ids, data.folds, data.labels):
        contiguous = np.ascontiguousarray(array)
        digest.update(str(contiguous.shape).encode("ascii"))
        digest.update(contiguous.dtype.str.encode("ascii"))
        digest.update(contiguous.view(np.uint8))
    return digest.hexdigest()


def _progress_signature(
    config: dict[str, Any],
    baseline_dir: Path,
    data_dir: Path,
    data_cache: Path | None,
    device: torch.device,
    data_identity: str,
    seeds: list[int],
) -> str:
    checkpoints = {}
    for seed in seeds:
        checkpoint = baseline_dir / f"seed_{seed}" / "best.pt"
        stat = checkpoint.stat()
        checkpoints[str(seed)] = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    identity = {
        "config": config,
        "baseline_dir": str(baseline_dir),
        "checkpoints": checkpoints,
        "data_dir": str(data_dir),
        "data_cache": str(data_cache) if data_cache is not None else None,
        "device": str(device),
        "dataset_identity": data_identity,
        "seeds": seeds,
    }
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _load_completed_conditions(
    progress_path: Path,
    signature: str,
    sweep_points: list[dict[str, Any]],
    seeds: list[int],
) -> list[dict[str, Any]]:
    if not progress_path.is_file():
        return []
    progress = json.loads(progress_path.read_text(encoding="utf-8"))
    if progress.get("signature") != signature:
        raise ValueError(
            f"{progress_path} belongs to different inputs; use a fresh output directory"
        )
    conditions = progress.get("conditions")
    if not isinstance(conditions, list) or len(conditions) > len(sweep_points):
        raise ValueError(f"Invalid completed-condition list in {progress_path}")
    for index, condition in enumerate(conditions):
        expected_afe = AFEConfig(**sweep_points[index]).to_dict()
        completed_seeds = [run.get("model_seed") for run in condition.get("runs", [])]
        if condition.get("afe") != expected_afe or completed_seeds != seeds:
            raise ValueError(f"Invalid completed condition {index + 1} in {progress_path}")
    return conditions


def _write_results_csv(path: Path, conditions: list[dict[str, Any]]) -> None:
    fields = [
        "condition",
        "model_seed",
        "afe_json",
        "clean_macro_auroc",
        "corrupted_macro_auroc",
        "macro_auroc_drop_pp",
        "clean_macro_f1",
        "corrupted_macro_f1",
        "macro_f1_drop_pp",
    ]
    for name in PTBXL_CLASSES:
        fields.extend(
            [f"clean_auroc_{name}", f"corrupted_auroc_{name}", f"auroc_drop_{name}_pp"]
        )

    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for condition_index, condition in enumerate(conditions):
            afe_json = json.dumps(condition["afe"], sort_keys=True)
            for run in condition["runs"]:
                clean = run["clean_reference"]
                corrupted = run["test"]
                row: dict[str, Any] = {
                    "condition": condition_index + 1,
                    "model_seed": run["model_seed"],
                    "afe_json": afe_json,
                    "clean_macro_auroc": clean["macro_auroc"],
                    "corrupted_macro_auroc": corrupted["macro_auroc"],
                    "macro_auroc_drop_pp": run["drop_vs_clean"]["macro_auroc_drop_pp"],
                    "clean_macro_f1": clean["macro_f1"],
                    "corrupted_macro_f1": corrupted["macro_f1"],
                    "macro_f1_drop_pp": run["drop_vs_clean"]["macro_f1_drop_pp"],
                }
                for name in PTBXL_CLASSES:
                    row[f"clean_auroc_{name}"] = clean["per_class_auroc"][name]
                    row[f"corrupted_auroc_{name}"] = corrupted["per_class_auroc"][name]
                    row[f"auroc_drop_{name}_pp"] = run["drop_vs_clean"][
                        "per_class_auroc_drop_pp"
                    ][name]
                writer.writerow(row)


def run(
    config_path: Path,
    baseline_dir_override: Path | None = None,
    data_dir_override: Path | None = None,
    output_dir_override: Path | None = None,
    device_override: str | None = None,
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
        config.get("name", "robustness")
    )
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir

    device = _device_for(device_override or str(config.get("device", "auto")))
    seeds = [int(seed) for seed in config.get("seeds", [0])]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must contain at least one unique baseline model seed")

    print(f"Loading PTB-XL test data: {data_dir}")
    data = load_ptbxl(
        data_dir,
        lead,
        sampling_rate,
        duration,
        cache_dir=data_cache,
        cache_mode="read" if data_cache is not None else None,
    )
    test_indices = np.flatnonzero(data.folds == 10)
    if not len(test_indices):
        raise ValueError("PTB-XL official fold 10 contains no labeled records")
    clean_signals_mv = data.signals_v[test_indices] * 1_000.0
    test_targets = data.labels[test_indices]
    print(f"Loaded {len(test_indices)} labeled fold-10 records; device={device}")

    models = _load_models(seeds, baseline_dir, device, lead, sampling_rate)
    batch_size = int(config.get("training", {}).get("batch_size", 32))
    clean_reference = {
        seed: _evaluate(model, clean_signals_mv, test_targets, batch_size, device)
        for seed, model in models.items()
    }

    prediction_dir = output_dir_override or ROOT / "outputs" / str(config.get("name", "robustness"))
    if not prediction_dir.is_absolute():
        prediction_dir = ROOT / prediction_dir
    prediction_dir = prediction_dir / "predictions"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    for seed, model in models.items():
        dataset = TensorDataset(
            torch.from_numpy(np.asarray(clean_signals_mv, dtype=np.float32)[:, None, :]),
            torch.from_numpy(np.asarray(test_targets, dtype=np.float32)),
        )
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
        _, probabilities = _predict(model, loader, device)
        np.savez_compressed(
            prediction_dir / f"seed_{seed}_condition_000_clean.npz",
            patient_ids=data.patient_ids[test_indices],
            record_ids=data.record_ids[test_indices],
            labels=test_targets,
            predictions=probabilities,
        )

    sweep_points = expand(config)
    output_dir.mkdir(parents=True, exist_ok=True)
    progress_path = output_dir / "progress.json"
    signature = _progress_signature(
        config,
        baseline_dir,
        data_dir,
        data_cache,
        device,
        _dataset_identity(data),
        seeds,
    )
    conditions = _load_completed_conditions(progress_path, signature, sweep_points, seeds)
    if conditions:
        print(f"Resuming after {len(conditions)} of {len(sweep_points)} completed conditions")
    for condition_index in range(len(conditions), len(sweep_points)):
        point = sweep_points[condition_index]
        afe_cfg = AFEConfig(**point)
        if afe_cfg.gain <= 0:
            raise ValueError("AFE gain must be positive for input-referred comparison")
        if afe_cfg.analog_fs != sampling_rate or afe_cfg.fs_out != sampling_rate:
            raise ValueError(
                "This experiment requires analog_fs and fs_out to match the clean model "
                f"({sampling_rate} Hz); train a matching baseline before sweeping sample rate."
            )

        corrupted_rows = []
        for record_index, signal_v in enumerate(data.signals_v[test_indices]):
            record_cfg = replace(afe_cfg, seed=afe_cfg.seed + record_index)
            output_v = run_chain(signal_v, record_cfg)
            if output_v.shape != signal_v.shape:
                raise ValueError(
                    f"AFE output length {len(output_v)} does not match model input "
                    f"length {len(signal_v)}"
                )
            # Refer the ADC output back to the ECG input scale used to train the model.
            corrupted_rows.append(output_v * (1_000.0 / afe_cfg.gain))
        corrupted_signals_mv = np.asarray(corrupted_rows, dtype=np.float32)

        # Preserve patient-aligned probabilities so paired patient-cluster
        # bootstrap intervals can be calculated after the run. Aggregate AUC
        # summaries alone do not contain enough information for a CI.
        runs = []
        for seed, model in models.items():
            metrics, probabilities = _evaluate(
                model,
                corrupted_signals_mv,
                test_targets,
                batch_size,
                device,
                return_predictions=True,
            )
            np.savez_compressed(
                prediction_dir / f"seed_{seed}_condition_{condition_index + 1:03d}.npz",
                patient_ids=data.patient_ids[test_indices],
                record_ids=data.record_ids[test_indices],
                labels=test_targets,
                predictions=probabilities,
            )
            if point.get("hp_cutoff_hz") == 1.0:
                _, fixed_probabilities = _evaluate(
                    model,
                    clean_signals_mv,
                    test_targets,
                    batch_size,
                    device,
                    return_predictions=True,
                )
                np.savez_compressed(
                    prediction_dir
                    / f"seed_{seed}_condition_{condition_index + 1:03d}_fixed.npz",
                    patient_ids=data.patient_ids[test_indices],
                    record_ids=data.record_ids[test_indices],
                    labels=test_targets,
                    predictions=fixed_probabilities,
                )
            drop = _delta_vs_clean(clean_reference[seed], metrics)
            runs.append(
                {
                    "model_seed": seed,
                    "clean_reference": clean_reference[seed],
                    "test": metrics,
                    "drop_vs_clean": drop,
                }
            )
            print(
                f"condition={condition_index + 1}/{len(sweep_points)} seed={seed} "
                f"macro_auroc={metrics['macro_auroc']} "
                f"drop_pp={drop['macro_auroc_drop_pp']}"
            )
        conditions.append(
            {
                "afe": afe_cfg.to_dict(),
                "runs": runs,
                "summary_across_model_seeds": _summarize_runs(runs),
            }
        )
        _atomic_json_write(
            {"signature": signature, "conditions": conditions}, progress_path
        )

    (output_dir / "config.yaml").write_text(
        yaml.safe_dump(
            {
                **config,
                "baseline_checkpoint_dir": str(baseline_dir),
                "data_cache_dir": str(data_cache) if data_cache is not None else None,
                "results_dir": str(output_dir),
                "device_used": str(device),
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    result = {
        "experiment": str(config.get("name", "robustness")),
        "description": "Fixed clean-trained models evaluated on official PTB-XL test fold 10.",
        "base_config": (
            str(base_path.relative_to(ROOT))
            if base_path is not None and base_path.is_relative_to(ROOT)
            else str(base_path) if base_path is not None else None
        ),
        "baseline_checkpoint_dir": str(baseline_dir),
        "data_cache_dir": str(data_cache) if data_cache is not None else None,
        "results_dir": str(output_dir),
        "afe_noise_seed_policy": (
            "base AFE seed plus the zero-based fold-10 row index; "
            "the same corrupted records are evaluated for every model seed"
        ),
        "data": {
            "lead": lead,
            "sampling_rate": sampling_rate,
            "duration_seconds": duration,
            "test_fold": 10,
            "records": len(test_indices),
            "record_ids": data.record_ids[test_indices].tolist(),
        },
        "model_seeds": seeds,
        "clean_reference": {str(seed): metrics for seed, metrics in clean_reference.items()},
        "conditions": conditions,
    }
    _atomic_json_write(result, output_dir / "summary.json")
    _write_results_csv(output_dir / "results.csv", conditions)
    _atomic_json_write(
        {"signature": signature, "conditions": conditions, "complete": True},
        progress_path,
    )
    print(f"Saved corruption-evaluation results under {output_dir}")
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "config", type=Path, help="Experiment YAML, for example sweep_highpass.yaml"
    )
    parser.add_argument("--baseline-dir", type=Path, help="Clean-baseline checkpoint directory")
    parser.add_argument("--data-dir", type=Path, help="Override the PTB-XL data directory")
    parser.add_argument("--output-dir", type=Path, help="Override the result directory")
    parser.add_argument("--device", help="Torch device such as cpu, cuda, or auto")
    parser.add_argument("--data-cache", type=Path, help="Read a prepared PTB-XL signal cache")
    args = parser.parse_args()
    run(
        args.config,
        args.baseline_dir,
        args.data_dir,
        args.output_dir,
        args.device,
        args.data_cache,
    )


if __name__ == "__main__":
    main()
