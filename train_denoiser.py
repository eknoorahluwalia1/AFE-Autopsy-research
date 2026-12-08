"""Train a paired-signal ECG denoiser and evaluate classification recovery."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

import numpy as np
import yaml

try:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Dataset, TensorDataset
except ImportError as exc:
    raise SystemExit(
        "Denoiser training needs PyTorch. Install requirements.txt and a PyTorch build "
        "that matches your hardware."
    ) from exc

from afe.chain import AFEConfig
from data.ptbxl import CLASSES as PTBXL_CLASSES
from data.ptbxl import PTBXLData, load_ptbxl
from models.denoiser import build_denoiser
from run import ROOT, _delta_vs_clean, _load_models, load_config
from train_baseline import _device_for, _metrics, _seed_everything
from train_recovery import _fold_indices, _load_or_create_corrupted_data


class PairedECGDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Return matched corrupted and clean waveforms in the classifier's mV scale."""

    def __init__(
        self,
        clean_signals_v: np.ndarray,
        corrupted_signals_v: np.ndarray,
        indices: np.ndarray,
    ):
        self.clean_signals_v = clean_signals_v
        self.corrupted_signals_v = corrupted_signals_v
        self.indices = indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> tuple[torch.Tensor, torch.Tensor]:
        index = int(self.indices[item])
        corrupted = np.array(self.corrupted_signals_v[index], dtype=np.float32, copy=True)
        clean = np.array(self.clean_signals_v[index], dtype=np.float32, copy=True)
        return (
            torch.from_numpy(corrupted).unsqueeze(0) * 1_000.0,
            torch.from_numpy(clean).unsqueeze(0) * 1_000.0,
        )


def _atomic_torch_save(value: Any, path: Path) -> None:
    temporary_path = path.with_name(path.name + ".tmp")
    torch.save(value, temporary_path)
    os.replace(temporary_path, path)


def _atomic_json_write(value: Any, path: Path) -> None:
    temporary_path = path.with_name(path.name + ".tmp")
    temporary_path.write_text(
        json.dumps(value, indent=2, allow_nan=False), encoding="utf-8"
    )
    os.replace(temporary_path, path)


def _write_history(path: Path, history: list[dict[str, float]]) -> None:
    if not history:
        return
    temporary_path = path.with_name(path.name + ".tmp")
    with temporary_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    os.replace(temporary_path, path)


def _mean_squared_error(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> float:
    model.eval()
    squared_error = 0.0
    sample_count = 0
    with torch.no_grad():
        for corrupted, clean in loader:
            corrupted = corrupted.to(device, non_blocking=True)
            clean = clean.to(device, non_blocking=True)
            squared_error += float(nn.functional.mse_loss(model(corrupted), clean, reduction="sum"))
            sample_count += clean.numel()
    if sample_count == 0:
        raise ValueError("Cannot compute reconstruction error for an empty split")
    return squared_error / sample_count


def _train_seed(
    clean_signals_v: np.ndarray,
    corrupted_signals_v: np.ndarray,
    train_indices: np.ndarray,
    validation_indices: np.ndarray,
    seed: int,
    training: dict[str, Any],
    architecture: dict[str, int],
    output_dir: Path,
    device: torch.device,
    lead: str,
    sampling_rate: int,
    afe_config: dict[str, Any],
    corruption_signature: str,
) -> dict[str, Any]:
    _seed_everything(seed)
    seed_dir = output_dir / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = seed_dir / "metrics.json"
    best_path = seed_dir / "best.pt"
    latest_path = seed_dir / "latest.pt"
    resume_metadata = {
        "seed": int(seed),
        "lead": lead,
        "sampling_rate": int(sampling_rate),
        "afe_config": afe_config,
        "architecture": architecture,
        "training": dict(training),
        "corruption_signature": corruption_signature,
        "clean_data_shape": list(clean_signals_v.shape),
        "corrupted_data_shape": list(corrupted_signals_v.shape),
    }
    if metrics_path.is_file() and best_path.is_file():
        completed = torch.load(best_path, map_location="cpu", weights_only=False)
        if completed.get("resume_metadata") != resume_metadata:
            raise ValueError(
                f"Completed checkpoint {best_path} was made with different data or settings"
            )
        return json.loads(metrics_path.read_text(encoding="utf-8"))

    batch_size = int(training.get("batch_size", 32))
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        PairedECGDataset(clean_signals_v, corrupted_signals_v, train_indices),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    validation_loader = DataLoader(
        PairedECGDataset(clean_signals_v, corrupted_signals_v, validation_indices),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    model = build_denoiser(**architecture).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training.get("learning_rate", 1e-3)),
        weight_decay=float(training.get("weight_decay", 1e-4)),
    )
    epochs = int(training.get("epochs", 30))
    patience = int(training.get("patience", 5))
    best_loss = math.inf
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0
    start_epoch = 1
    stop_early = False
    history: list[dict[str, float]] = []

    if latest_path.is_file():
        checkpoint = torch.load(latest_path, map_location="cpu", weights_only=False)
        if checkpoint.get("resume_metadata") != resume_metadata:
            raise ValueError(
                f"Progress checkpoint {latest_path} was made with different data or settings"
            )
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        generator.set_state(checkpoint["loader_generator_state"])
        history = checkpoint["history"]
        best_loss = checkpoint["best_validation_mse_mv2"]
        best_epoch = checkpoint["best_epoch"]
        best_state = checkpoint["best_state_dict"]
        epochs_without_improvement = checkpoint["epochs_without_improvement"]
        start_epoch = checkpoint["epoch"] + 1
        stop_early = checkpoint["stop_early"]
        random.setstate(checkpoint["python_rng_state"])
        np.random.set_state(checkpoint["numpy_rng_state"])
        torch.set_rng_state(checkpoint["torch_rng_state"])
        if torch.cuda.is_available() and checkpoint["cuda_rng_state_all"] is not None:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state_all"])
        print(f"Resuming denoiser seed={seed} at epoch {start_epoch}")

    for epoch in range(start_epoch, epochs + 1):
        if stop_early:
            break
        model.train()
        total_squared_error = 0.0
        sample_count = 0
        for corrupted, clean in train_loader:
            corrupted = corrupted.to(device, non_blocking=True)
            clean = clean.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(model(corrupted), clean)
            loss.backward()
            optimizer.step()
            total_squared_error += float(loss.detach()) * clean.numel()
            sample_count += clean.numel()

        validation_loss = _mean_squared_error(model, validation_loader, device)
        history.append(
            {
                "epoch": float(epoch),
                "train_mse_mv2": total_squared_error / max(sample_count, 1),
                "validation_mse_mv2": validation_loss,
                "validation_rmse_mv": math.sqrt(validation_loss),
            }
        )
        print(
            f"denoiser_seed={seed} epoch={epoch}/{epochs} "
            f"train_mse={history[-1]['train_mse_mv2']:.6f} "
            f"val_mse={validation_loss:.6f}"
        )

        if validation_loss < best_loss:
            best_loss = validation_loss
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            stop_early = epochs_without_improvement >= patience

        _atomic_torch_save(
            {
                "resume_metadata": resume_metadata,
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_state_dict": best_state,
                "best_validation_mse_mv2": best_loss,
                "best_epoch": best_epoch,
                "epochs_without_improvement": epochs_without_improvement,
                "history": history,
                "stop_early": stop_early,
                "loader_generator_state": generator.get_state(),
                "python_rng_state": random.getstate(),
                "numpy_rng_state": np.random.get_state(),
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_state_all": (
                    torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
                ),
            },
            latest_path,
        )
        if stop_early:
            break

    if best_state is None:
        raise RuntimeError("Denoiser training did not produce a checkpoint")
    _write_history(seed_dir / "history.csv", history)
    _atomic_torch_save(
        {
            "model_state_dict": best_state,
            "lead": lead,
            "sampling_rate": int(sampling_rate),
            "seed": int(seed),
            "best_epoch": int(best_epoch),
            "architecture": architecture,
            "resume_metadata": resume_metadata,
        },
        best_path,
    )
    result = {
        "seed": int(seed),
        "best_epoch": int(best_epoch),
        "validation_mse_mv2": float(best_loss),
        "validation_rmse_mv": math.sqrt(float(best_loss)),
    }
    _atomic_json_write(result, metrics_path)
    return result


def _load_denoiser(
    seed: int, output_dir: Path, architecture: dict[str, int], device: torch.device
) -> nn.Module:
    checkpoint_path = output_dir / f"seed_{seed}" / "best.pt"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Missing denoiser checkpoint {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if checkpoint.get("architecture") != architecture:
        raise ValueError(f"Denoiser checkpoint {checkpoint_path} has a different architecture")
    model = build_denoiser(**architecture).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def _denoise_signals(
    model: nn.Module,
    signals_v: np.ndarray,
    indices: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    output = np.empty((len(indices), signals_v.shape[1]), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            batch_indices = indices[start : start + batch_size]
            corrupted = np.array(signals_v[batch_indices], dtype=np.float32, copy=True)
            corrupted_mv = torch.from_numpy(corrupted).unsqueeze(1).to(device) * 1_000.0
            output[start : start + len(batch_indices)] = (
                model(corrupted_mv).squeeze(1).cpu().numpy()
            )
    return output


def _classifier_probabilities(
    model: nn.Module,
    signals_mv: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    classifier_inputs = np.asarray(signals_mv, dtype=np.float32)[:, None, :]
    dataset = TensorDataset(torch.from_numpy(classifier_inputs))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    probabilities: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for (signals,) in loader:
            probabilities.append(torch.sigmoid(model(signals.to(device))).cpu().numpy())
    if not probabilities:
        raise ValueError("Cannot evaluate an empty test split")
    return np.concatenate(probabilities)


def _reconstruction_metrics(
    clean_mv: np.ndarray, estimate_mv: np.ndarray
) -> dict[str, float | None]:
    error = np.asarray(estimate_mv, dtype=np.float64) - np.asarray(clean_mv, dtype=np.float64)
    mse = float(np.mean(np.square(error)))
    signal_power = float(np.mean(np.square(clean_mv)))
    snr_db = (
        10.0 * math.log10(signal_power / mse)
        if mse > 0.0 and signal_power > 0.0
        else None
    )
    return {"mse_mv2": mse, "rmse_mv": math.sqrt(mse), "snr_db": snr_db}


def _recovery_fraction(clean: float, corrupted: float, denoised: float) -> float | None:
    gap = clean - corrupted
    if gap <= 0.0:
        return None
    return (denoised - corrupted) / gap


def _mean_std(values: list[float | None]) -> dict[str, float | None]:
    finite_values = [float(value) for value in values if value is not None and math.isfinite(value)]
    return {
        "mean": float(mean(finite_values)) if finite_values else None,
        "std": (
            float(pstdev(finite_values))
            if len(finite_values) > 1
            else 0.0 if finite_values else None
        ),
    }


def _classification_summary(
    runs: list[dict[str, Any]], condition: str
) -> dict[str, dict[str, float | None]]:
    return {
        metric: _mean_std(
            [run["classification"][condition][metric] for run in runs]
        )
        for metric in ("macro_auroc", "macro_f1")
    }


def _write_predictions(
    path: Path,
    data: PTBXLData,
    test_indices: np.ndarray,
    probabilities_by_seed: dict[int, dict[str, np.ndarray]],
) -> None:
    label_fields = [f"true_{name}" for name in PTBXL_CLASSES]
    probability_fields = [
        f"{condition}_{name}"
        for condition in ("clean", "corrupted", "denoised")
        for name in PTBXL_CLASSES
    ]
    fieldnames = ["model_seed", "record_id", *label_fields, *probability_fields]
    temporary_path = path.with_name(path.name + ".tmp")
    with temporary_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for seed, predictions in probabilities_by_seed.items():
            for row_index, data_index in enumerate(test_indices):
                row: dict[str, Any] = {
                    "model_seed": int(seed),
                    "record_id": int(data.record_ids[data_index]),
                }
                row.update(
                    {
                        f"true_{name}": int(data.labels[data_index, class_index])
                        for class_index, name in enumerate(PTBXL_CLASSES)
                    }
                )
                for condition, probabilities in predictions.items():
                    row.update(
                        {
                            f"{condition}_{name}": float(probabilities[row_index, class_index])
                            for class_index, name in enumerate(PTBXL_CLASSES)
                        }
                    )
                writer.writerow(row)
    os.replace(temporary_path, path)


def run(
    config_path: Path,
    data_dir_override: Path | None = None,
    data_cache_override: Path | None = None,
    baseline_dir_override: Path | None = None,
    output_dir_override: Path | None = None,
    corrupted_cache_override: Path | None = None,
    device_override: str | None = None,
    require_corrupted_cache: bool = False,
) -> Path:
    config, base_path = load_config(config_path)
    data_cfg = config.get("data", {})
    training = dict(config.get("training", {}))
    architecture = {
        "channels": int(config.get("denoiser", {}).get("channels", 16)),
        "blocks": int(config.get("denoiser", {}).get("blocks", 5)),
    }
    lead = str(data_cfg.get("lead", "II"))
    sampling_rate = int(data_cfg.get("sampling_rate", 500))
    duration = float(data_cfg.get("duration_seconds", 10.0))
    afe_config = AFEConfig(**config.get("afe", {}))
    if afe_config.analog_fs != sampling_rate or afe_config.fs_out != sampling_rate:
        raise ValueError(
            "The denoiser experiment requires analog_fs and fs_out to match "
            f"the PTB-XL sampling rate ({sampling_rate} Hz)."
        )

    def resolve_path(value: str | Path) -> Path:
        path = Path(value).expanduser()
        return path if path.is_absolute() else ROOT / path

    baseline_dir = resolve_path(
        baseline_dir_override or config.get("baseline_dir", "outputs/baseline_clean")
    )
    data_dir = resolve_path(data_dir_override or data_cfg.get("root", "data/raw/ptbxl"))
    data_cache_value = data_cache_override or config.get("data_cache_dir")
    data_cache = resolve_path(data_cache_value) if data_cache_value else None
    output_dir = resolve_path(
        output_dir_override or config.get("output_dir", "outputs/digital_denoiser_hp1")
    )
    corrupted_cache_dir = resolve_path(
        corrupted_cache_override
        or config.get("corrupted_cache_dir", "outputs/sweep_highpass_retrained/condition_004")
    )
    device = _device_for(device_override or str(config.get("device", "auto")))
    seeds = [int(seed) for seed in config.get("seeds", [0, 1, 2])]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must contain at least one unique model seed")
    if require_corrupted_cache:
        expected_cache_files = (
            corrupted_cache_dir / "corrupted_signals.npy",
            corrupted_cache_dir / "corrupted_data.json",
        )
        missing = [path for path in expected_cache_files if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                "The NRP job requires the existing AFE cache; missing "
                + ", ".join(str(path) for path in missing)
            )

    print(f"Loading PTB-XL: {data_dir}")
    data = load_ptbxl(
        data_dir,
        lead,
        sampling_rate,
        duration,
        cache_dir=data_cache,
        cache_mode="read" if data_cache is not None else None,
    )
    train_indices, validation_indices, test_indices, seed_offsets = _fold_indices(data)
    print(f"Loaded {len(data.signals_v)} labeled records; device={device}")
    corrupted_data, corruption_signature = _load_or_create_corrupted_data(
        data, afe_config, seed_offsets, sampling_rate, corrupted_cache_dir
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    run_config = {
        **config,
        "afe": afe_config.to_dict(),
        "output_dir": str(output_dir),
        "corrupted_cache_dir": str(corrupted_cache_dir),
        "baseline_checkpoint_dir": str(baseline_dir),
        "device_used": str(device),
        "test_fold": 10,
        "selection_metric": "fold-9 paired waveform MSE in mV squared",
        "test_predictions": "test_predictions.csv",
    }
    (output_dir / "config.yaml").write_text(
        yaml.safe_dump(run_config, sort_keys=False), encoding="utf-8"
    )

    seed_results: dict[int, dict[str, Any]] = {}
    probabilities_by_seed: dict[int, dict[str, np.ndarray]] = {}
    clean_test_mv = np.asarray(data.signals_v[test_indices], dtype=np.float32) * 1_000.0
    corrupted_test_mv = (
        np.asarray(corrupted_data.signals_v[test_indices], dtype=np.float32) * 1_000.0
    )
    targets = data.labels[test_indices]
    batch_size = int(training.get("batch_size", 32))
    architecture_signature = architecture

    for seed in seeds:
        seed_training = _train_seed(
            data.signals_v,
            corrupted_data.signals_v,
            train_indices,
            validation_indices,
            seed,
            training,
            architecture_signature,
            output_dir,
            device,
            lead,
            sampling_rate,
            afe_config.to_dict(),
            corruption_signature,
        )
        denoiser = _load_denoiser(seed, output_dir, architecture_signature, device)
        denoised_test_mv = _denoise_signals(
            denoiser,
            corrupted_data.signals_v,
            test_indices,
            batch_size,
            device,
        )
        reconstruction = {
            "corrupted": _reconstruction_metrics(clean_test_mv, corrupted_test_mv),
            "denoised": _reconstruction_metrics(clean_test_mv, denoised_test_mv),
        }
        seed_training["test_reconstruction"] = reconstruction
        _atomic_json_write(
            seed_training, output_dir / f"seed_{seed}" / "metrics.json"
        )
        seed_results[seed] = seed_training
        del denoiser
        if device.type == "cuda":
            torch.cuda.empty_cache()

    clean_models = _load_models(seeds, baseline_dir, device, lead, sampling_rate)
    runs: list[dict[str, Any]] = []
    for seed in seeds:
        model = clean_models[seed]
        denoiser = _load_denoiser(seed, output_dir, architecture_signature, device)
        denoised_test_mv = _denoise_signals(
            denoiser,
            corrupted_data.signals_v,
            test_indices,
            batch_size,
            device,
        )
        del denoiser
        if device.type == "cuda":
            torch.cuda.empty_cache()

        probabilities = {
            "clean": _classifier_probabilities(model, clean_test_mv, batch_size, device),
            "corrupted": _classifier_probabilities(
                model, corrupted_test_mv, batch_size, device
            ),
            "denoised": _classifier_probabilities(
                model, denoised_test_mv, batch_size, device
            ),
        }
        probabilities_by_seed[seed] = probabilities
        classification = {
            condition: _metrics(targets, values)
            for condition, values in probabilities.items()
        }
        recovery = {
            metric: _recovery_fraction(
                classification["clean"][metric],
                classification["corrupted"][metric],
                classification["denoised"][metric],
            )
            for metric in ("macro_auroc", "macro_f1")
        }
        runs.append(
            {
                "seed": seed,
                **seed_results[seed],
                "classification": classification,
                "drop_vs_clean": {
                    "corrupted": _delta_vs_clean(
                        classification["clean"], classification["corrupted"]
                    ),
                    "denoised": _delta_vs_clean(
                        classification["clean"], classification["denoised"]
                    ),
                },
                "recovery_fraction_of_positive_clean_gap": recovery,
            }
        )
        print(
            f"seed={seed} corrupted_auroc={classification['corrupted']['macro_auroc']:.6f} "
            f"denoised_auroc={classification['denoised']['macro_auroc']:.6f} "
            f"recovered_fraction={recovery['macro_auroc']}"
        )

    _write_predictions(
        output_dir / "test_predictions.csv", data, test_indices, probabilities_by_seed
    )
    recovery_auc = [
        run_result["recovery_fraction_of_positive_clean_gap"]["macro_auroc"]
        for run_result in runs
        if run_result["recovery_fraction_of_positive_clean_gap"]["macro_auroc"] is not None
    ]
    denoised_f1 = [run_result["classification"]["denoised"]["macro_f1"] for run_result in runs]
    corrupted_f1 = [run_result["classification"]["corrupted"]["macro_f1"] for run_result in runs]
    mean_auc_recovery = mean(recovery_auc) if recovery_auc else None
    h4_supported = None if mean_auc_recovery is None else mean_auc_recovery >= 0.5
    h4_criterion = (
        "mean paired-seed recovery of at least half of a positive fold-10 "
        "clean-to-corrupted macro-AUROC gap"
    )
    summary = {
        "experiment": str(config.get("name", "digital_denoiser")),
        "design": {
            "primary_metric": "macro AUROC",
            "afe_condition": afe_config.to_dict(),
            "denoiser_training": "paired clean and AFE signals from folds 1-8 only",
            "model_selection": "lowest reconstruction MSE on fold 9",
            "classification_model": "clean-trained ResNet checkpoint with matching seed",
            "test_fold": 10,
            "test_records": len(test_indices),
            "h4_pilot_criterion": h4_criterion,
            "scope_limit": (
                "One lead and one official test fold; seed variation is not uncertainty "
                "over patients or test splits."
            ),
        },
        "base_config": str(base_path) if base_path else None,
        "baseline_checkpoint_dir": str(baseline_dir),
        "results_dir": str(output_dir),
        "data": {
            "lead": lead,
            "sampling_rate": sampling_rate,
            "duration_seconds": duration,
            "labeled_records": len(data.signals_v),
            "train_records": len(train_indices),
            "validation_records": len(validation_indices),
            "test_records": len(test_indices),
            "record_ids_test_order": data.record_ids[test_indices].tolist(),
        },
        "seeds": seeds,
        "runs": runs,
        "summary_across_seeds": {
            condition: _classification_summary(runs, condition)
            for condition in ("clean", "corrupted", "denoised")
        },
        "reconstruction_summary": {
            condition: {
                metric: _mean_std(
                    [
                        run_result["test_reconstruction"][condition][metric]
                        for run_result in runs
                    ]
                )
                for metric in ("mse_mv2", "rmse_mv", "snr_db")
            }
            for condition in ("corrupted", "denoised")
        },
        "recovery_fraction_summary": {
            metric: _mean_std(
                [
                    run_result["recovery_fraction_of_positive_clean_gap"][metric]
                    for run_result in runs
                    if run_result["recovery_fraction_of_positive_clean_gap"][metric]
                    is not None
                ]
            )
            for metric in ("macro_auroc", "macro_f1")
        },
        "h4_pilot_result": {
            "majority_of_auroc_gap_recovered": h4_supported,
            "criterion": h4_criterion,
            "mean_paired_seed_auroc_recovery_fraction": (
                float(mean_auc_recovery) if mean_auc_recovery is not None else None
            ),
            "denoised_macro_f1_mean": float(mean(denoised_f1)),
            "corrupted_macro_f1_mean": float(mean(corrupted_f1)),
        },
        "prediction_file": "test_predictions.csv",
    }
    _atomic_json_write(summary, output_dir / "summary.json")
    print(f"Saved digital-denoiser results under {output_dir}")
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="Experiment YAML, such as digital_denoiser.yaml")
    parser.add_argument("--data-dir", type=Path, help="Override the PTB-XL data directory")
    parser.add_argument("--data-cache", type=Path, help="Read the prepared PTB-XL signal cache")
    parser.add_argument("--baseline-dir", type=Path, help="Clean-baseline checkpoint directory")
    parser.add_argument("--output-dir", type=Path, help="Override the result directory")
    parser.add_argument(
        "--corrupted-cache-dir", type=Path, help="Reuse a prepared AFE corruption cache"
    )
    parser.add_argument("--device", help="Torch device such as cpu, cuda, or auto")
    parser.add_argument(
        "--require-corrupted-cache",
        action="store_true",
        help="Fail when the precomputed AFE cache is absent instead of generating it",
    )
    args = parser.parse_args()
    run(
        args.config,
        args.data_dir,
        args.data_cache,
        args.baseline_dir,
        args.output_dir,
        args.corrupted_cache_dir,
        args.device,
        args.require_corrupted_cache,
    )


if __name__ == "__main__":
    main()
