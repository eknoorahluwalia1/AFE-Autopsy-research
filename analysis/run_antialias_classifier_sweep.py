"""Evaluate alias-filter choices before 500 Hz to 100 Hz PTB-XL decimation."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy import signal as scipy_signal

from afe.filters import apply_sos, design_butter_sos
from data.ptbxl import load_ptbxl
from run import _device_for, _evaluate, _load_models
from train_baseline import _atomic_json_write

ROOT = Path(__file__).resolve().parent


def _resolve(path: str | Path, base: Path = ROOT) -> Path:
    value = Path(path).expanduser()
    return value if value.is_absolute() else (base / value).resolve()


def _read_config(path: Path) -> dict[str, Any]:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return config


def _validate_matched_records(high: Any, low: Any) -> np.ndarray:
    high_indices = np.flatnonzero(high.folds == 10)
    low_indices = np.flatnonzero(low.folds == 10)
    for name in ("record_ids", "patient_ids", "labels"):
        if not np.array_equal(getattr(high, name)[high_indices], getattr(low, name)[low_indices]):
            raise ValueError(f"500 Hz and 100 Hz PTB-XL fold-10 {name} do not match")
    if len(high_indices) != 2158:
        raise ValueError(f"expected 2,158 fold-10 records, found {len(high_indices)}")
    return high_indices


def _save_prediction(
    path: Path,
    model: Any,
    signals_v: np.ndarray,
    data: Any,
    indices: np.ndarray,
    *,
    batch_size: int,
    device: Any,
) -> dict[str, Any]:
    signals_mv = np.asarray(signals_v, dtype=np.float32) * 1_000.0
    targets = data.labels[indices]
    metrics, probabilities = _evaluate(
        model, signals_mv, targets, batch_size, device, return_predictions=True
    )
    np.savez_compressed(
        path,
        patient_ids=data.patient_ids[indices],
        record_ids=data.record_ids[indices],
        labels=targets,
        predictions=probabilities,
    )
    return metrics


def _filter_response(
    cutoff_hz: float | None,
    order: int,
    *,
    analog_fs: int,
    interference_hz: float,
    output_fs: int,
) -> dict[str, float | None]:
    alias_hz = abs(((interference_hz + output_fs / 2) % output_fs) - output_fs / 2)
    if cutoff_hz is None:
        return {
            "alias_frequency_hz": float(alias_hz),
            "attenuation_at_interference_db": 0.0,
            "gain_at_10hz_db": 0.0,
        }
    sos = design_butter_sos(order, cutoff_hz, analog_fs, "lowpass")
    _, response = scipy_signal.sosfreqz(sos, worN=np.asarray([interference_hz, 10.0]), fs=analog_fs)
    attenuation = 20.0 * np.log10(max(float(abs(response[0])), 1e-15))
    passband_gain = 20.0 * np.log10(max(float(abs(response[1])), 1e-15))
    return {
        "alias_frequency_hz": float(alias_hz),
        "attenuation_at_interference_db": float(attenuation),
        "gain_at_10hz_db": float(passband_gain),
    }


def run(
    config_path: Path,
    *,
    data_dir: Path | None = None,
    cache_500hz: Path | None = None,
    cache_100hz: Path | None = None,
    baseline_dir: Path | None = None,
    output_dir: Path | None = None,
    device_name: str | None = None,
) -> Path:
    config_path = config_path.expanduser().resolve()
    config = _read_config(config_path)
    data_config = config["data"]
    source_fs = int(data_config["source_sampling_rate"])
    model_fs = int(data_config["model_sampling_rate"])
    duration = float(data_config.get("duration_seconds", 10.0))
    factor = source_fs // model_fs
    if source_fs % model_fs or factor < 2:
        raise ValueError("source sampling rate must be an integer multiple of model rate")

    data_root = data_dir or _resolve(data_config["root"])
    high_cache = cache_500hz or _resolve(data_config["cache_500hz"])
    low_cache = cache_100hz or _resolve(data_config["cache_100hz"])
    checkpoint_dir = baseline_dir or _resolve(config["baseline_dir"])
    result_root = output_dir or _resolve(config["output_dir"])
    device = _device_for(device_name or str(config.get("device", "cuda")))
    lead = str(data_config.get("lead", "II"))
    seeds = [int(seed) for seed in config.get("seeds", [0, 1, 2])]
    if seeds != [0, 1, 2]:
        raise ValueError(f"expected clean 100 Hz model seeds [0, 1, 2], got {seeds}")

    print(f"Loading {source_fs} Hz PTB-XL data from {data_root}", flush=True)
    high = load_ptbxl(data_root, lead, source_fs, duration, cache_dir=high_cache, cache_mode="read")
    low = load_ptbxl(data_root, lead, model_fs, duration, cache_dir=low_cache, cache_mode="read")
    indices = _validate_matched_records(high, low)
    high_signals = high.signals_v[indices]
    low_indices = np.flatnonzero(low.folds == 10)
    low_signals = low.signals_v[low_indices]
    expected_high_samples = int(source_fs * duration)
    expected_low_samples = int(model_fs * duration)
    if high_signals.shape[1] != expected_high_samples:
        raise ValueError(f"expected {expected_high_samples} samples per 500 Hz record")
    if low_signals.shape[1] != expected_low_samples:
        raise ValueError(f"expected {expected_low_samples} samples per 100 Hz record")

    interference = config["interference"]
    interference_hz = float(interference["frequency_hz"])
    amplitude_peak_v = float(interference["amplitude_peak_uv"]) * 1e-6
    if not 0 < interference_hz < source_fs / 2 or amplitude_peak_v < 0:
        raise ValueError("invalid 60 Hz interference settings")
    time_high = np.arange(expected_high_samples, dtype=np.float64) / source_fs
    time_low = np.arange(expected_low_samples, dtype=np.float64) / model_fs
    high_tone = amplitude_peak_v * np.sin(2 * np.pi * interference_hz * time_high)
    low_tone = amplitude_peak_v * np.sin(2 * np.pi * interference_hz * time_low)

    models = _load_models(seeds, checkpoint_dir, device, lead, model_fs)
    batch_size = int(config.get("batch_size", 32))
    prediction_dir = result_root / "predictions"
    prediction_dir.mkdir(parents=True, exist_ok=True)

    references: dict[str, dict[str, Any]] = {
        "native_100hz": {},
        "native_100hz_plus_60hz_alias": {},
    }
    print(f"Loaded {len(indices)} matched records; device={device}", flush=True)
    for model_seed, model in models.items():
        references["native_100hz"][str(model_seed)] = _save_prediction(
            prediction_dir / f"seed_{model_seed}_reference_native_100hz.npz",
            model,
            low_signals,
            low,
            low_indices,
            batch_size=batch_size,
            device=device,
        )
        references["native_100hz_plus_60hz_alias"][str(model_seed)] = _save_prediction(
            prediction_dir / f"seed_{model_seed}_reference_native_100hz_tone.npz",
            model,
            low_signals + low_tone[None, :],
            low,
            low_indices,
            batch_size=batch_size,
            device=device,
        )
        print(
            f"reference seed={model_seed} "
            f"native_100hz_macro_auroc="
            f"{references['native_100hz'][str(model_seed)]['macro_auroc']:.6f}",
            flush=True,
        )

    conditions: list[dict[str, Any]] = []
    csv_rows: list[dict[str, Any]] = []
    for condition_index, condition in enumerate(config["conditions"], start=1):
        scenario = str(condition["scenario"])
        if scenario not in {"clean", "tone60"}:
            raise ValueError(f"unknown signal scenario {scenario!r}")
        cutoff = condition.get("cutoff_hz")
        cutoff_hz = None if cutoff is None else float(cutoff)
        order = int(condition.get("order", 0))
        if (cutoff_hz is None) != (order == 0):
            raise ValueError("unfiltered conditions require order 0 and no cutoff")
        if cutoff_hz is not None and not 0 < cutoff_hz < model_fs / 2:
            raise ValueError("low-pass cutoff must be below the 100 Hz Nyquist frequency")

        signals = high_signals
        if scenario == "tone60":
            signals = high_signals + high_tone[None, :]
        if cutoff_hz is not None:
            sos = design_butter_sos(order, cutoff_hz, source_fs, "lowpass")
            filtered = apply_sos(sos, signals)
        else:
            filtered = signals
        downsampled = np.ascontiguousarray(filtered[:, ::factor], dtype=np.float32)
        if downsampled.shape != (len(indices), expected_low_samples):
            raise ValueError(f"unexpected 500-to-100 Hz output shape {downsampled.shape}")

        response = _filter_response(
            cutoff_hz,
            order,
            analog_fs=source_fs,
            interference_hz=interference_hz,
            output_fs=model_fs,
        )
        seed_metrics: dict[str, Any] = {}
        for model_seed, model in models.items():
            metrics = _save_prediction(
                prediction_dir / f"seed_{model_seed}_condition_{condition_index:03d}.npz",
                model,
                downsampled,
                high,
                indices,
                batch_size=batch_size,
                device=device,
            )
            seed_metrics[str(model_seed)] = metrics
            csv_rows.append(
                {
                    "condition": condition_index,
                    "name": condition["name"],
                    "scenario": scenario,
                    "model_seed": model_seed,
                    "lowpass_cutoff_hz": cutoff_hz,
                    "lowpass_order": order,
                    "interference_hz": interference_hz if scenario == "tone60" else 0.0,
                    "interference_peak_uv": (
                        float(interference["amplitude_peak_uv"]) if scenario == "tone60" else 0.0
                    ),
                    "attenuation_at_interference_db": (
                        response["attenuation_at_interference_db"] if scenario == "tone60" else None
                    ),
                    "alias_frequency_hz": response["alias_frequency_hz"],
                    "macro_auroc": metrics["macro_auroc"],
                    "macro_f1": metrics["macro_f1"],
                }
            )
            print(
                f"condition={condition_index}/{len(config['conditions'])} "
                f"name={condition['name']} seed={model_seed} "
                f"macro_auroc={metrics['macro_auroc']:.6f}",
                flush=True,
            )
        conditions.append(
            {
                "condition": condition_index,
                "name": str(condition["name"]),
                "scenario": scenario,
                "cutoff_hz": cutoff_hz,
                "order": order,
                "source_sampling_rate": source_fs,
                "model_sampling_rate": model_fs,
                "decimation_factor": factor,
                "interference_hz": interference_hz if scenario == "tone60" else None,
                "interference_amplitude_peak_uv": (
                    float(interference["amplitude_peak_uv"]) if scenario == "tone60" else None
                ),
                "filter_response": response,
                "seed_results": seed_metrics,
            }
        )

    result_root.mkdir(parents=True, exist_ok=True)
    with (result_root / "results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)

    result = {
        "experiment": str(config["name"]),
        "description": (
            "Fixed clean-trained 100 Hz PTB-XL classifiers evaluated on native 100 Hz "
            "records and 500 Hz records filtered before factor-5 decimation."
        ),
        "test_fold": 10,
        "data": {
            "lead": lead,
            "source_sampling_rate": source_fs,
            "model_sampling_rate": model_fs,
            "duration_seconds": duration,
            "records": len(indices),
            "patient_clusters": int(np.unique(high.patient_ids[indices]).size),
            "record_ids": high.record_ids[indices].astype(int).tolist(),
        },
        "model_seeds": seeds,
        "interference": {
            "frequency_hz": interference_hz,
            "amplitude_peak_uv": float(interference["amplitude_peak_uv"]),
            "amplitude_rms_uv": float(interference["amplitude_peak_uv"]) / np.sqrt(2),
            "rationale": str(interference["rationale"]),
        },
        "references": references,
        "conditions": conditions,
        "limitations": (
            "The 60 Hz residual is a synthetic differential tone added to the 500 Hz "
            "waveform. It represents the input-equivalent residual of a 100 mV peak "
            "common-mode tone at 60 dB CMRR; it is not a measured AFE output. "
            "The native 100 Hz records are a comparison reference, not a claim about "
            "the PhysioNet resampling implementation."
        ),
    }
    resolved_config = {
        **config,
        "baseline_checkpoint_dir": str(checkpoint_dir),
        "data_dir": str(data_root),
        "data_cache_500hz": str(high_cache),
        "data_cache_100hz": str(low_cache),
        "results_dir": str(result_root),
        "device_used": str(device),
    }
    (result_root / "config.yaml").write_text(
        yaml.safe_dump(resolved_config, sort_keys=False), encoding="utf-8"
    )
    _atomic_json_write(result, result_root / "summary.json")
    print(f"Saved anti-alias classifier results under {result_root}", flush=True)
    return result_root


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--data-cache-500hz", type=Path)
    parser.add_argument("--data-cache-100hz", type=Path)
    parser.add_argument("--baseline-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    run(
        args.config,
        data_dir=args.data_dir,
        cache_500hz=args.data_cache_500hz,
        cache_100hz=args.data_cache_100hz,
        baseline_dir=args.baseline_dir,
        output_dir=args.output_dir,
        device_name=args.device,
    )


if __name__ == "__main__":
    main()
