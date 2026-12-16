"""Compare an analog CMRR upgrade with a post-ADC 60 Hz notch filter."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import scipy
import torch
import yaml
from scipy import signal as scipy_signal

from afe.chain import AFEConfig, run_chain_stages
from analysis.patient_bootstrap import (
    _weighted_macro_auc,
    _WeightedBinaryAUC,
    macro_auc,
)
from data.ptbxl import load_ptbxl
from run import _evaluate, _load_models
from train_baseline import _atomic_json_write, _metrics

ROOT = Path(__file__).resolve().parents[1]
CONTRAST_FIELDS = (
    "seed",
    "comparison",
    "reference",
    "candidate",
    "reference_macro_auroc",
    "candidate_macro_auroc",
    "delta_auroc_pp",
    "ci95_low_pp",
    "ci95_high_pp",
    "valid_bootstrap_replicates",
    "patient_clusters",
    "reference_macro_f1",
    "candidate_macro_f1",
    "delta_macro_f1_pp",
)


def _read_config(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return value


def _resolve(path: str | Path, base: Path = ROOT) -> Path:
    value = Path(path).expanduser()
    return value if value.is_absolute() else (base / value).resolve()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_arrays(arrays: tuple[np.ndarray, ...]) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        contiguous = np.ascontiguousarray(array)
        digest.update(str(contiguous.shape).encode("ascii"))
        digest.update(contiguous.dtype.str.encode("ascii"))
        digest.update(contiguous.view(np.uint8))
    return digest.hexdigest()


def _atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def _notch_sos(
    config: dict[str, Any],
    sampling_rate: int,
    line_frequency_hz: float | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    frequency = float(config["frequency_hz"])
    quality = float(config["quality_factor"])
    if not 0 < frequency < sampling_rate / 2 or quality <= 0:
        raise ValueError(
            "notch frequency must be below Nyquist and quality_factor must be positive"
        )
    b, a = scipy_signal.iirnotch(frequency, quality, fs=sampling_rate)
    sos = scipy_signal.tf2sos(b, a)
    probe_values = [10.0, 40.0, frequency, 100.0]
    if line_frequency_hz is not None:
        probe_values.append(float(line_frequency_hz))
    probe_hz = np.unique(np.asarray(probe_values, dtype=float))
    _, response = scipy_signal.sosfreqz(sos, worN=probe_hz, fs=sampling_rate)
    gains_db = 20.0 * np.log10(np.maximum(np.abs(response), 1e-15))
    response_db = {
        f"{hz:g}_hz_gain_db": float(value)
        for hz, value in zip(probe_hz, gains_db, strict=True)
    }
    return sos, response_db


def _condition_waveforms(
    signals_v: np.ndarray,
    afe_values: dict[str, Any],
    notch: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    config = AFEConfig(**afe_values)
    waveforms = np.empty_like(signals_v, dtype=np.float32)
    clipped = np.empty(len(signals_v), dtype=np.float32)
    for index, ecg_v in enumerate(signals_v):
        result = run_chain_stages(ecg_v, config)
        output_v = result.output
        if notch is not None:
            output_v = scipy_signal.sosfilt(notch, output_v)
        waveforms[index] = output_v.astype(np.float32, copy=False)
        clipped[index] = result.clipped_fraction
        if (index + 1) % 512 == 0:
            print(f"  processed {index + 1}/{len(signals_v)} records", flush=True)
    return waveforms, clipped


def _waveform_diagnostics(
    waveforms_v: np.ndarray,
    control_v: np.ndarray,
    sampling_rate: int,
    line_frequency_hz: float = 60.0,
) -> dict[str, float]:
    delta = waveforms_v.astype(np.float64) - control_v.astype(np.float64)
    n_samples = delta.shape[1]
    time = np.arange(n_samples, dtype=np.float64) / sampling_rate
    phase = 2.0 * np.pi * line_frequency_hz * time
    sin_projection = delta @ np.sin(phase)
    cos_projection = delta @ np.cos(phase)
    line_peak_v = (2.0 / n_samples) * np.hypot(sin_projection, cos_projection)
    rms_v = np.sqrt(np.mean(delta**2, axis=1))
    result = {
        "line_frequency_hz": float(line_frequency_hz),
        "mean_difference_rms_uv": float(np.mean(rms_v) * 1e6),
        "mean_line_frequency_difference_peak_uv": float(np.mean(line_peak_v) * 1e6),
        "median_line_frequency_difference_peak_uv": float(np.median(line_peak_v) * 1e6),
    }
    if np.isclose(line_frequency_hz, 60.0):
        result["mean_60hz_difference_peak_uv"] = result[
            "mean_line_frequency_difference_peak_uv"
        ]
        result["median_60hz_difference_peak_uv"] = result[
            "median_line_frequency_difference_peak_uv"
        ]
    if np.isclose(line_frequency_hz, 50.0):
        result["mean_50hz_difference_peak_uv"] = result[
            "mean_line_frequency_difference_peak_uv"
        ]
        result["median_50hz_difference_peak_uv"] = result[
            "median_line_frequency_difference_peak_uv"
        ]
    return result


def _load_saved_predictions(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as saved:
        required = {"patient_ids", "record_ids", "labels", "predictions"}
        if not required.issubset(saved.files):
            raise ValueError(f"{path} does not contain {sorted(required)}")
        return {key: saved[key] for key in required}


def _paired_bootstrap(
    conditions: dict[str, dict[str, np.ndarray]],
    comparisons: list[dict[str, str]],
    *,
    replicates: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, float]]]:
    first = next(iter(conditions.values()))
    patient_ids = first["patient_ids"]
    labels = first["labels"]
    for name, arrays in conditions.items():
        for key in ("patient_ids", "record_ids", "labels"):
            if not np.array_equal(arrays[key], first[key]):
                raise ValueError(f"{name} predictions disagree on {key}")

    patient_values, patient_index = np.unique(patient_ids, return_inverse=True)
    class_indices = [
        index for index in range(labels.shape[1]) if np.unique(labels[:, index]).size == 2
    ]
    if not class_indices:
        raise ValueError("no label has positive and negative examples in fold 10")

    points = {
        name: macro_auc(labels, arrays["predictions"])
        for name, arrays in conditions.items()
    }
    f1_points = {
        name: float(_metrics(labels, arrays["predictions"])["macro_f1"])
        for name, arrays in conditions.items()
    }
    auc_specs = {
        name: [
            _WeightedBinaryAUC(labels[:, index], arrays["predictions"][:, index])
            for index in class_indices
        ]
        for name, arrays in conditions.items()
    }
    draws = {name: np.empty(replicates, dtype=np.float64) for name in conditions}
    rng = np.random.default_rng(seed)
    valid = 0
    for _ in range(replicates):
        sampled = rng.integers(0, len(patient_values), size=len(patient_values))
        patient_weights = np.bincount(sampled, minlength=len(patient_values))
        record_weights = patient_weights[patient_index]
        try:
            current = {
                name: _weighted_macro_auc(specs, record_weights)
                for name, specs in auc_specs.items()
            }
        except ValueError:
            continue
        for name, value in current.items():
            draws[name][valid] = value
        valid += 1
    if valid == 0:
        raise ValueError("all paired patient-cluster bootstrap draws were invalid")

    rows: list[dict[str, Any]] = []
    for item in comparisons:
        reference = item["reference"]
        candidate = item["candidate"]
        delta = draws[candidate][:valid] - draws[reference][:valid]
        lower, upper = np.percentile(delta, [2.5, 97.5])
        rows.append(
            {
                "comparison": item["name"],
                "reference": reference,
                "candidate": candidate,
                "reference_macro_auroc": points[reference],
                "candidate_macro_auroc": points[candidate],
                "delta_auroc_pp": (points[candidate] - points[reference]) * 100.0,
                "ci95_low_pp": float(lower * 100.0),
                "ci95_high_pp": float(upper * 100.0),
                "valid_bootstrap_replicates": valid,
                "patient_clusters": int(len(patient_values)),
                "reference_macro_f1": f1_points[reference],
                "candidate_macro_f1": f1_points[candidate],
                "delta_macro_f1_pp": (f1_points[candidate] - f1_points[reference]) * 100.0,
            }
        )
    metrics = {
        name: {
            "macro_auroc": float(points[name]),
            "macro_f1": float(f1_points[name]),
        }
        for name in conditions
    }
    return rows, metrics


def run(
    config_path: Path,
    *,
    data_dir: Path | None = None,
    cache_dir: Path | None = None,
    baseline_dir: Path | None = None,
    output_dir: Path | None = None,
    device_name: str = "cpu",
    batch_size: int = 32,
    cpu_threads: int = 2,
    replicates: int | None = None,
    bootstrap_seed: int | None = None,
) -> Path:
    config_path = config_path.expanduser().resolve()
    config = _read_config(config_path)
    data_cfg = config["data"]
    data_root = data_dir or _resolve(data_cfg["root"])
    data_cache = cache_dir or _resolve(data_cfg["cache_dir"])
    model_dir = baseline_dir or _resolve(config["baseline_dir"])
    results_dir = output_dir or _resolve(config["output_dir"])
    prediction_dir = results_dir / "predictions"
    prediction_dir.mkdir(parents=True, exist_ok=True)

    sampling_rate = int(data_cfg["sampling_rate"])
    duration = float(data_cfg.get("duration_seconds", 10.0))
    lead = str(data_cfg.get("lead", "II"))
    seeds = [int(seed) for seed in config["model_seeds"]]
    replicate_count = int(replicates or config["bootstrap"]["replicates"])
    bootstrap_seed_start = int(bootstrap_seed or config["bootstrap"]["seed"])
    if replicate_count < 1 or batch_size < 1 or cpu_threads < 1:
        raise ValueError("replicates, batch_size, and cpu_threads must be positive")
    torch.set_num_threads(cpu_threads)
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("device must be cpu or cuda")

    conditions = config["conditions"]
    names = [str(condition["name"]) for condition in conditions]
    if len(names) != len(set(names)):
        raise ValueError("condition names must be unique")
    condition_names = set(names)
    comparisons = config["comparisons"]
    for item in comparisons:
        if item["reference"] not in condition_names or item["candidate"] not in condition_names:
            raise ValueError(f"comparison {item['name']} refers to an unknown condition")

    data = load_ptbxl(
        data_root,
        lead,
        sampling_rate,
        duration,
        cache_dir=data_cache,
        cache_mode="read",
    )
    test_indices = np.flatnonzero(data.folds == 10)
    if len(test_indices) != 2_158:
        raise ValueError(f"expected 2,158 fold-10 records, found {len(test_indices)}")
    signals_v = np.asarray(data.signals_v[test_indices], dtype=np.float32)
    labels = np.asarray(data.labels[test_indices], dtype=np.float32)
    patient_ids = np.asarray(data.patient_ids[test_indices])
    record_ids = np.asarray(data.record_ids[test_indices])
    data_identity = _sha256_arrays((patient_ids, record_ids, labels))

    models = _load_models(seeds, model_dir, device, lead, sampling_rate)
    base_afe = dict(config["afe_defaults"])
    notch, notch_response = _notch_sos(
        config["digital_notch"],
        sampling_rate,
        line_frequency_hz=float(base_afe.get("mains_hz", 60.0)),
    )
    if base_afe.get("analog_fs") != sampling_rate or base_afe.get("fs_out") != sampling_rate:
        raise ValueError("this comparison requires analog_fs and fs_out to equal the model rate")
    if base_afe.get("adc_bits") != 8:
        raise ValueError("the planned matched comparison fixes the ADC at 8 bits")

    checkpoint_hashes = {
        str(seed): _sha256_file(model_dir / f"seed_{seed}" / "best.pt")
        for seed in seeds
    }
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    run_metadata = {
        "experiment": config["name"],
        "config_sha256": _sha256_file(config_path),
        "runner_sha256": _sha256_file(Path(__file__)),
        "git_commit_at_run": commit,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "torch": torch.__version__,
        "device": str(device),
        "cpu_threads": cpu_threads,
        "batch_size": batch_size,
        "checkpoint_sha256": checkpoint_hashes,
        "data_identity_sha256": data_identity,
        "test_fold": 10,
        "records": int(len(test_indices)),
        "patient_clusters": int(np.unique(patient_ids).size),
        "bootstrap_replicates_requested_per_seed": replicate_count,
        "bootstrap_seed_start": bootstrap_seed_start,
    }
    config_text = config_path.read_text(encoding="utf-8")
    (results_dir / "config.yaml").write_text(config_text, encoding="utf-8")
    _atomic_json_write(run_metadata, results_dir / "run_metadata.json")

    all_predictions: dict[int, dict[str, dict[str, np.ndarray]]] = {seed: {} for seed in seeds}
    waveform_results: dict[str, dict[str, float]] = {}
    notch_results: dict[str, dict[str, Any]] = {}
    control_waveforms: np.ndarray | None = None
    clipping_results: dict[str, float] = {}

    for condition in conditions:
        name = str(condition["name"])
        afe_values = {**base_afe, **condition.get("afe", {})}
        notch_setting = condition.get("digital_notch", False)
        condition_notch: np.ndarray | None = None
        if notch_setting:
            if isinstance(notch_setting, dict):
                notch_config = {**config["digital_notch"], **notch_setting}
            elif notch_setting is True:
                notch_config = config["digital_notch"]
            else:
                raise ValueError(f"{name} digital_notch must be a mapping or true")
            condition_notch, condition_notch_response = _notch_sos(
                notch_config,
                sampling_rate,
                line_frequency_hz=float(afe_values.get("mains_hz", 60.0)),
            )
            notch_results[name] = {
                "frequency_hz": float(notch_config["frequency_hz"]),
                "quality_factor": float(notch_config["quality_factor"]),
                "response_db": condition_notch_response,
            }
        else:
            notch_results[name] = {"enabled": False}
        line_frequency_hz = float(afe_values.get("mains_hz", 60.0))
        waves, clipped = _condition_waveforms(signals_v, afe_values, condition_notch)
        clipping_results[name] = float(np.mean(clipped))
        if name == "clean_8bit_control":
            control_waveforms = waves
            waveform_results[name] = {
                "mean_difference_rms_uv": 0.0,
                "mean_60hz_difference_peak_uv": 0.0,
                "median_60hz_difference_peak_uv": 0.0,
            }
        else:
            if control_waveforms is None:
                raise ValueError("clean_8bit_control must be the first condition")
            waveform_results[name] = _waveform_diagnostics(
                waves,
                control_waveforms,
                sampling_rate,
                line_frequency_hz=line_frequency_hz,
            )

        print(f"Evaluating {name} on {device}", flush=True)
        for seed in seeds:
            output_path = prediction_dir / f"seed_{seed}_{name}.npz"
            if output_path.exists():
                saved = _load_saved_predictions(output_path)
                if (
                    not np.array_equal(saved["patient_ids"], patient_ids)
                    or not np.array_equal(saved["record_ids"], record_ids)
                    or not np.array_equal(saved["labels"], labels)
                ):
                    raise ValueError(f"existing predictions in {output_path} do not match this run")
                prediction = saved
            else:
                metrics, probabilities = _evaluate(
                    models[seed],
                    waves * 1_000.0,
                    labels,
                    batch_size,
                    device,
                    return_predictions=True,
                )
                prediction = {
                    "patient_ids": patient_ids,
                    "record_ids": record_ids,
                    "labels": labels,
                    "predictions": probabilities,
                }
                _atomic_npz(output_path, **prediction)
                _atomic_json_write(
                    metrics,
                    output_path.with_suffix(".metrics.json"),
                )
            all_predictions[seed][name] = prediction
        if name != "clean_8bit_control":
            del waves

    summary_by_seed: dict[str, Any] = {}
    comparison_rows: list[dict[str, Any]] = []
    for seed_index, seed in enumerate(seeds):
        rows, metrics = _paired_bootstrap(
            all_predictions[seed],
            comparisons,
            replicates=replicate_count,
            seed=bootstrap_seed_start + seed_index,
        )
        for row in rows:
            row["seed"] = seed
            comparison_rows.append(row)
        summary_by_seed[str(seed)] = {
            "bootstrap_seed": bootstrap_seed_start + seed_index,
            "valid_bootstrap_replicates": rows[0]["valid_bootstrap_replicates"],
            "patient_clusters": rows[0]["patient_clusters"],
            "conditions": metrics,
            "comparisons": {row["comparison"]: row for row in rows},
        }
    summary = {
        "experiment": config["name"],
        "design": (
            config.get(
                "design",
                "Compare post-ADC digital notch filtering with analog CMRR under matched "
                "simulated common-mode inputs.",
            )
        ),
        "primary_comparison": config["primary_comparison"],
        "metric": "macro AUROC",
        "delta_direction": "candidate minus reference, in percentage points",
        "confidence_interval": config.get(
            "confidence_interval",
            "paired patient-cluster percentile bootstrap, pointwise 95%",
        ),
        "multiple_comparison_adjustment": config.get(
            "multiple_comparison_adjustment",
            "none; only the declared primary comparison is confirmatory",
        ),
        "data": {
            "lead": lead,
            "sampling_rate": sampling_rate,
            "duration_seconds": duration,
            "test_fold": 10,
            "records": int(len(test_indices)),
            "patient_clusters": int(np.unique(patient_ids).size),
            "record_ids": record_ids.tolist(),
            "data_identity_sha256": data_identity,
        },
        "fixed_input_condition": {
            "common_mode_peak_v": float(base_afe["mains_amp_v"]),
            "common_mode_frequency_hz": float(base_afe["mains_hz"]),
            "common_mode_frequency_by_condition_hz": {
                str(condition["name"]): float(
                    {**base_afe, **condition.get("afe", {})}.get("mains_hz", 60.0)
                )
                for condition in conditions
            },
            "z_a_ohm": float(base_afe["z_a_ohm"]),
            "z_b_ohm": float(base_afe["z_b_ohm"]),
            "adc_bits": int(base_afe["adc_bits"]),
            "adc_full_scale_v": float(base_afe["full_scale_v"]),
            "adc_lsb_uv": float(2 * base_afe["full_scale_v"] / 2**base_afe["adc_bits"] * 1e6),
        },
        "digital_notch": {
            "type": "causal second-order IIR notch applied after the ADC",
            "frequency_hz": float(config["digital_notch"]["frequency_hz"]),
            "quality_factor": float(config["digital_notch"]["quality_factor"]),
            "initial_state": str(config["digital_notch"]["initialization"]),
            "response_db": notch_response,
            "by_condition": notch_results,
        },
        "clipped_fraction_by_condition": clipping_results,
        "waveform_difference_from_clean_8bit_control": waveform_results,
        "checkpoint_sha256": checkpoint_hashes,
        "replicates_per_model_seed": replicate_count,
        "seeds": summary_by_seed,
        "limitations": config.get("limitations", [
            (
                "This compares classification under one fixed synthetic mains input; it does not "
                "measure component price, system power, board area, or digital compute energy."
            ),
            (
                "The 60 Hz residual and electrode-divider model are simulated, not measured from "
                "hardware."
            ),
            "All confidence intervals are pointwise; the secondary contrasts are exploratory.",
            (
                "The three model seeds share the same PTB-XL fold-10 patients and are reported "
                "separately."
            ),
            (
                "The digital notch starts from zero state for each isolated record, so its startup "
                "transient is included."
            ),
        ]),
    }
    _atomic_json_write(summary, results_dir / "summary.json")
    with (results_dir / "comparisons.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CONTRAST_FIELDS)
        writer.writeheader()
        writer.writerows(comparison_rows)

    hash_lines = []
    for path in sorted(prediction_dir.glob("*.npz")):
        hash_lines.append(f"{_sha256_file(path)}  predictions/{path.name}")
    (results_dir / "predictions.sha256").write_text("\n".join(hash_lines) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output_dir": str(results_dir),
                "conditions": names,
                "comparison_count": len(comparison_rows),
                "replicates_per_seed": replicate_count,
                "patient_clusters": int(np.unique(patient_ids).size),
            },
            indent=2,
        ),
        flush=True,
    )
    return results_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "sweep_cmrr_digital_notch.yaml")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--baseline-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--replicates", type=int)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    output = run(
        args.config,
        data_dir=args.data_dir,
        cache_dir=args.cache_dir,
        baseline_dir=args.baseline_dir,
        output_dir=args.output_dir,
        device_name=args.device,
        batch_size=args.batch_size,
        cpu_threads=args.cpu_threads,
        replicates=args.replicates,
        bootstrap_seed=args.seed,
    )
    print(f"Wrote results to {output}")


if __name__ == "__main__":
    main()
