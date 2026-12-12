"""Evaluate fixed PTB-XL classifiers under matched-SNR recorded noise."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import wfdb
from scipy.signal import resample_poly

from data.ptbxl import load_ptbxl
from run import _delta_vs_clean, _evaluate, _load_models, _summarize_runs
from train_baseline import _atomic_json_write, _device_for

FS = 500
LEAD = "II"
SEEDS = [0, 1, 2]
SOURCES = ("bw", "em", "ma", "white", "mains")
RECORDED_SOURCES = frozenset(("bw", "em", "ma"))


def recorded_windows(root: Path, name: str, target_samples: int) -> np.ndarray:
    # NSTDB headers specify zero gain. Keep the recordings in ADC counts.
    record = wfdb.rdrecord(str(root / name), physical=False)
    if record.fs != 360 or record.n_sig != 2 or np.any(record.d_signal == -2048):
        raise ValueError(f"Unexpected channel format or missing samples in {name}")
    native_samples = target_samples * 18 // 25
    n_windows = record.sig_len // native_samples
    windows = record.d_signal[: n_windows * native_samples].T.reshape(-1, native_samples)
    return resample_poly(windows.astype(np.float32), 25, 18, axis=-1, padtype="line")


def match_pooled_snr(
    clean: np.ndarray, noise: np.ndarray, target_db: float
) -> tuple[np.ndarray, float]:
    centered_noise = noise - noise.mean(axis=1, keepdims=True)
    clean_power = np.var(clean, axis=1, dtype=np.float64).mean()
    noise_power = np.mean(centered_noise**2, dtype=np.float64)
    if not np.isfinite(clean_power * noise_power) or min(clean_power, noise_power) <= 0:
        raise ValueError("Clean and noise waveforms must have finite, positive pooled AC power")
    scaled_noise = centered_noise * (np.sqrt(clean_power / noise_power) * 10 ** (-target_db / 20))
    actual_power = np.mean(scaled_noise**2, dtype=np.float64)
    achieved_db = float(10 * np.log10(clean_power / actual_power))
    return (clean + scaled_noise).astype(np.float32), achieved_db


def evaluate(args: argparse.Namespace) -> dict:
    device = _device_for(args.device)
    models = _load_models(SEEDS, args.baseline_dir, device, LEAD, FS)
    data = load_ptbxl(
        args.ptbxl,
        LEAD,
        FS,
        10.0,
        cache_dir=args.data_cache,
        cache_mode="read" if args.data_cache is not None else None,
    )
    test = data.folds == 10
    clean = data.signals_v[test] * 1_000.0
    targets = data.labels[test]
    print(f"Evaluating {len(clean)} labeled fold-10 records on {device}", flush=True)
    args.predictions.mkdir(parents=True, exist_ok=True)

    clean_metrics = {}

    def score(name: str, signals: np.ndarray) -> dict:
        rows = []
        for seed, model in models.items():
            metrics, probabilities = _evaluate(
                model,
                signals,
                targets,
                args.batch_size,
                device,
                return_predictions=True,
            )
            if name == "clean":
                clean_metrics[seed] = metrics
            np.savez_compressed(
                args.predictions / f"seed_{seed}_{name}.npz",
                labels=targets,
                predictions=probabilities,
                record_ids=data.record_ids[test],
                patient_ids=data.patient_ids[test],
            )
            rows.append(
                {
                    "seed": seed,
                    "test": metrics,
                    "drop_vs_clean": _delta_vs_clean(clean_metrics[seed], metrics),
                }
            )
        return {"runs": rows, "summary": _summarize_runs(rows)}

    conditions = {"clean": score("clean", clean)}
    rng = np.random.default_rng(args.noise_seed)
    n_records, n_samples = clean.shape
    # Keep one assignment across every recorded source and SNR in this run.
    assignments = None
    n_windows = None
    assignment_hash = None
    hashes = {}
    for name in args.sources:
        if name in RECORDED_SOURCES:
            for ext in ("hea", "dat"):
                path = args.nstdb / f"{name}.{ext}"
                hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            windows = recorded_windows(args.nstdb, name, n_samples)
            if assignments is None:
                n_windows = len(windows)
                assignments = np.concatenate(
                    [
                        rng.permutation(n_windows)
                        for _ in range((n_records + n_windows - 1) // n_windows)
                    ]
                )[:n_records]
                assignment_hash = hashlib.sha256(
                    np.asarray(assignments, dtype=np.int64).tobytes()
                ).hexdigest()
            elif len(windows) != n_windows:
                raise ValueError("NSTDB sources must have the same number of windows")
            noise = windows[assignments]
        elif name == "white":
            noise = rng.standard_normal(clean.shape, dtype=np.float32)
        else:
            phase = rng.uniform(0, 2 * np.pi, size=(n_records, 1))
            noise = np.sin(2 * np.pi * 60 * np.arange(n_samples) / FS + phase).astype(
                np.float32
            )
        for target_db in args.snr_db:
            key = f"{name}_{target_db}db"
            print(f"Evaluating {key}", flush=True)
            noisy, measured_db = match_pooled_snr(clean, noise, target_db)
            conditions[key] = {
                "target_pooled_snr_db": target_db,
                "achieved_pooled_snr_db": measured_db,
                **score(key, noisy),
            }

    return {
        "sampling_rate_hz": FS,
        "lead": LEAD,
        "fold": 10,
        "records": n_records,
        "patients": len(np.unique(data.patient_ids[test])),
        "noise_seed": args.noise_seed,
        "sources": args.sources,
        "snr_db": args.snr_db,
        "recorded_window_count": n_windows,
        "recorded_window_assignment_sha256": assignment_hash,
        "model_seeds": SEEDS,
        "device": str(device),
        "nstdb_sha256": hashes,
        "conditions": conditions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ptbxl", type=Path, required=True)
    parser.add_argument("--nstdb", type=Path, required=True)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--data-cache", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--sources", choices=SOURCES, nargs="+", default=list(SOURCES))
    parser.add_argument("--snr-db", type=float, nargs="+", default=[12.0])
    parser.add_argument("--noise-seed", type=int, default=20261209)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if len(set(args.sources)) != len(args.sources):
        parser.error("--sources must not contain duplicates")
    if not np.all(np.isfinite(args.snr_db)) or len(set(args.snr_db)) != len(args.snr_db):
        parser.error("--snr-db must contain distinct finite values")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    _atomic_json_write(evaluate(args), args.output)


if __name__ == "__main__":
    main()