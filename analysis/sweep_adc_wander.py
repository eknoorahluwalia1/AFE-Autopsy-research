"""Sweep 8-bit ADC range under recorded baseline wander on PTB-XL or Ningbo."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

import numpy as np
import wfdb
from scipy.signal import resample_poly

from afe.adc import quantize
from analysis.evaluate_ningbo import load_cohort
from analysis.patient_bootstrap import _paired_interval
from data.ptbxl import load_ptbxl
from run import _evaluate, _load_models
from train_baseline import _atomic_json_write, _device_for

GAINS = (1, 2, 4, 8)
FULL_SCALE_MV = tuple(map(Fraction, ("0.5", "1", "2", "5", "10", "20", "40")))
SNRS_DB = (12, 0)
SEEDS = [0, 1, 2]
NOISE_SEED = 20261209
BOOTSTRAP_SEED = 20261210


def add_wander(clean: np.ndarray, root: Path) -> tuple[np.ndarray, np.ndarray]:
    record = wfdb.rdrecord(str(root / "bw"), physical=False)
    if record.fs != 360 or record.n_sig != 2 or np.any(record.d_signal == -2048):
        raise ValueError("Unexpected NSTDB baseline-wander format or missing samples")
    window_count = record.sig_len // 3600
    windows = record.d_signal[: window_count * 3600].T.reshape(-1, 3600)
    windows = resample_poly(windows.astype(np.float32), 25, 18, axis=-1, padtype="line")
    rng = np.random.default_rng(NOISE_SEED)
    assignments = np.concatenate(
        [
            rng.permutation(len(windows))
            for _ in range((len(clean) + len(windows) - 1) // len(windows))
        ]
    )[: len(clean)]
    noise = windows[assignments]
    noise -= noise.mean(axis=1, keepdims=True)
    noise *= np.sqrt(
        np.var(clean, axis=1, dtype=np.float64).mean() / np.mean(noise**2, dtype=np.float64)
    )
    return noise, assignments


def load_sweep_cohort(args: argparse.Namespace) -> tuple[np.ndarray, dict, dict]:
    if args.ningbo is not None:
        signals, targets, ids, counts = load_cohort(args.ningbo)
        return (
            signals * 1000.0,
            {"labels": targets, "patient_ids": ids, "record_ids": ids},
            {"dataset": "PhysioNet ecg-arrhythmia v1.0.0, Ningbo First Hospital", "cohort": counts},
        )
    data = load_ptbxl(args.ptbxl, cache_dir=args.data_cache, cache_mode="read")
    test = data.folds == 10
    identifiers = {
        "labels": data.labels[test],
        "patient_ids": data.patient_ids[test],
        "record_ids": data.record_ids[test],
    }
    return data.signals_v[test] * 1000.0, identifiers, {"dataset": "PTB-XL 1.0.3", "fold": 10}


def sweep(args: argparse.Namespace) -> None:
    device = _device_for(args.device)
    clean, identifiers, cohort = load_sweep_cohort(args)
    targets = identifiers["labels"]
    print(f"Loaded {len(clean)} {cohort['dataset']} records on {device}", flush=True)
    noise, assignments = add_wander(clean, args.nstdb)
    models = _load_models(SEEDS, args.baseline_dir, device, "II", 500)

    def score(seed: int, inputs: np.ndarray) -> tuple[dict, dict]:
        metrics, predictions = _evaluate(
            models[seed], inputs, targets, 64, device, return_predictions=True
        )
        return metrics, {**identifiers, "predictions": predictions}

    args.output.mkdir(parents=True, exist_ok=True)
    clean_scores = {seed: score(seed, clean) for seed in SEEDS}
    ranges: dict[Fraction, list[dict]] = {}
    for gain in GAINS:
        for full_scale in FULL_SCALE_MV:
            ranges.setdefault(full_scale / gain, []).append(
                {"gain": gain, "adc_full_scale_mv": float(full_scale)}
            )
    results = {
        **cohort,
        "lead": "II",
        "sampling_rate_hz": 500,
        "records": len(clean),
        "patients": len(np.unique(identifiers["patient_ids"])),
        "nstd_baseline_wander_sha256": {
            name: sha256((args.nstdb / name).read_bytes()).hexdigest()
            for name in ("bw.hea", "bw.dat")
        },
        "noise_seed": NOISE_SEED,
        "assignment_sha256": sha256(assignments.astype("<i8").tobytes()).hexdigest(),
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_replicates": args.replicates,
        "relative_margin": 0.01,
        "conditions": [],
        "checkpoint_sha256": {
            str(seed): sha256(
                (args.baseline_dir / f"seed_{seed}" / "best.pt").read_bytes()
            ).hexdigest()
            for seed in SEEDS
        },
        "noise_only": {},
    }

    def compare(seed: int, scored: tuple[dict, dict]) -> dict:
        reference_metrics, reference = clean_scores[seed]
        metrics, predictions = scored
        interval = _paired_interval(
            reference, predictions, replicates=args.replicates, seed=BOOTSTRAP_SEED
        )
        bound = 0.01 * reference_metrics["macro_auroc"]
        low, high = interval["ci95"]
        status = (
            "within"
            if low >= -bound and high <= bound
            else ("below" if high < -bound else "above" if low > bound else "inconclusive")
        )
        return {
            "seed": seed,
            "metrics": metrics,
            "contrast": interval,
            "margin_absolute_auroc": bound,
            "status": status,
        }

    def evaluate_condition(inputs: np.ndarray) -> list[dict]:
        # Keep GPU inference sequential and overlap the independent CPU bootstraps.
        with ThreadPoolExecutor(max_workers=args.bootstrap_workers) as executor:
            intervals = [executor.submit(compare, seed, score(seed, inputs)) for seed in SEEDS]
            return [interval.result() for interval in intervals]

    for snr in args.snr_db:
        noisy = clean + noise * 10 ** (-snr / 20)
        noise_reference = {row["seed"]: row for row in evaluate_condition(noisy)}
        results["noise_only"][str(snr)] = noise_reference
        for ratio, settings in sorted(ranges.items()):
            full_scale = float(ratio)
            lsb = 2 * full_scale / 256
            clipped = (noisy < -full_scale) | (noisy > full_scale - lsb)
            quantized = quantize(noisy, 8, full_scale)
            runs = evaluate_condition(quantized)
            for row in runs:
                row["delta_vs_noise_only_pp"] = 100 * (
                    row["metrics"]["macro_auroc"]
                    - noise_reference[row["seed"]]["metrics"]["macro_auroc"]
                )
            results["conditions"].append(
                {
                    "baseline_wander_snr_db": snr,
                    "input_referred_full_scale_mv": full_scale,
                    "gain_and_adc_full_scale": settings,
                    "input_referred_lsb_uv": 1000 * lsb,
                    "clipped_sample_fraction": float(clipped.mean()),
                    "clipped_record_fraction": float(clipped.any(axis=1).mean()),
                    "runs": runs,
                }
            )
            print(snr, full_scale, [row["status"] for row in runs], flush=True)
            _atomic_json_write(results, args.output / "summary.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    cohort = parser.add_mutually_exclusive_group(required=True)
    cohort.add_argument("--ptbxl", type=Path)
    cohort.add_argument("--ningbo", type=Path)
    parser.add_argument("--data-cache", type=Path)
    for name in ("nstdb", "baseline-dir", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--replicates", type=int, default=4000)
    parser.add_argument("--bootstrap-workers", type=int, default=1)
    parser.add_argument("--snr-db", type=int, choices=SNRS_DB, nargs="+", default=SNRS_DB)
    args = parser.parse_args()
    if args.replicates < 1 or args.bootstrap_workers < 1:
        parser.error("--replicates and --bootstrap-workers must be positive")
    if (args.ptbxl is None) != (args.data_cache is None):
        parser.error("--data-cache is required with --ptbxl and applies only to PTB-XL")
    if len(set(args.snr_db)) != len(args.snr_db):
        parser.error("--snr-db values must be distinct")
    sweep(args)


if __name__ == "__main__":
    main()
