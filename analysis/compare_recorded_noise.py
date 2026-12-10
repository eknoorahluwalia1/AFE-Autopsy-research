"""Compare the simulator's prefilter noise with MIT-BIH NSTDB recordings."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb
from scipy.signal import resample_poly, welch

from afe.chain import AFEConfig, run_chain_stages

FS = 360
N = 10 * FS
BAND_EDGES = (0, 0.5, 5, 40, 59, 61, 100, 180)


def summarize(windows: np.ndarray) -> tuple[dict, float]:
    """Treat each row as one 10-second window in common units within a condition."""
    centered = windows - windows.mean(axis=-1, keepdims=True)
    rms = np.sqrt(np.mean(centered**2, axis=-1))
    if not np.all(np.isfinite(rms)) or not np.any(rms > 0):
        raise ValueError("Noise windows must have finite samples and nonzero total power")
    frequency, density = welch(centered, fs=FS, nperseg=2 * FS, detrend=False, axis=-1)
    mean_density = density.mean(axis=0)
    band_fractions = {}
    for low, high in zip(BAND_EDGES[:-1], BAND_EDGES[1:], strict=True):
        mask = (frequency >= low) & (frequency < high)
        if high == FS / 2:
            mask |= frequency == high
        band_fractions[f"{low}-{high}"] = float(mean_density[mask].sum() / mean_density.sum())
    pooled_rms = float(np.sqrt(np.mean(rms**2)))
    return {
        "channel_windows": len(windows),
        "window_rms_over_pooled_p10_p50_p90": np.quantile(
            rms / pooled_rms, [0.1, 0.5, 0.9]
        ).tolist(),
        "peak_psd_hz": float(frequency[1 + np.argmax(mean_density[1:])]),
        "psd_band_power_fraction": band_fractions,
    }, pooled_rms


def fold10_ecg_rms(root: Path) -> tuple[int, float]:
    metadata = pd.read_csv(root / "ptbxl_database.csv")
    fold10 = metadata.loc[metadata["strat_fold"].eq(10)]
    power = []
    for filename in fold10["filename_hr"]:
        record = wfdb.rdrecord(str(root / filename), channel_names=["II"], warn_empty=True)
        if record.fs != 500 or record.units != ["mV"] or record.p_signal.shape != (5000, 1):
            raise ValueError(f"Unexpected lead II format in {filename}")
        lead = resample_poly(record.p_signal[:, 0], 18, 25)
        power.append(np.var(lead))
    return len(power), float(np.sqrt(np.mean(power)))


def compare(nstdb: Path, ptbxl: Path) -> dict:
    n_ecgs, ecg_rms = fold10_ecg_rms(ptbxl)
    recorded = {}
    checksums = {}
    for name in ("bw", "em", "ma"):
        # The published noise headers have zero gain (uncalibrated amplitude).
        record = wfdb.rdrecord(str(nstdb / name), physical=False)
        if record.fs != FS or record.n_sig != 2:
            raise ValueError(f"Unexpected NSTDB sampling rate or channel count in {name}")
        for ext in ("hea", "dat"):
            path = nstdb / f"{name}.{ext}"
            checksums[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        n_windows = record.sig_len // N
        windows = record.d_signal[: n_windows * N].T.reshape(-1, N)
        metrics, rms_counts = summarize(windows)
        recorded[name] = {
            **metrics,
            "pooled_rms_adc_counts": rms_counts,
            "mv_per_count_for_12db_pooled_snr": ecg_rms / (10 ** (12 / 20) * rms_counts),
        }

    base = AFEConfig(analog_fs=FS, fs_out=FS)
    conditions = {
        "mains_only": replace(base, mains_amp_v=0.1, z_b_ohm=100_000, cmrr_db=80),
        "white_only": replace(base, noise_uvrms=5),
    }
    simulated = {}
    for name, cfg in conditions.items():
        # A zero ECG exposes additive noise at the amplifier output, before ADC and filters.
        windows = [
            run_chain_stages(np.zeros(N), replace(cfg, seed=seed), keep=("amp",)).stages["amp"]
            for seed in range(360)
        ]
        metrics, rms_mv = summarize(np.stack(windows) * 1e3 / cfg.gain)
        simulated[name] = {
            "config": cfg.to_dict(),
            "metrics": {
                **metrics,
                "input_referred_rms_mv": rms_mv,
                "pooled_ecg_to_noise_db": float(20 * np.log10(ecg_rms / rms_mv)),
            },
        }
    return {
        "sample_rate_hz": FS,
        "window_seconds": N // FS,
        "welch_segment_seconds": 2,
        "reference": {"ptbxl_fold": 10, "lead": "II", "records": n_ecgs, "rms_mv": ecg_rms},
        "nstdb_sha256": checksums,
        "recorded": recorded,
        "simulated": simulated,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nstdb", required=True, type=Path)
    parser.add_argument("--ptbxl", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = compare(args.nstdb, args.ptbxl)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
