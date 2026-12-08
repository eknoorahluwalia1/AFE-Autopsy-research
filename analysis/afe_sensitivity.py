"""Run ADC range diagnostics and an untrained CMRR/mismatch signal sweep."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from afe.chain import AFEConfig, run_chain_stages


def adc_range_summary(signals_v: np.ndarray, bits: int, full_scale_v: float, gain: float) -> dict[str, float]:
    adc_full_scale = full_scale_v * gain
    lsb_adc_v = 2 * adc_full_scale / (2**bits)
    lsb_input_v = lsb_adc_v / gain
    amplified = signals_v * gain
    clipped = np.abs(amplified) >= adc_full_scale
    return {
        "bits": bits,
        "gain": gain,
        "input_full_scale_v": full_scale_v,
        "adc_full_scale_v": adc_full_scale,
        "input_referred_lsb_v": lsb_input_v,
        "input_referred_lsb_uv": lsb_input_v * 1e6,
        "clipped_sample_fraction": float(np.mean(clipped)),
        "records_with_any_clipping_fraction": float(np.mean(np.any(clipped, axis=1))),
    }


def cmrr_mismatch_sweep(
    signals_v: np.ndarray,
    *,
    sampling_rate: int,
    full_scale_v: float,
    adc_bits: int,
    cmrr_values_db: list[float],
    mismatch_values_ohm: list[float],
    mains_amp_v: float,
    mains_hz: float,
    limit_records: int | None,
) -> dict[str, Any]:
    source = signals_v if limit_records is None else signals_v[:limit_records]
    configs = []
    for cmrr_db in cmrr_values_db:
        for mismatch_ohm in mismatch_values_ohm:
            cfg = AFEConfig(
                analog_fs=float(sampling_rate),
                gain=1000.0,
                cmrr_db=cmrr_db,
                mains_amp_v=mains_amp_v,
                mains_hz=mains_hz,
                z_a_ohm=1_000.0,
                z_b_ohm=1_000.0 + mismatch_ohm,
                hp_cutoff_hz=None,
                lp_cutoff_hz=None,
                fs_out=float(sampling_rate),
                adc_bits=adc_bits,
                full_scale_v=full_scale_v,
            )
            configs.append((cmrr_db, mismatch_ohm, cfg))

    # Reuse exactly the same test inputs. This reports signal distortion only;
    # classifier performance requires matching checkpoints.
    clean = np.asarray(source, dtype=np.float32)
    rows = []
    for cmrr_db, mismatch_ohm, cfg in configs:
        chains = [
            run_chain_stages(row, replace(cfg, seed=index)) for index, row in enumerate(source)
        ]
        outputs = np.stack([chain.output / cfg.gain for chain in chains])
        clipped_fraction = float(np.mean([chain.clipped_fraction for chain in chains]))
        # Remove each waveform's DC offset before quantifying distortion. The
        # 100 mV common-mode drive otherwise appears as baseline shift, which
        # is not the mains ripple being modeled here.
        noise = outputs - outputs.mean(axis=1, keepdims=True) - (
            clean - clean.mean(axis=1, keepdims=True)
        )
        centered_clean = clean - clean.mean(axis=1, keepdims=True)
        signal_rms = float(np.sqrt(np.mean(centered_clean**2)))
        noise_rms = float(np.sqrt(np.mean(noise**2)))
        rows.append(
            {
                "cmrr_db": cmrr_db,
                "electrode_impedance_mismatch_ohm": mismatch_ohm,
                "records": len(source),
                "simulated_noise_rms_uv": noise_rms * 1e6,
                "signal_to_error_ratio_db": float(
                    20 * np.log10(max(signal_rms, 1e-15) / max(noise_rms, 1e-15))
                ),
                "clipped_sample_fraction": clipped_fraction,
                "corrupted_output_rms_uv": float(np.sqrt(np.mean(outputs**2)) * 1e6),
            }
        )
    return {
        "scope": "Signal-level simulator check only; no classifier predictions or recorded ECG noise.",
        "sampling_rate_hz": sampling_rate,
        "adc_bits": adc_bits,
        "input_full_scale_v": full_scale_v,
        "common_mode_mains_amplitude_v": mains_amp_v,
        "mains_frequency_hz": mains_hz,
        "baseline_clean_rms_uv": float(
            np.sqrt(np.mean((clean - clean.mean(axis=1, keepdims=True)) ** 2)) * 1e6
        ),
        "conditions": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--data-cache", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit-records", type=int)
    args = parser.parse_args()
    try:
        import pandas as pd
        import wfdb
    except ImportError as exc:
        raise SystemExit("Install pandas and wfdb to read PTB-XL waveforms") from exc
    root = args.data_dir
    metadata = pd.read_csv(root / "ptbxl_database.csv")
    fold10 = metadata.loc[metadata["strat_fold"].eq(10)].sort_values("ecg_id")
    indices = (
        np.arange(len(fold10))
        if args.limit_records is None
        else np.arange(min(args.limit_records, len(fold10)))
    )
    signals = []
    for row in fold10.iloc[indices].itertuples(index=False):
        record = wfdb.rdsamp(str(root / row.filename_hr), channels=[1], sampfrom=0, sampto=5000)[0]
        signals.append(record[:, 0] * 1e-3)
    signals = np.asarray(signals, dtype=np.float32)
    adc = {
        "scope": "Input-range diagnostics on PTB-XL fold-10 waveforms, independent of classifier.",
        "records": int(len(signals)),
        "conditions": [
            adc_range_summary(signals, bits, full_scale, gain)
            for bits in (7, 8)
            for full_scale in (1e-3, 5e-3, 10e-3)
            for gain in (100.0, 1000.0, 10000.0)
        ]
    }
    cmrr = cmrr_mismatch_sweep(
        signals,
        sampling_rate=500,
        full_scale_v=5e-3,
        adc_bits=16,
        cmrr_values_db=[40, 60, 80, 100, 120],
        mismatch_values_ohm=[0, 10_000, 50_000, 100_000],
        mains_amp_v=0.1,
        mains_hz=60.0,
        limit_records=args.limit_records,
    )
    payload = {"adc_range": adc, "cmrr_mismatch_signal_sweep": cmrr}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
