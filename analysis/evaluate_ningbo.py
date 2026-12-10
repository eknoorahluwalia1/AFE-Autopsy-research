"""Evaluate PTB-XL checkpoints on the independent Ningbo Challenge cohort."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import wfdb

from afe.chain import AFEConfig, run_chain
from analysis.patient_bootstrap import compare
from data.ptbxl import CLASSES, _unit_scale_to_volts
from run import _evaluate, _load_models
from train_baseline import _device_for

# Conservative observable subsets of the PTB-XL targets. NORM uses an
# isolated sinus-rhythm annotation, since that is how CinC encodes normal.
CODES = {
    "NORM": {"426783006"},
    "MI": {"164865005", "57054005", "54329005", "164867002"},
    "STTC": {
        "55930002",
        "429622005",
        "164931005",
        "164930006",
        "428750005",
        "164934002",
        "59931005",
    },
    "CD": {
        "270492004",
        "164909002",
        "59118001",
        "713427006",
        "713426002",
        "733534002",
        "698252002",
        "445211001",
        "251120003",
        "233917008",
        "195042002",
        "27885002",
        "426183003",
        "54016002",
    },
    "HYP": {"164873001", "89792004", "446358003", "446813000"},
}


def load_cohort(root: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    signals, labels, record_ids = [], [], []
    headers = sorted(root.rglob("JS*.hea"))
    if len(headers) != 34_905 or len({path.stem for path in headers}) != len(headers):
        raise ValueError("expected all 34,905 unique Ningbo Challenge headers")
    if any(not 10_647 <= int(path.stem[2:]) <= 45_551 for path in headers):
        raise ValueError("record IDs must belong to the Ningbo hospital source")
    invalid = 0
    for path in headers:
        file = str(path.with_suffix(""))
        header = wfdb.rdheader(file)
        diagnosis = [value[3:].strip() for value in header.comments if value.startswith("Dx:")]
        if len(diagnosis) != 1 or not diagnosis[0]:
            raise ValueError(f"missing or ambiguous Dx annotation in {path}")
        codes = {code.strip() for code in diagnosis[0].split(",")}
        target = [
            codes == CODES[name] if name == "NORM" else bool(codes & CODES[name])
            for name in CLASSES
        ]
        if not any(target):
            continue
        lead = header.sig_name.index("II")
        if header.fs != 500 or header.sig_len != 5000:
            raise ValueError(f"unexpected signal length or sampling rate in {path}")
        record = wfdb.rdrecord(file, channels=[lead])
        signal = record.p_signal[:, 0] * _unit_scale_to_volts(record.units[0])
        if not np.isfinite(signal).all():
            invalid += 1
            continue
        signals.append(signal)
        labels.append(target)
        record_ids.append(path.stem)
    targets = np.asarray(labels, dtype=np.float32)
    positives = targets.sum(axis=0).astype(int)
    if np.any(positives < 20) or np.any(len(targets) - positives < 20):
        raise ValueError(f"insufficient mapped cases or controls: {positives}")
    counts = {
        "total_records": len(headers),
        "included_records": len(targets),
        "excluded_no_mapped_label": len(headers) - len(targets) - invalid,
        "excluded_nonfinite_lead": invalid,
        "positive_counts": dict(zip(CLASSES, positives.tolist(), strict=True)),
    }
    return np.asarray(signals, dtype=np.float32), targets, np.asarray(record_ids), counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ningbo", type=Path, required=True)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--recovery-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--replicates", type=int, default=10_000)
    args = parser.parse_args()
    if args.replicates < 1:
        parser.error("--replicates must be positive")

    args.output.mkdir(parents=True, exist_ok=True)
    device = _device_for(args.device)
    seeds = [0, 1, 2]
    fixed = _load_models(seeds, args.baseline_dir, device, "II", 500)
    recovery = _load_models(seeds, args.recovery_dir, device, "II", 500)
    inputs, targets, ids, counts = load_cohort(args.ningbo)
    print(json.dumps(counts), flush=True)
    # One source ECG per individual. All conditions reuse the same records.
    signals = {"clean": inputs * 1000}
    for name, settings in (
        ("adc6", {"adc_bits": 6}),
        ("adc8", {"adc_bits": 8}),
        ("hp1", {"hp_cutoff_hz": 1.0}),
    ):
        config = AFEConfig(analog_fs=500, fs_out=500, **settings)
        signals[name] = (
            np.asarray([run_chain(row, config) for row in inputs], dtype=np.float32) * 1000
        )
    results = {
        "dataset": "PhysioNet Challenge 2021 v1.0.3, Ningbo First Hospital",
        "lead": "II",
        "sampling_rate_hz": 500,
        "codes": {key: sorted(value) for key, value in CODES.items()},
        "cohort": counts,
        "replicates": args.replicates,
        "checkpoint_sha256": {
            model: {
                str(seed): hashlib.sha256(
                    (root / f"seed_{seed}" / "best.pt").read_bytes()
                ).hexdigest()
                for seed in seeds
            }
            for model, root in (("fixed", args.baseline_dir), ("retrained", args.recovery_dir))
        },
        "seeds": {},
    }
    for seed in seeds:
        paths = {}
        metrics = {}
        for name, signal_name, model in (
            ("clean", "clean", fixed[seed]),
            ("adc6", "adc6", fixed[seed]),
            ("adc8", "adc8", fixed[seed]),
            ("hp1_fixed", "hp1", fixed[seed]),
            ("hp1_retrained", "hp1", recovery[seed]),
        ):
            score, predictions = _evaluate(
                model, signals[signal_name], targets, 64, device, return_predictions=True
            )
            path = args.output / f"seed_{seed}_{name}.npz"
            np.savez_compressed(
                path, record_ids=ids, patient_ids=ids, labels=targets, predictions=predictions
            )
            paths[name] = path
            metrics[name] = score
            print(seed, name, score["macro_auroc"], flush=True)

        contrasts = {}
        for first, second in (
            ("clean", "adc6"),
            ("clean", "adc8"),
            ("adc6", "adc8"),
            ("clean", "hp1_fixed"),
            ("hp1_fixed", "hp1_retrained"),
        ):
            contrasts[f"{second}_minus_{first}"] = compare(
                paths[first], paths[second], args.replicates, 20261210
            )
        margin = 0.01 * metrics["clean"]["macro_auroc"]
        results["seeds"][str(seed)] = {
            "metrics": metrics,
            "contrasts": contrasts,
            "adc_relative_margin_absolute": margin,
            "adc8_within_margin": all(
                abs(end) <= margin for end in contrasts["adc8_minus_clean"]["ci95"]
            ),
            "adc6_below_margin": contrasts["adc6_minus_clean"]["ci95"][1] < -margin,
            "adc8_better_than_adc6": contrasts["adc8_minus_adc6"]["ci95"][0] > 0,
            "positive_1hz_recovery": contrasts["hp1_retrained_minus_hp1_fixed"]["ci95"][0] > 0,
        }
        payload = json.dumps(results, indent=2, allow_nan=False) + "\n"
        temporary = args.output / "summary.tmp"
        temporary.write_text(payload, encoding="utf-8")
        temporary.replace(args.output / "summary.json")


if __name__ == "__main__":
    main()
