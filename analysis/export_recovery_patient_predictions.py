"""Regenerate 1 Hz fold-10 predictions and compute paired patient-cluster CIs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from afe.chain import AFEConfig
from analysis.patient_bootstrap import compare
from data.ptbxl import load_ptbxl
from run import ROOT, _evaluate, _load_models, expand, load_config
from train_baseline import _device_for
from train_recovery import _fold_indices, _load_or_create_corrupted_data

METRIC_TOLERANCES = {"macro_auroc": 2e-5, "macro_f1": 5e-4}


def _check_metrics(
    actual: dict[str, object], expected: dict[str, object], *, seed: int, model_name: str
) -> dict[str, float]:
    differences: dict[str, float] = {}
    for metric in ("macro_auroc", "macro_f1"):
        actual_value = actual[metric]
        expected_value = expected[metric]
        difference = abs(float(actual_value) - float(expected_value))
        differences[metric] = difference
        if difference > METRIC_TOLERANCES[metric]:
            raise ValueError(
                f"seed {seed} {model_name} {metric} changed: "
                f"{actual_value} vs archived {expected_value} "
                f"(absolute difference {difference:.8g}; "
                f"tolerance {METRIC_TOLERANCES[metric]:.8g})"
            )
    return differences


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "sweep_highpass.yaml")
    parser.add_argument("--ptbxl", type=Path, required=True)
    parser.add_argument("--data-cache", type=Path, required=True)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--recovery-root", type=Path, required=True)
    parser.add_argument(
        "--summary-output",
        type=Path,
        default=ROOT / "analysis/patient_bootstrap_recovery.json",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--replicates", type=int, default=10_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261210)
    args = parser.parse_args()
    if args.replicates < 1:
        parser.error("--replicates must be positive")

    config, _ = load_config(args.config)
    sampling_rate = int(config.get("data", {}).get("sampling_rate", 500))
    lead = str(config.get("data", {}).get("lead", "II"))
    duration = float(config.get("data", {}).get("duration_seconds", 10.0))
    seeds = [int(seed) for seed in config.get("seeds", [0])]
    device = _device_for(args.device)

    data = load_ptbxl(
        args.ptbxl,
        lead,
        sampling_rate,
        duration,
        cache_dir=args.data_cache,
        cache_mode="read",
    )
    _, _, test_indices, seed_offsets = _fold_indices(data)
    test_targets = data.labels[test_indices]
    expected_record_ids = data.record_ids[test_indices].tolist()

    summary_path = args.recovery_root / "summary.json"
    recovery_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    archived_record_ids = recovery_summary.get("test_data", {}).get(
        "record_ids", recovery_summary.get("data", {}).get("record_ids")
    )
    if archived_record_ids is not None and archived_record_ids != expected_record_ids:
        raise ValueError("current fold-10 record order differs from the completed recovery run")
    if [int(seed) for seed in recovery_summary["model_seeds"]] != seeds:
        raise ValueError("recovery summary and config use different model seeds")

    conditions = expand(config)
    matching = [
        (index, point)
        for index, point in enumerate(conditions, start=1)
        if float(point.get("hp_cutoff_hz", -1)) == 1.0
    ]
    if len(matching) != 1:
        raise ValueError("expected exactly one 1 Hz high-pass condition")
    condition_index, point = matching[0]
    condition_dir = args.recovery_root / f"condition_{condition_index:03d}"
    if not (condition_dir / "corrupted_signals.npy").is_file():
        raise FileNotFoundError(
            f"missing completed AFE cache at {condition_dir / 'corrupted_signals.npy'}"
        )

    afe_config = AFEConfig(**point)
    corrupted_data, _ = _load_or_create_corrupted_data(
        data, afe_config, seed_offsets, sampling_rate, condition_dir
    )
    corrupted_test = corrupted_data.signals_v[test_indices] * 1_000.0
    prediction_dir = condition_dir / "predictions"
    prediction_dir.mkdir(parents=True, exist_ok=True)

    expected_condition = recovery_summary["conditions"][condition_index - 1]
    expected_runs = {int(run["model_seed"]): run for run in expected_condition["runs"]}
    clean_models = _load_models(seeds, args.baseline_dir, device, lead, sampling_rate)

    print(
        f"Regenerating 1 Hz fold-10 predictions for {len(test_indices)} records "
        f"on {device}; no training will run.",
        flush=True,
    )
    results: dict[str, object] = {
        "experiment": "1 Hz high-pass recovery on official PTB-XL fold 10",
        "bootstrap": "paired patient-cluster percentile bootstrap",
        "difference": "retrained minus fixed clean-trained model macro-AUROC",
        "replicates": args.replicates,
        "bootstrap_seed": args.bootstrap_seed,
        "metric_validation": {
            "macro_auroc_absolute_tolerance": METRIC_TOLERANCES["macro_auroc"],
            "macro_f1_absolute_tolerance": METRIC_TOLERANCES["macro_f1"],
            "macro_f1_note": (
                "F1 uses the fixed 0.5 probability cutoff and can change discretely "
                "when probabilities near the cutoff vary slightly."
            ),
        },
        "fold": 10,
        "records": len(test_indices),
        "patients": int(len(np.unique(data.patient_ids[test_indices]))),
        "model_seeds": seeds,
        "seed_results": {},
    }
    for seed in seeds:
        trained_models = _load_models([seed], condition_dir, device, lead, sampling_rate)
        fixed_metrics, fixed_predictions = _evaluate(
            clean_models[seed],
            corrupted_test,
            test_targets,
            batch_size=64,
            device=device,
            return_predictions=True,
        )
        retrained_metrics, retrained_predictions = _evaluate(
            trained_models[seed],
            corrupted_test,
            test_targets,
            batch_size=64,
            device=device,
            return_predictions=True,
        )
        archived_run = expected_runs[seed]
        fixed_metric_differences = _check_metrics(
            fixed_metrics,
            archived_run["fixed_clean_model"]["test"],
            seed=seed,
            model_name="fixed",
        )
        retrained_metric_differences = _check_metrics(
            retrained_metrics,
            archived_run["retrained"]["test"],
            seed=seed,
            model_name="retrained",
        )

        arrays = {
            "patient_ids": data.patient_ids[test_indices],
            "record_ids": data.record_ids[test_indices],
            "labels": test_targets,
        }
        fixed_path = prediction_dir / f"seed_{seed}_fixed.npz"
        retrained_path = prediction_dir / f"seed_{seed}_retrained.npz"
        np.savez_compressed(
            fixed_path,
            **arrays,
            predictions=fixed_predictions,
        )
        np.savez_compressed(
            retrained_path,
            **arrays,
            predictions=retrained_predictions,
        )
        results["seed_results"][str(seed)] = {
            "fixed_macro_auroc": float(fixed_metrics["macro_auroc"]),
            "retrained_macro_auroc": float(retrained_metrics["macro_auroc"]),
            "fixed_macro_f1": float(fixed_metrics["macro_f1"]),
            "retrained_macro_f1": float(retrained_metrics["macro_f1"]),
            "archived_metric_absolute_differences": {
                "fixed": fixed_metric_differences,
                "retrained": retrained_metric_differences,
            },
            "recovery": compare(
                retrained_path,
                fixed_path,
                args.replicates,
                args.bootstrap_seed + seed,
                compare_first_to_second=True,
            ),
        }
        interval = results["seed_results"][str(seed)]["recovery"]
        print(
            f"seed={seed} fixed_auroc={fixed_metrics['macro_auroc']:.9f} "
            f"retrained_auroc={retrained_metrics['macro_auroc']:.9f}; "
            f"matches archived metrics; CI={interval['ci95_pp']}",
            flush=True,
        )

    args.summary_output.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(results, indent=2, allow_nan=False)
    args.summary_output.write_text(serialized + "\n", encoding="utf-8")
    print("RECOVERY_CI_JSON=" + json.dumps(results, separators=(",", ":")), flush=True)
    print(
        f"Saved six local prediction files for {len(test_indices)} records and "
        f"{len(np.unique(data.patient_ids[test_indices]))} patients under {prediction_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
