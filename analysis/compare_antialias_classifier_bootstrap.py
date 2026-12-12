"""Paired patient-cluster bootstrap comparisons for the anti-aliasing sweep."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from analysis.patient_bootstrap import compare


def _prediction(
    results_dir: Path, seed: int, *, condition: int | None = None, reference: str | None = None
) -> Path:
    if condition is not None:
        return results_dir / "predictions" / f"seed_{seed}_condition_{condition:03d}.npz"
    if reference == "native_100hz":
        suffix = "reference_native_100hz"
    elif reference == "native_100hz_plus_60hz_alias":
        suffix = "reference_native_100hz_tone"
    else:
        raise ValueError(f"unknown reference {reference!r}")
    return results_dir / "predictions" / f"seed_{seed}_{suffix}.npz"


def _row(
    results_dir: Path,
    *,
    kind: str,
    scenario: str,
    name: str,
    seed: int,
    first_path: Path,
    second_path: Path,
    reference_auroc: float,
    replicates: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    print(f"bootstrap {kind}: {name}, model seed {seed}", flush=True)
    result = compare(first_path, second_path, replicates, bootstrap_seed)
    margin_pp = 0.01 * reference_auroc * 100.0
    low, high = result["ci95_pp"]
    return {
        "comparison": kind,
        "scenario": scenario,
        "condition": name,
        "model_seed": seed,
        "reference_macro_auroc": reference_auroc,
        "condition_macro_auroc": result["second_macro_auroc"],
        "delta_auroc_pp": result["paired_difference_pp"],
        "ci95_low_pp": low,
        "ci95_high_pp": high,
        "relative_1pct_margin_pp": margin_pp,
        "ci_within_relative_1pct_margin": low >= -margin_pp and high <= margin_pp,
        "ci_excludes_zero": high < 0 or low > 0,
        "patient_clusters": result["patient_clusters"],
        "valid_bootstrap_replicates": result["valid_bootstrap_replicates"],
        "first_prediction": str(first_path.relative_to(results_dir)),
        "second_prediction": str(second_path.relative_to(results_dir)),
    }


def run(results_dir: Path, *, replicates: int, seed: int) -> dict[str, Any]:
    summary_path = results_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    offset = 0
    seeds = [int(value) for value in summary["model_seeds"]]
    condition_by_name = {str(item["name"]): item for item in summary["conditions"]}

    for condition in summary["conditions"]:
        reference = (
            "native_100hz" if condition["scenario"] == "clean" else "native_100hz_plus_60hz_alias"
        )
        for model_seed in seeds:
            ref_path = _prediction(results_dir, model_seed, reference=reference)
            condition_path = _prediction(
                results_dir, model_seed, condition=int(condition["condition"])
            )
            ref_auroc = float(summary["references"][reference][str(model_seed)]["macro_auroc"])
            rows.append(
                _row(
                    results_dir,
                    kind="condition_vs_native_100hz_reference",
                    scenario=str(condition["scenario"]),
                    name=str(condition["name"]),
                    seed=model_seed,
                    first_path=ref_path,
                    second_path=condition_path,
                    reference_auroc=ref_auroc,
                    replicates=replicates,
                    bootstrap_seed=seed + offset,
                )
            )
            offset += 1

    raw_by_scenario = {
        str(item["scenario"]): item for item in summary["conditions"] if item["cutoff_hz"] is None
    }
    for condition in summary["conditions"]:
        if condition["cutoff_hz"] is None:
            continue
        raw = raw_by_scenario[str(condition["scenario"])]
        for model_seed in seeds:
            raw_path = _prediction(results_dir, model_seed, condition=int(raw["condition"]))
            condition_path = _prediction(
                results_dir, model_seed, condition=int(condition["condition"])
            )
            reference_auroc = float(raw["seed_results"][str(model_seed)]["macro_auroc"])
            rows.append(
                _row(
                    results_dir,
                    kind="filtered_vs_raw_decimation",
                    scenario=str(condition["scenario"]),
                    name=str(condition["name"]),
                    seed=model_seed,
                    first_path=raw_path,
                    second_path=condition_path,
                    reference_auroc=reference_auroc,
                    replicates=replicates,
                    bootstrap_seed=seed + offset,
                )
            )
            offset += 1

    clean_raw = condition_by_name["clean_raw_decimation"]
    tone_raw = condition_by_name["tone60_raw_decimation"]
    for model_seed in seeds:
        first_path = _prediction(results_dir, model_seed, condition=int(clean_raw["condition"]))
        second_path = _prediction(results_dir, model_seed, condition=int(tone_raw["condition"]))
        reference_auroc = float(clean_raw["seed_results"][str(model_seed)]["macro_auroc"])
        rows.append(
            _row(
                results_dir,
                kind="raw_tone_vs_raw_clean",
                scenario="tone60",
                name="tone60_raw_decimation_vs_clean_raw_decimation",
                seed=model_seed,
                first_path=first_path,
                second_path=second_path,
                reference_auroc=reference_auroc,
                replicates=replicates,
                bootstrap_seed=seed + offset,
            )
        )
        offset += 1

    payload = {
        "experiment": summary["experiment"],
        "replicates_per_comparison": replicates,
        "bootstrap_seed_start": seed,
        "comparison_count": len(rows),
        "ci_method": "paired patient-cluster percentile bootstrap; pointwise, unadjusted",
        "direction": "delta and intervals are second prediction AUROC minus first prediction AUROC",
        "comparisons": rows,
    }
    (results_dir / "comparisons.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    with (results_dir / "comparisons.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--replicates", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20261211)
    args = parser.parse_args()
    payload = run(
        args.results_dir.expanduser().resolve(), replicates=args.replicates, seed=args.seed
    )
    print(
        json.dumps({key: value for key, value in payload.items() if key != "comparisons"}, indent=2)
    )


if __name__ == "__main__":
    main()
