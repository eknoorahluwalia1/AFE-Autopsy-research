"""Audit the archived independent ADC-input noise results without inference."""

from __future__ import annotations

import argparse
import json
import math
import re
from itertools import combinations, product
from pathlib import Path
from statistics import mean, stdev

from scipy.stats import t

NOISE_SEEDS = [20261215, 20261216, 20261217, 20261218, 20261219]
ASSIGNMENTS = [20261209, 20261210, 20261211, 20261212, 20261213]
SOURCES = ["bw", "em", "ma"]
MODELS = [0, 1, 2]
VALUE = "auroc_interaction_change_vs_zero_noise_pp"
INTERVAL = "auroc_interaction_change_vs_zero_noise_ci95_pp"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def close(actual: float, expected: float, label: str) -> None:
    require(math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-12), label)


def audit(result: dict, reference: dict) -> None:
    grid = result["fixed_grid"]
    require(grid["noise_seeds"] == NOISE_SEEDS, "unexpected Gaussian seeds")
    require(grid["assignment_seeds"] == ASSIGNMENTS, "unexpected assignments")
    require(grid["sources"] == SOURCES and grid["model_seeds"] == MODELS, "unexpected grid")
    require(result["dataset"]["records"] == 2158, "unexpected record count")
    require(result["dataset"]["patients"] == 1877, "unexpected patient count")
    require(grid["added_analog_noise_rms_uv"] == 64, "unexpected noise level")
    require(grid["adc_bits"] == 8 and grid["adc_half_range_mv"] == 5, "unexpected ADC")

    ref_rows = {
        (r["assignment_seed"], r["source"], r["model_seed"]): r["assignment_sha256"]
        for r in reference["assignment_results"]
    }
    provenance = result["zero_noise_reference"]
    require(provenance["model_checkpoint_sha256"] ==
            reference["afe_chain"]["model_checkpoint_sha256"], "checkpoint hashes differ")
    require(provenance["nstdb_sha256"] == reference["nstdb_sha256"], "NSTDB hashes differ")
    require(set(ref_rows) == set(product(ASSIGNMENTS, SOURCES, MODELS)), "reference grid")
    rows = result["paired_condition_results"]
    keys = [(r["noise_seed"], r["assignment_seed"], r["source"], r["model_seed"]) for r in rows]
    require(len(keys) == len(set(keys)) == 225, "duplicate or missing conditions")
    require(set(keys) == set(product(NOISE_SEEDS, ASSIGNMENTS, SOURCES, MODELS)), "result grid")
    for row in rows:
        key = (row["assignment_seed"], row["source"], row["model_seed"])
        require(row["assignment_sha256"] == ref_rows[key], "assignment hash differs")
        require(row["valid_bootstrap_replicates"] == 5000, "invalid bootstrap count")
        require(abs(row["achieved_pooled_snr_db"] - 12) <= 1e-3, "pooled SNR differs")
        for metric in ("auroc", "macro_f1"):
            point = row[f"{metric}_interaction_change_vs_zero_noise_pp"]
            low, high = row[f"{metric}_interaction_change_vs_zero_noise_ci95_pp"]
            require(all(math.isfinite(v) for v in (point, low, high)) and low <= high,
                    f"invalid {metric} interval")

    fields = result["realization_fields"]
    require([f["seed"] for f in fields] == NOISE_SEEDS, "field metadata order differs")
    hashes = [f["sha256"] for f in fields]
    require(len(set(hashes)) == 5 and all(re.fullmatch(r"[0-9a-f]{64}", h) for h in hashes),
            "invalid or repeated field hashes")
    correlations = result["sampled_pairwise_field_correlations"]
    require({(r["seed_a"], r["seed_b"]) for r in correlations} == set(combinations(NOISE_SEEDS, 2)),
            "missing field correlations")
    require(all(abs(r["sampled_correlation"]) < 0.02 for r in correlations), "field correlation")
    means = [mean(r[VALUE] for r in rows if r["noise_seed"] == seed) for seed in NOISE_SEEDS]
    summaries = result["realization_summaries"]
    require([r["seed"] for r in summaries] == NOISE_SEEDS, "field summaries differ")
    for row, value in zip(summaries, means, strict=True):
        require(row["condition_count"] == 45, "field condition count differs")
        close(row["mean_auroc_change_vs_zero_noise_pp"], value, "field mean differs")
    summary = result["between_realization_summary"]
    require(summary["n_independent_gaussian_fields"] == 5 and summary["degrees_of_freedom"] == 4,
            "unexpected degrees of freedom")
    center, sd = mean(means), stdev(means)
    half_width = float(t.ppf(0.975, 4)) * sd / math.sqrt(5)
    close(summary["mean_auroc_change_vs_zero_noise_pp"], center, "overall mean differs")
    close(summary["sample_sd_across_fields_pp"], sd, "field SD differs")
    for actual, expected in zip(summary["student_t_ci95_pp"],
                                (center - half_width, center + half_width), strict=True):
        close(actual, expected, "Student-t interval differs")
    bootstrap = result["bootstrap"]
    require(bootstrap["replicates"] == 5000, "unexpected bootstrap count")
    require(bootstrap["raw_prediction_repeat_max_abs_error"] <= 1e-5, "raw prediction mismatch")
    require(bootstrap["max_pooled_snr_deviation_db"] <= 1e-3, "pooled SNR mismatch")
    intervals = [r[INTERVAL] for r in rows]
    require(bootstrap["auroc_intervals_excluding_zero"] ==
            sum(low > 0 or high < 0 for low, high in intervals), "zero count differs")
    margin = bootstrap["approx_relative_1pct_auroc_margin_pp"]
    require(bootstrap["auroc_intervals_with_endpoints_outside_approx_1pct_margin"] ==
            sum(low < -margin or high > margin for low, high in intervals), "margin count differs")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    args = parser.parse_args()
    result = json.loads(args.results.read_text(encoding="utf-8"))
    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    audit(result, reference)
    print("Verified 225 paired conditions, five field means and the Student-t interval.")


if __name__ == "__main__":
    main()
