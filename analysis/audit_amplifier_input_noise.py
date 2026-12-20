"""Verify the archived amplifier-input noise contrasts and summaries."""

from __future__ import annotations

import argparse
import json
import math
import re
from itertools import product
from pathlib import Path
from statistics import mean

LEVELS = [0.0, 1.0, 4.0, 16.0, 20.0]
ASSIGNMENTS = [20261209, 20261210, 20261211, 20261212, 20261213]
SOURCES = ["bw", "em", "ma"]
MODELS = [0, 1, 2]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def close(actual: float, expected: float) -> None:
    require(math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-12), "summary differs")


def audit(result: dict, reference: dict) -> None:
    require(result["levels_uv"] == LEVELS, "levels differ")
    require(result["assignment_seeds"] == ASSIGNMENTS, "assignments differ")
    require(result["sources"] == SOURCES and result["model_seeds"] == MODELS, "grid differs")
    require(result["records"] == 2158 and result["patients"] == 1877, "cohort differs")
    require(result["noise_seed"] == 20261221 and result["noise_grid_hz"] == 1000, "field differs")
    require(re.fullmatch(r"[0-9a-f]{64}", result["noise_field_sha256"]) is not None, "field hash")
    require(result["bootstrap_replicates"] == 5000, "bootstrap count differs")
    require(
        result["model_checkpoint_sha256"] == reference["afe_chain"]["model_checkpoint_sha256"],
        "checkpoint hashes differ",
    )
    require(result["nstdb_sha256"] == reference["nstdb_sha256"], "NSTDB hashes differ")
    require(result["assignments"] == reference["assignments"], "assignments differ from reference")
    require(result["max_raw_prediction_repeat_error"] <= 1e-5, "raw predictions differ")
    require(result["max_pooled_snr_error_db"] <= 1e-3, "SNR differs")

    ref_rows = {
        (r["assignment_seed"], r["source"], r["model_seed"]): r
        for r in reference["assignment_results"]
    }
    ref_hashes = {
        (r["assignment_seed"], r["source"], r["model_seed"]): r["assignment_sha256"]
        for r in reference["assignment_results"]
    }
    rows = result["condition_results"]
    keys = [
        (r["amplifier_input_noise_rms_uv"], r["assignment_seed"], r["source"], r["model_seed"])
        for r in rows
    ]
    require(len(keys) == len(set(keys)) == 225, "duplicate or missing rows")
    require(set(keys) == set(product(LEVELS, ASSIGNMENTS, SOURCES, MODELS)), "grid differs")
    require(set(ref_hashes) == set(product(ASSIGNMENTS, SOURCES, MODELS)), "reference grid")
    zero = {
        (r["assignment_seed"], r["source"], r["model_seed"]): r
        for r in rows if r["amplifier_input_noise_rms_uv"] == 0
    }
    for row in rows:
        key = row["assignment_seed"], row["source"], row["model_seed"]
        require(row["assignment_sha256"] == ref_hashes[key], "assignment hash differs")
        require(row["valid_bootstrap_replicates"] == 5000, "invalid bootstrap count")
        require(abs(row["achieved_pooled_snr_db"] - 12) <= 1e-3, "SNR differs")
        for field in ("adc_clipped_fraction_clean", "adc_clipped_fraction_noisy"):
            require(0 <= row[field] <= 1, "invalid clipping fraction")
        ref_row = ref_rows[key]
        for metric in ("auroc", "macro_f1"):
            interaction = row[f"{metric}_interaction_pp"]
            reference_interaction = zero[key][f"{metric}_interaction_pp"]
            close(reference_interaction, ref_row[f"{metric}_interaction_pp"])
            close(row[f"{metric}_change_vs_zero_noise_pp"], interaction - reference_interaction)
            point = row[f"{metric}_change_vs_zero_noise_pp"]
            low, high = row[f"{metric}_change_vs_zero_noise_ci95_pp"]
            require(
                all(math.isfinite(v) for v in (point, low, high)) and low <= high,
                "invalid interval",
            )
            if row["amplifier_input_noise_rms_uv"] == 0:
                require(point == low == high == 0, "zero reference differs")
    summaries = result["summaries_by_level"]
    require([r["amplifier_input_noise_rms_uv"] for r in summaries] == LEVELS, "summary levels")
    for summary in summaries:
        level = summary["amplifier_input_noise_rms_uv"]
        selected = [r for r in rows if r["amplifier_input_noise_rms_uv"] == level]
        points = [r["auroc_change_vs_zero_noise_pp"] for r in selected]
        intervals = [r["auroc_change_vs_zero_noise_ci95_pp"] for r in selected]
        require(summary["condition_count"] == 45, "summary count")
        close(summary["mean_auroc_change_vs_zero_noise_pp"], mean(points))
        close(summary["range_auroc_change_vs_zero_noise_pp"][0], min(points))
        close(summary["range_auroc_change_vs_zero_noise_pp"][1], max(points))
        close(
            summary["mean_macro_f1_change_vs_zero_noise_pp"],
            mean(r["macro_f1_change_vs_zero_noise_pp"] for r in selected),
        )
        require(
            summary["auroc_change_intervals_excluding_zero"]
            == sum(low > 0 or high < 0 for low, high in intervals),
            "zero count",
        )
        require(
            summary["auroc_change_intervals_outside_approx_margin"]
            == sum(low < -0.853 or high > 0.853 for low, high in intervals),
            "margin count",
        )
        for field in ("clean", "noisy"):
            close(
                summary[f"max_adc_clipped_fraction_{field}"],
                max(r[f"adc_clipped_fraction_{field}"] for r in selected),
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    args = parser.parse_args()
    audit(
        json.loads(args.results.read_text(encoding="utf-8")),
        json.loads(args.reference.read_text(encoding="utf-8")),
    )
    print("Verified 225 amplifier-input noise contrasts and their summaries.")


if __name__ == "__main__":
    main()
