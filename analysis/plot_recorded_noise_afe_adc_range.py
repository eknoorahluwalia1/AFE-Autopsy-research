"""Plot the recorded-noise AFE ADC-range sweep."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

SOURCES = ("bw", "em", "ma")
SOURCE_LABELS = {
    "bw": "Baseline wander",
    "em": "Electrode motion",
    "ma": "Muscle artifact",
}
SEED_MARKERS = {0: "o", 1: "s", 2: "^"}


def _assignment_summary(
    rows: list[dict[str, object]],
    *,
    source: str,
    model_seed: int,
    range_key: str,
    value_key: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    half_ranges = sorted(
        {
            float(row[range_key])
            for row in rows
            if row["source"] == source and row["model_seed"] == model_seed
        }
    )
    means = []
    lower_errors = []
    upper_errors = []
    for half_range_mv in half_ranges:
        values = np.asarray(
            [
                float(row[value_key])
                for row in rows
                if row["source"] == source
                and row["model_seed"] == model_seed
                and float(row[range_key]) == half_range_mv
            ],
            dtype=np.float64,
        )
        average = float(np.mean(values))
        means.append(average)
        lower_errors.append(average - float(np.min(values)))
        upper_errors.append(float(np.max(values)) - average)
    return (
        np.asarray(half_ranges, dtype=np.float64),
        np.asarray(means, dtype=np.float64),
        np.asarray([lower_errors, upper_errors], dtype=np.float64),
    )


def plot(input_path: Path, png_path: Path, pdf_path: Path) -> None:
    aggregate = json.loads(input_path.read_text(encoding="utf-8"))
    interaction_rows = aggregate["assignment_results"]
    change_rows = aggregate["paired_range_change_results"]
    tested_ranges = aggregate["tested_adc_half_ranges_mv"]
    labeled_ranges = {0.625, 1.25, 2.5, 5.0, 10.0, 20.0, 40.0}
    figure, axes = plt.subplots(2, 3, figsize=(15, 8), sharex="row", sharey="row")
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    for column, source in enumerate(SOURCES):
        top = axes[0, column]
        bottom = axes[1, column]
        for model_seed in (0, 1, 2):
            color = colors[model_seed]
            half_ranges, means, errors = _assignment_summary(
                interaction_rows,
                source=source,
                model_seed=model_seed,
                range_key="adc_half_range_mv",
                value_key="auroc_interaction_pp",
            )
            top.errorbar(
                half_ranges,
                means,
                yerr=errors,
                color=color,
                marker=SEED_MARKERS[model_seed],
                capsize=3,
                linewidth=1.5,
                label=f"Model seed {model_seed}",
            )
            half_ranges, means, errors = _assignment_summary(
                change_rows,
                source=source,
                model_seed=model_seed,
                range_key="adc_half_range_mv",
                value_key="auroc_change_vs_5mv_pp",
            )
            bottom.errorbar(
                half_ranges,
                means,
                yerr=errors,
                color=color,
                marker=SEED_MARKERS[model_seed],
                capsize=3,
                linewidth=1.5,
                label=f"Model seed {model_seed}",
            )

        top.set_title(SOURCE_LABELS[source])
        top.axhline(0, color="0.35", linewidth=1, linestyle="--")
        bottom.axhline(0, color="0.35", linewidth=1, linestyle="--")
        bottom.axhline(0.853, color="0.55", linewidth=0.8, linestyle=":")
        bottom.axhline(-0.853, color="0.55", linewidth=0.8, linestyle=":")
        for axis in (top, bottom):
            axis.grid(axis="y", color="0.86", linewidth=0.7)
            axis.set_xscale("log", base=2)
            axis.set_xticks(tested_ranges)
        top.tick_params(axis="x", labelbottom=False)
        bottom.set_xticklabels(
            [f"{value:g}" if value in labeled_ranges else "" for value in tested_ranges],
            fontsize=9,
        )

    axes[0, 0].set_ylabel("AFE interaction (AUROC pp)")
    axes[1, 0].set_ylabel("Interaction change vs ±5 mV (pp)")
    for axis in axes[1, :]:
        axis.set_xlabel("ADC input half-range (mV, log scale)")
    axes[0, 0].legend(frameon=True, fontsize=9)
    figure.suptitle("Recorded-noise interaction across 8-bit ADC ranges", fontsize=15)
    figure.text(
        0.5,
        0.02,
        "Points average five window assignments; whiskers show their min–max, not confidence "
        "intervals. Paired patient-bootstrap intervals are in the aggregate results. "
        "Only selected x ticks are labeled for readability. Dotted lines mark ±0.853 pp.",
        ha="center",
        fontsize=9,
    )
    figure.tight_layout(rect=(0, 0.07, 1, 0.94))
    png_path.parent.mkdir(parents=True, exist_ok=True)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(png_path, dpi=300, bbox_inches="tight")
    figure.savefig(pdf_path, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--png", type=Path, required=True)
    parser.add_argument("--pdf", type=Path, required=True)
    args = parser.parse_args()
    plot(args.input, args.png, args.pdf)


if __name__ == "__main__":
    main()
