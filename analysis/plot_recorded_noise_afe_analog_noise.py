"""Plot the recorded-noise AFE interaction across ADC-input noise levels."""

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
    noise_key: str,
    value_key: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    levels = sorted(
        {
            float(row[noise_key])
            for row in rows
            if row["source"] == source and row["model_seed"] == model_seed
        }
    )
    means = []
    lower_errors = []
    upper_errors = []
    for level in levels:
        values = np.asarray(
            [
                float(row[value_key])
                for row in rows
                if row["source"] == source
                and row["model_seed"] == model_seed
                and float(row[noise_key]) == level
            ],
            dtype=np.float64,
        )
        average = float(np.mean(values))
        means.append(average)
        lower_errors.append(average - float(np.min(values)))
        upper_errors.append(float(np.max(values)) - average)
    return (
        np.asarray(levels, dtype=np.float64),
        np.asarray(means, dtype=np.float64),
        np.asarray([lower_errors, upper_errors], dtype=np.float64),
    )


def plot(input_path: Path, png_path: Path, pdf_path: Path) -> None:
    aggregate = json.loads(input_path.read_text(encoding="utf-8"))
    levels = [float(value) for value in aggregate["tested_added_analog_noise_rms_uv"]]
    x_positions = np.arange(len(levels))
    figure, axes = plt.subplots(2, 3, figsize=(15, 8), sharex="row", sharey="row")
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    for column, source in enumerate(SOURCES):
        top = axes[0, column]
        bottom = axes[1, column]
        for model_seed in (0, 1, 2):
            color = colors[model_seed]
            noise_levels, means, errors = _assignment_summary(
                aggregate["shared_bootstrap_interaction_results"],
                source=source,
                model_seed=model_seed,
                noise_key="added_analog_noise_rms_uv",
                value_key="auroc_interaction_pp",
            )
            level_positions = np.asarray([levels.index(value) for value in noise_levels])
            top.errorbar(
                level_positions,
                means,
                yerr=errors,
                color=color,
                marker=SEED_MARKERS[model_seed],
                capsize=3,
                linewidth=1.5,
                label=f"Model seed {model_seed}",
            )

            noise_levels, means, errors = _assignment_summary(
                aggregate["paired_noise_change_results"],
                source=source,
                model_seed=model_seed,
                noise_key="added_analog_noise_rms_uv",
                value_key="auroc_change_vs_zero_noise_pp",
            )
            level_positions = np.asarray([levels.index(value) for value in noise_levels])
            bottom.errorbar(
                level_positions,
                means,
                yerr=errors,
                color=color,
                marker=SEED_MARKERS[model_seed],
                capsize=3,
                linewidth=1.5,
                label=f"Model seed {model_seed}",
            )

        top.set_title(SOURCE_LABELS[source])
        for axis in (top, bottom):
            axis.set_xticks(x_positions)
            axis.set_xticklabels([f"{value:g}" for value in levels])
            axis.axhline(0, color="0.35", linewidth=1, linestyle="--")
            axis.grid(axis="y", color="0.86", linewidth=0.7)
        bottom.axhline(0.853, color="0.55", linewidth=0.8, linestyle=":")
        bottom.axhline(-0.853, color="0.55", linewidth=0.8, linestyle=":")

    axes[0, 0].set_ylabel("AFE interaction (AUROC pp)")
    axes[1, 0].set_ylabel("Interaction change vs 0 µV (pp)")
    for axis in axes[1, :]:
        axis.set_xlabel("Added ADC-input noise (µV RMS, categorical levels)")
    axes[0, 0].legend(frameon=True, fontsize=9)
    figure.suptitle("Recorded-noise interaction with added ADC-input noise", fontsize=15)
    figure.text(
        0.5,
        0.02,
        "Points average five NSTDB window assignments; whiskers show their min–max, not "
        "confidence intervals. Patient-bootstrap intervals are in the aggregate results. "
        "Dotted lines mark ±0.853 pp. Noise is one fixed Gaussian realization, not a "
        "measured component-noise model.",
        ha="center",
        fontsize=9,
    )
    figure.tight_layout(rect=(0, 0.06, 1, 0.94))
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
