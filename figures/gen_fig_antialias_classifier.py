"""Plot paired patient-bootstrap AUROC changes versus native 100 Hz references."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparisons", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.comparisons.open(newline="", encoding="utf-8") as stream:
        rows = [
            row
            for row in csv.DictReader(stream)
            if row["comparison"] == "condition_vs_native_100hz_reference"
        ]

    scenarios = [("clean", "Clean PTB-XL"), ("tone60", "Synthetic 60 Hz differential tone")]
    markers = {0: "o", 1: "s", 2: "^"}
    colors = {0: "#1f77b4", 1: "#ff7f0e", 2: "#2ca02c"}
    fig, axes = plt.subplots(1, 2, figsize=(14, 7), sharex=True)
    for axis, (scenario, title) in zip(axes, scenarios, strict=True):
        subset = [row for row in rows if row["scenario"] == scenario]
        names = list(dict.fromkeys(row["condition"] for row in subset))
        reference_margins = [float(row["relative_1pct_margin_pp"]) for row in subset]
        margin = float(np.mean(reference_margins))
        axis.axvspan(-margin, margin, color="#e8e8e8", zorder=0, label="Approx. relative 1% margin")
        axis.axvline(0, color="black", linewidth=1)
        for index, name in enumerate(names):
            for model_seed in (0, 1, 2):
                row = next(
                    row
                    for row in subset
                    if row["condition"] == name and int(row["model_seed"]) == model_seed
                )
                y = index + (model_seed - 1) * 0.17
                low = float(row["ci95_low_pp"])
                high = float(row["ci95_high_pp"])
                point = float(row["delta_auroc_pp"])
                axis.plot([low, high], [y, y], color=colors[model_seed], linewidth=1.4)
                axis.scatter(
                    point,
                    y,
                    marker=markers[model_seed],
                    color=colors[model_seed],
                    s=30,
                    label=f"Seed {model_seed}" if index == 0 else None,
                    zorder=3,
                )
        axis.set_yticks(
            range(len(names)), [name.replace("clean_", "").replace("tone60_", "") for name in names]
        )
        axis.invert_yaxis()
        axis.set_title(title)
        axis.axvline(margin, color="gray", linestyle="--", linewidth=0.8)
        axis.axvline(-margin, color="gray", linestyle="--", linewidth=0.8)
        axis.grid(axis="x", alpha=0.2)
        axis.legend(loc="lower right", fontsize=8)

    axes[0].set_ylabel("500 Hz condition decimated to 100 Hz")
    fig.supxlabel(
        "Paired macro-AUROC change vs matched native 100 Hz reference (percentage points)"
    )
    fig.suptitle("Anti-alias filter comparison; paired patient-cluster 95% CIs")
    fig.tight_layout(rect=(0, 0.03, 1, 0.9))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
