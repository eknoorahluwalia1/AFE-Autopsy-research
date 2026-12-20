"""Plot the shared-patient classifier interaction estimates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

SOURCE_LABELS = {
    "bw": "Baseline wander",
    "em": "Electrode motion",
    "ma": "Muscle artifact",
    "all": "All sources",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output-stem", type=Path, required=True)
    args = parser.parse_args()
    summaries = json.loads(args.results.read_text(encoding="utf-8"))["source_summaries"]
    if [row["source"] for row in summaries] != list(SOURCE_LABELS):
        raise ValueError("unexpected source summaries")
    plt.rcParams.update(
        {"font.size": 10, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False}
    )
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.3), sharey=True, layout="constrained")
    y = np.arange(len(summaries))
    for key, label, color, marker, offset in (
        ("dsp", "DSP", "#0072B2", "o", -0.13),
        ("resnet_mean", "ResNet mean", "#D55E00", "s", 0.13),
    ):
        for index, row in enumerate(summaries):
            estimate = row["interaction"][key]["macro_auroc"]
            point = 100 * estimate["point"]
            low, high = (100 * value for value in estimate["ci95"])
            axes[0].plot([low, high], [index + offset] * 2, color=color, linewidth=1.5)
            axes[0].plot(
                point, index + offset, marker, color=color, label=label if index == 0 else None
            )
    for index, row in enumerate(summaries):
        estimate = row["interaction"]["dsp_minus_resnet"]["macro_auroc"]
        point = 100 * estimate["point"]
        low, high = (100 * value for value in estimate["ci95"])
        axes[1].plot([low, high], [index] * 2, color="#009E73", linewidth=1.5)
        axes[1].plot(point, index, "D", color="#009E73")
    for axis in axes:
        axis.axvline(0, color="0.45", linestyle="--", linewidth=0.9)
        axis.grid(axis="x", alpha=0.18)
        axis.set_xlabel("Macro AUROC interaction (pp)")
    axes[0].set_yticks(y, [SOURCE_LABELS[row["source"]] for row in summaries])
    axes[0].invert_yaxis()
    axes[0].set_title("A. Fixed classifiers")
    axes[1].set_title("B. DSP minus ResNet")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.21), ncol=2, frameon=False)
    args.output_stem.parent.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        fig.savefig(args.output_stem.with_suffix(f".{extension}"), dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
