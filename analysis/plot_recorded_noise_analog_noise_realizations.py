"""Plot independent ADC-input-noise field results and conditional intervals."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output-stem", type=Path, required=True)
    args = parser.parse_args()
    result = json.loads(args.results.read_text(encoding="utf-8"))
    fields = result["realization_summaries"]
    summary = result["between_realization_summary"]
    rows = result["paired_condition_results"]
    seeds = [field["seed"] for field in fields]
    if len(seeds) != 5 or len(set(seeds)) != 5 or len(rows) != 225:
        raise ValueError("expected five fields and 225 paired conditions")
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), layout="constrained")
    means = [field["mean_auroc_change_vs_zero_noise_pp"] for field in fields]
    y = np.arange(5)
    axes[0].plot(means, y, "o", color="#0072B2", label="Mean of 45 contrasts")
    center = summary["mean_auroc_change_vs_zero_noise_pp"]
    low, high = summary["student_t_ci95_pp"]
    axes[0].plot([low, high], [5.3, 5.3], color="#009E73", linewidth=2)
    axes[0].plot(center, 5.3, "D", color="#009E73", label="Mean and 95% t interval")
    axes[0].set_yticks([*y, 5.3], [*(str(seed) for seed in seeds), "Across fields"])
    axes[0].invert_yaxis()
    axes[0].set_title("A. Field means")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1, frameon=False)
    for index, seed in enumerate(seeds):
        intervals = np.asarray([
            row["auroc_interaction_change_vs_zero_noise_ci95_pp"]
            for row in rows if row["noise_seed"] == seed
        ])
        points = [row["auroc_interaction_change_vs_zero_noise_pp"]
                  for row in rows if row["noise_seed"] == seed]
        if len(points) != 45:
            raise ValueError(f"expected 45 contrasts for {seed}")
        axes[1].plot([intervals[:, 0].min(), intervals[:, 1].max()], [index] * 2,
                     color="#56B4E9", linewidth=2,
                     label="CI endpoint range" if index == 0 else None)
        axes[1].plot([min(points), max(points)], [index] * 2, color="#0072B2", linewidth=3,
                     label="Point estimate range" if index == 0 else None)
    axes[1].set_yticks(y, [str(seed) for seed in seeds])
    axes[1].invert_yaxis()
    axes[1].set_title("B. Conditional patient intervals")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1, frameon=False)
    for axis in axes:
        axis.axvline(0, color="0.4", linestyle="--", linewidth=0.9)
        axis.grid(axis="x", alpha=0.18)
        axis.set_xlabel("Change in AUROC interaction vs 0 µV (pp)")
    for bound in (-0.853, 0.853):
        axes[1].axvline(bound, color="#D55E00", linestyle=":", linewidth=1)
    args.output_stem.parent.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        fig.savefig(args.output_stem.with_suffix(f".{extension}"), dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
