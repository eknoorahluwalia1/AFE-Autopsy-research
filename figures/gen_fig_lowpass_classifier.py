"""Plot patient-cluster uncertainty for the PTB-XL low-pass classifier sweep."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "analysis" / "lowpass_classifier_patient_ci.json"
OUTPUT = ROOT / "figures" / "ptbxl_lowpass_classifier"


def main() -> None:
    result = json.loads(INPUT.read_text(encoding="utf-8"))
    seeds = [int(value) for value in result["model_seeds"]]
    offsets = np.linspace(-2.0, 2.0, len(seeds))
    colors = ("#0072B2", "#D55E00", "#009E73")
    fig, ax = plt.subplots(figsize=(8.5, 5.4), constrained_layout=True)

    margins = []
    for seed_index, model_seed in enumerate(seeds):
        cutoffs = []
        effects = []
        lower_errors = []
        upper_errors = []
        seed_margins = []
        for condition in result["conditions"]:
            cutoff = float(condition["lp_cutoff_hz"])
            interval = condition["seed_results"][str(model_seed)]
            effect = float(interval["paired_difference_pp"])
            lower, upper = (float(value) for value in interval["ci95_pp"])
            cutoffs.append(cutoff + offsets[seed_index])
            effects.append(effect)
            lower_errors.append(max(0.0, effect - lower))
            upper_errors.append(max(0.0, upper - effect))
            seed_margins.append(float(interval["relative_1_percent_margin_pp"]))
        margins.extend(seed_margins)
        ax.errorbar(
            cutoffs,
            effects,
            yerr=np.asarray([lower_errors, upper_errors]),
            fmt="o",
            color=colors[seed_index],
            capsize=3,
            label=f"Model seed {model_seed}",
        )

    margin = float(np.median(margins))
    ax.axhline(0.0, color="#333333", linewidth=1)
    ax.axhline(margin, color="#777777", linestyle="--", linewidth=1)
    ax.axhline(-margin, color="#777777", linestyle="--", linewidth=1)
    ax.text(
        0.99,
        0.98,
        f"Dashed lines: median +/- 1% clean AUROC ({margin:.2f} pp)",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8,
        color="#555555",
    )
    ax.set_xticks([float(item["lp_cutoff_hz"]) for item in result["conditions"]])
    ax.set_xlabel("Second-order low-pass cutoff (Hz)")
    ax.set_ylabel("Macro AUROC change vs clean (percentage points)")
    ax.set_title("PTB-XL fold-10 classifier sensitivity to low-pass cutoff")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, ncols=3, loc="lower left")
    fig.savefig(OUTPUT.with_suffix(".png"), dpi=180)
    fig.savefig(OUTPUT.with_suffix(".pdf"))
    plt.close(fig)


if __name__ == "__main__":
    main()
