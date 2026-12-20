"""Plot amplifier-input noise contrasts and their conditional intervals."""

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
    data = json.loads(args.results.read_text(encoding="utf-8"))
    summaries = data["summaries_by_level"]
    rows = data["condition_results"]
    levels = [r["amplifier_input_noise_rms_uv"] for r in summaries]
    if levels != [0, 1, 4, 16, 20] or len(rows) != 225:
        raise ValueError("unexpected experiment grid")
    plt.rcParams.update(
        {"font.size": 10, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False}
    )
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), layout="constrained")
    axes[0].plot(
        levels,
        [r["mean_auroc_change_vs_zero_noise_pp"] for r in summaries],
        "o-",
        color="#0072B2",
        label="Macro AUROC",
    )
    axes[0].plot(
        levels,
        [r["mean_macro_f1_change_vs_zero_noise_pp"] for r in summaries],
        "s-",
        color="#D55E00",
        label="Macro F1",
    )
    axes[0].axhline(0, color="0.5", linestyle="--", linewidth=0.8)
    axes[0].set_title("A. Mean of 45 contrasts")
    axes[0].set_xlabel("Amplifier-input noise (µV RMS)")
    axes[0].set_ylabel("Interaction change vs 0 µV (pp)")
    axes[0].legend(frameon=False)
    for index, level in enumerate(levels):
        selected = [r for r in rows if r["amplifier_input_noise_rms_uv"] == level]
        if len(selected) != 45:
            raise ValueError("unexpected condition count")
        points = [r["auroc_change_vs_zero_noise_pp"] for r in selected]
        intervals = np.asarray([r["auroc_change_vs_zero_noise_ci95_pp"] for r in selected])
        axes[1].plot(
            [intervals[:, 0].min(), intervals[:, 1].max()],
            [index, index],
            color="#56B4E9",
            linewidth=2,
            label="95% CI endpoint range" if index == 0 else None,
        )
        axes[1].plot(
            [min(points), max(points)],
            [index, index],
            color="#0072B2",
            linewidth=3,
            label="Point estimate range" if index == 0 else None,
        )
    axes[1].set_yticks(range(len(levels)), [f"{v:g}" for v in levels])
    axes[1].invert_yaxis()
    axes[1].set_ylabel("Amplifier-input noise (µV RMS)")
    axes[1].set_xlabel("AUROC interaction change vs 0 µV (pp)")
    axes[1].set_title("B. Conditional intervals")
    axes[1].axvline(0, color="0.5", linestyle="--", linewidth=0.8)
    for bound in (-0.853, 0.853):
        axes[1].axvline(bound, color="#D55E00", linestyle=":", linewidth=1)
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), frameon=False, ncol=1)
    for axis in axes:
        axis.grid(alpha=0.18)
    args.output_stem.parent.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        fig.savefig(args.output_stem.with_suffix(f".{extension}"), dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
