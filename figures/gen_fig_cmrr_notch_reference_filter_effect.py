"""Plot standalone notch effects on recorded PTB-XL reference signals."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/cmrr_notch_reference_filter_effect/summary.json"
OUTPUT_STEM = ROOT / "figures/cmrr_notch_reference_filter_effect"
FILTERS = {
    "notch_50hz_vs_clean": ("50 Hz notch", "#0072B2", "o", -0.12),
    "notch_60hz_vs_clean": ("60 Hz notch", "#D55E00", "s", 0.12),
}


def make_figure(payload: dict[str, Any]) -> tuple[Path, Path]:
    seeds = sorted(payload["seeds"], key=int)
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "legend.frameon": False,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.18,
            "grid.linestyle": "-",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    figure, axes = plt.subplots(1, 2, figsize=(8.2, 3.45), sharey=True)
    base_y = np.arange(len(seeds), dtype=float)

    for comparison, (label, color, marker, offset) in FILTERS.items():
        estimates = []
        lowers = []
        uppers = []
        f1_deltas = []
        for seed in seeds:
            row = payload["seeds"][seed]["comparisons"][comparison]
            estimates.append(float(row["delta_auroc_pp"]))
            lowers.append(float(row["ci95_low_pp"]))
            uppers.append(float(row["ci95_high_pp"]))
            f1_deltas.append(float(row["delta_macro_f1_pp"]))

        y = base_y + offset
        estimate_array = np.asarray(estimates)
        axes[0].errorbar(
            estimate_array,
            y,
            xerr=np.asarray(
                [estimate_array - np.asarray(lowers), np.asarray(uppers) - estimate_array]
            ),
            color=color,
            marker=marker,
            linestyle="none",
            capsize=2.5,
            elinewidth=1.0,
            markersize=5,
            label=label,
            zorder=3,
        )
        axes[1].plot(
            f1_deltas,
            y,
            color=color,
            marker=marker,
            linestyle="none",
            markersize=5,
            label=label,
            zorder=3,
        )

    axes[0].axvline(0.0, color="#444444", linewidth=0.8)
    axes[1].axvline(0.0, color="#444444", linewidth=0.8)
    axes[0].set_xlim(-0.115, 0.14)
    axes[1].set_xlim(-0.46, 0.17)
    axes[0].set_xlabel("Macro AUROC change (pp)")
    axes[1].set_xlabel("Macro F1 change (pp)")
    axes[0].set_title("Macro AUROC")
    axes[1].set_title("Macro F1")
    axes[0].set_ylabel("Fixed model seed")
    axes[0].set_yticks(base_y, [f"{seed}" for seed in seeds])
    axes[0].invert_yaxis()
    for axis in axes:
        axis.grid(axis="x")
        axis.grid(axis="y", visible=False)

    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02))
    figure.suptitle("Standalone notches on recorded ECG references", y=1.12)
    figure.text(
        0.5,
        -0.025,
        "Deltas compare each notch with the same-quantized no-notch reference. "
        "AUROC bars are pointwise 95% paired patient-cluster bootstrap intervals; "
        "F1 shows point estimates only. Intervals are unadjusted.",
        ha="center",
        va="top",
        fontsize=7.3,
    )
    figure.subplots_adjust(left=0.09, right=0.99, top=0.78, bottom=0.25, wspace=0.28)

    OUTPUT_STEM.parent.mkdir(parents=True, exist_ok=True)
    png_path = OUTPUT_STEM.with_suffix(".png")
    pdf_path = OUTPUT_STEM.with_suffix(".pdf")
    figure.savefig(png_path)
    figure.savefig(pdf_path)
    plt.close(figure)
    return png_path, pdf_path


def main() -> None:
    payload = json.loads(RESULTS.read_text(encoding="utf-8"))
    for path in make_figure(payload):
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
