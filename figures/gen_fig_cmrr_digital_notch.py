"""Plot the paired analog CMRR and digital-notch comparisons."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "cmrr_digital_notch_comparison" / "comparisons.csv"
OUTPUT_STEM = ROOT / "figures" / "cmrr_digital_notch_comparison"
SEED_MARKERS = {0: "o", 1: "s", 2: "^"}
ANALOG_COLOR = "#264653"
DIGITAL_COLOR = "#E76F51"
MARGIN_AUROC_PP = 0.85


def _read_results() -> dict[tuple[int, str], dict[str, str]]:
    with RESULTS.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    return {
        (int(row["seed"]), row["comparison"]): row
        for row in rows
    }


def main() -> None:
    rows = _read_results()
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.titleweight": "bold",
            "axes.labelsize": 8,
            "legend.fontsize": 7.5,
            "legend.frameon": False,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.16,
            "grid.linewidth": 0.6,
            "lines.linewidth": 1.5,
            "lines.markersize": 4,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
    comparisons = (
        ("analog_80db_vs_analog_60db", "Analog 80 dB CMRR", ANALOG_COLOR),
        ("digital_notch_vs_analog_60db", "60 Hz digital notch", DIGITAL_COLOR),
    )
    left_rows: list[tuple[str, int, str, str]] = []
    for comparison, label, color in comparisons:
        for seed in (0, 1, 2):
            left_rows.append((comparison, seed, label, color))
    y_values = np.arange(len(left_rows), dtype=float)
    ax = axes[0]
    for y, (comparison, seed, _label, color) in zip(y_values, left_rows, strict=True):
        result = rows[(seed, comparison)]
        point = float(result["delta_auroc_pp"])
        lower = float(result["ci95_low_pp"])
        upper = float(result["ci95_high_pp"])
        ax.errorbar(
            point,
            y,
            xerr=np.asarray([[point - lower], [upper - point]]),
            color=color,
            marker=SEED_MARKERS[seed],
            capsize=2.5,
            elinewidth=0.9,
            markeredgecolor="white",
            markeredgewidth=0.5,
            markersize=4.5,
            zorder=3,
        )
    ax.axvline(0, color="#555555", linewidth=0.8)
    ax.set_yticks(y_values)
    ax.set_yticklabels(
        [f"{label} · seed {seed}" for _, seed, label, _ in left_rows]
    )
    ax.invert_yaxis()
    ax.set_xlim(3.5, 13.8)
    ax.set_xlabel("AUROC improvement over 60 dB CMRR (pp)")
    ax.set_title("A. Mitigation relative to severe analog condition")
    ax.grid(axis="y", visible=False)

    primary = axes[1]
    primary.axvspan(
        -MARGIN_AUROC_PP,
        MARGIN_AUROC_PP,
        color="#D9E2E8",
        alpha=0.45,
        zorder=0,
    )
    primary.axvline(0, color="#555555", linewidth=0.8, zorder=1)
    primary.axvline(
        -MARGIN_AUROC_PP,
        color="#75838D",
        linestyle="--",
        linewidth=0.8,
    )
    primary.axvline(
        MARGIN_AUROC_PP,
        color="#75838D",
        linestyle="--",
        linewidth=0.8,
    )
    primary_y = np.arange(3, dtype=float)
    for y, seed in zip(primary_y, (0, 1, 2), strict=True):
        result = rows[(seed, "digital_notch_vs_analog_80db_primary")]
        point = float(result["delta_auroc_pp"])
        lower = float(result["ci95_low_pp"])
        upper = float(result["ci95_high_pp"])
        primary.errorbar(
            point,
            y,
            xerr=np.asarray([[point - lower], [upper - point]]),
            color=DIGITAL_COLOR,
            marker=SEED_MARKERS[seed],
            capsize=2.5,
            elinewidth=0.9,
            markeredgecolor="white",
            markeredgewidth=0.5,
            markersize=4.5,
            zorder=3,
        )
    primary.set_yticks(primary_y)
    primary.set_yticklabels(["Seed 0", "Seed 1", "Seed 2"])
    primary.invert_yaxis()
    primary.set_xlim(-0.95, 0.95)
    primary.set_xlabel("Digital notch − 80 dB CMRR (pp)")
    primary.set_title("B. Primary comparison")
    primary.grid(axis="y", visible=False)

    method_handles = [
        Line2D([0], [0], color=color, linewidth=1.6, marker="o", label=label)
        for _, label, color in comparisons
    ]
    method_handles.append(
        Patch(
            facecolor="#D9E2E8",
            edgecolor="#75838D",
            label="±1% project AUROC margin",
        )
    )
    fig.legend(
        handles=method_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.055),
        ncol=3,
        handlelength=2.0,
        columnspacing=1.3,
    )
    fig.text(
        0.5,
        0.005,
        "Points and bars are seed-specific paired patient-cluster 95% CIs. "
        "Seeds share fold-10 patients; intervals are not independent.",
        ha="center",
        fontsize=6.7,
        color="#555555",
    )
    fig.subplots_adjust(left=0.18, right=0.99, top=0.86, bottom=0.28, wspace=0.36)
    OUTPUT_STEM.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_STEM.with_suffix(".pdf"))
    fig.savefig(OUTPUT_STEM.with_suffix(".png"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
