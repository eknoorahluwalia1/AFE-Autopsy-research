"""Plot notch-versus-analog CMRR results across synthetic line frequencies."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/cmrr_notch_frequency_sensitivity_99k/summary.json"
OUTPUT_STEM = ROOT / "figures/cmrr_notch_frequency_sensitivity"
FREQUENCIES_HZ = (49, 50, 51, 59, 60, 61)
COLORS = {50: "#0072B2", 60: "#D55E00"}
MARKERS = {50: "o", 60: "s"}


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
            "lines.linewidth": 1.5,
            "lines.markersize": 5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    figure, axes = plt.subplots(1, len(seeds), figsize=(9.0, 3.5), sharey=True)
    if len(seeds) == 1:
        axes = [axes]

    margins: list[float] = []
    for axis, seed in zip(axes, seeds, strict=True):
        comparisons = payload["seeds"][seed]["comparisons"]
        for frequency_hz in FREQUENCIES_HZ:
            row = comparisons[f"notch_vs_analog80_{frequency_hz}hz"]
            estimate = float(row["delta_auroc_pp"])
            lower = float(row["ci95_low_pp"])
            upper = float(row["ci95_high_pp"])
            margin = float(row["reference_macro_auroc"]) * 1.0
            margins.append(margin)
            nominal_hz = 50 if frequency_hz < 55 else 60
            color = COLORS[nominal_hz]
            axis.errorbar(
                frequency_hz,
                estimate,
                yerr=np.asarray([[estimate - lower], [upper - estimate]]),
                color=color,
                marker=MARKERS[nominal_hz],
                capsize=2.5,
                elinewidth=1.0,
                label=f"{nominal_hz} Hz notch" if frequency_hz == nominal_hz else None,
                zorder=3,
            )
        axis.axhline(0.0, color="#444444", linewidth=0.8)
        axis.set_xticks(FREQUENCIES_HZ)
        axis.set_xlim(48, 62)
        axis.set_title(f"Model seed {seed}")
        axis.set_xlabel("Actual common-mode tone (Hz)")
        axis.grid(axis="y")
        axis.grid(axis="x", visible=False)

    mean_margin = float(np.mean(margins))
    for axis in axes:
        axis.axhspan(-mean_margin, mean_margin, color="#E9ECEF", zorder=0)
        axis.axhline(mean_margin, color="#8A8A8A", linestyle=":", linewidth=0.8)
        axis.axhline(-mean_margin, color="#8A8A8A", linestyle=":", linewidth=0.8)
    axes[0].set_ylabel("Notch minus 80 dB CMRR macro AUROC (pp)")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    figure.suptitle("Digital notch response to line-frequency detuning", y=1.08)
    figure.text(
        0.5,
        -0.015,
        "Points compare a notch centered at nominal 50 or 60 Hz with 80 dB CMRR at the same tone. "
        "Bars are pointwise 95% paired patient-bootstrap intervals; no multiplicity correction. "
        "Shading is the approximate ±1% AUROC margin.",
        ha="center",
        va="top",
        fontsize=7.5,
    )
    figure.subplots_adjust(left=0.08, right=0.99, top=0.78, bottom=0.26, wspace=0.08)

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
