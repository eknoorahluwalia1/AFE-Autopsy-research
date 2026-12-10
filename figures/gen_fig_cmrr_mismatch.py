"""Plot seed-specific patient-bootstrap results for the CMRR/mismatch sweep."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "analysis" / "cmrr_mismatch_patient_bootstrap_100mv.json"
OUTPUT_STEM = ROOT / "figures" / "ptbxl_cmrr_mismatch_100mv"

COLORS = {1_000: "#264653", 10_000: "#2A9D8F", 100_000: "#E76F51"}
MARKERS = {1_000: "o", 10_000: "s", 100_000: "^"}


def main() -> None:
    payload = json.loads(RESULTS.read_text(encoding="utf-8"))
    seeds = payload["seeds"]
    cmrr_values = payload["condition_grid"]["cmrr_db"]
    impedances = payload["condition_grid"]["z_b_ohm"]
    mains_mv = payload["condition_grid"]["mains_amp_v"] * 1_000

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
            "lines.linewidth": 1.6,
            "lines.markersize": 4,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 3.05), sharex=True, sharey=True)
    for seed_index, ax in enumerate(axes):
        seed = str(seed_index)
        result = seeds[seed]
        conditions = result["conditions_vs_clean_and_6bit"]
        adc_drop = (
            result["clean_macro_auroc"] - result["adc_6bit_macro_auroc"]
        ) * 100

        for impedance in impedances:
            point_values = []
            lower_errors = []
            upper_errors = []
            for cmrr in cmrr_values:
                condition = conditions[
                    f"cmrr_{cmrr:g}_z_b_{impedance:g}"
                ]
                point = condition["macro_auroc_drop_vs_clean_pp"]
                lower, upper = condition["drop_vs_clean_ci95"]["ci95_pp"]
                point_values.append(point)
                lower_errors.append(point - lower)
                upper_errors.append(upper - point)

            ax.errorbar(
                cmrr_values,
                point_values,
                yerr=np.asarray([lower_errors, upper_errors]),
                color=COLORS[int(impedance)],
                marker=MARKERS[int(impedance)],
                capsize=2.4,
                elinewidth=0.9,
                markeredgecolor="white",
                markeredgewidth=0.5,
                label=f"Zb = {impedance / 1000:g} kΩ",
                zorder=3,
            )

        ax.axhline(adc_drop, color="#777777", linestyle="--", linewidth=1.2)
        ax.axhline(0, color="#555555", linewidth=0.8)
        ax.set_title(f"Model seed {seed_index}")
        ax.set_xticks(cmrr_values)
        ax.set_xlim(56, 124)
        ax.set_ylim(-0.35, 7.1)
        ax.grid(axis="y")
        ax.grid(axis="x", visible=False)
        ax.text(
            0.98,
            0.96,
            f"6-bit drop = {adc_drop:.2f} pp",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=6.6,
            color="#666666",
        )

    axes[0].set_ylabel("Macro-AUROC drop vs clean (pp)")
    fig.supxlabel("Amplifier CMRR (dB)", y=0.16)
    fig.suptitle(
        f"Fixed-model response to CMRR and electrode mismatch "
        f"({mains_mv:g} mV common-mode mains)",
        y=0.99,
        fontsize=10,
        fontweight="bold",
    )

    legend_handles = [
        Line2D(
            [0],
            [0],
            color=COLORS[impedance],
            marker=MARKERS[impedance],
            markeredgecolor="white",
            linewidth=1.6,
            markersize=4,
            label=f"Zb = {impedance / 1000:g} kΩ",
        )
        for impedance in impedances
    ]
    legend_handles.append(
        Line2D([0], [0], color="#777777", linestyle="--", label="6-bit ADC, 500 Hz")
    )
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=4,
        handlelength=2.0,
        columnspacing=1.5,
    )
    fig.text(
        0.5,
        0.005,
        "Positive drops are worse. Error bars are paired patient-cluster 95% CIs.",
        ha="center",
        fontsize=6.7,
        color="#555555",
    )
    fig.subplots_adjust(left=0.09, right=0.99, top=0.84, bottom=0.31, wspace=0.22)
    OUTPUT_STEM.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_STEM.with_suffix(".pdf"))
    fig.savefig(OUTPUT_STEM.with_suffix(".png"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
