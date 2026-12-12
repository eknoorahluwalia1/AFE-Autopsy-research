"""Plot recorded-noise classifier changes across SNRs and NSTDB assignments."""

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
}
SOURCE_COLORS = {
    "bw": "#0072B2",
    "em": "#D55E00",
    "ma": "#009E73",
}
SOURCE_MARKERS = {"bw": "o", "em": "s", "ma": "^"}
SOURCE_STYLES = {"bw": "-", "em": "--", "ma": ":"}


def make_figure(results_path: Path, output_stem: Path) -> tuple[Path, Path]:
    result = json.loads(results_path.read_text(encoding="utf-8"))
    seeds = [int(seed) for seed in result["model_seeds"]]
    snr_levels = [float(snr) for snr in result["target_pooled_snr_db"]]
    rows = result["condition_summaries_by_model_seed"]
    summaries = {
        (row["source"], float(row["target_pooled_snr_db"]), int(row["model_seed"])): row
        for row in rows
    }
    detailed = result["assignment_results"]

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
            "lines.linewidth": 1.7,
            "lines.markersize": 4.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, axes = plt.subplots(
        1, len(seeds), figsize=(7.0, 3.2), sharey=True, squeeze=False
    )
    axes = axes[0]
    for axis, model_seed in zip(axes, seeds, strict=True):
        margins = [
            row["relative_1pct_margin_pp"]
            for row in detailed
            if int(row["model_seed"]) == model_seed
        ]
        margin_pp = float(np.mean(margins))
        axis.axhspan(-margin_pp, margin_pp, color="#E9ECEF", zorder=0)
        axis.axhline(0, color="#555555", linewidth=0.8, zorder=1)
        axis.axhline(margin_pp, color="#8A8A8A", linestyle=":", linewidth=0.8)
        axis.axhline(-margin_pp, color="#8A8A8A", linestyle=":", linewidth=0.8)

        for source in result["sources"]:
            means = []
            lower_errors = []
            upper_errors = []
            for snr_db in snr_levels:
                row = summaries[(source, snr_db, model_seed)]
                mean = float(row["mean_assignment_drop_pp"])
                lower, upper = row["assignment_range_drop_pp"]
                means.append(mean)
                lower_errors.append(mean - float(lower))
                upper_errors.append(float(upper) - mean)
            axis.errorbar(
                snr_levels,
                means,
                yerr=np.asarray([lower_errors, upper_errors]),
                color=SOURCE_COLORS[source],
                marker=SOURCE_MARKERS[source],
                linestyle=SOURCE_STYLES[source],
                capsize=2.5,
                label=SOURCE_LABELS[source],
                zorder=3,
            )
        axis.set_title(f"Model seed {model_seed}")
        axis.set_xticks(snr_levels, [f"{snr:g}" for snr in snr_levels])
        axis.set_xlabel("Pooled SNR (dB)")
        axis.set_ylim(-3.7, 1.1)
        axis.grid(axis="y")
        axis.grid(axis="x", visible=False)

    axes[0].set_ylabel("Δ macro AUROC vs. clean (pp)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.93))
    fig.suptitle("Recorded-noise classifier response across SNRs", y=1.03, fontsize=11)
    fig.text(
        0.5,
        0.015,
        "Points average five assignments; bars show min–max (not confidence intervals); " +
        "shading marks the ±1% margin.",
        ha="center",
        va="bottom",
        fontsize=7.5,
    )
    fig.subplots_adjust(left=0.09, right=0.99, top=0.79, bottom=0.24, wspace=0.08)

    pdf_path = output_stem.with_suffix(".pdf")
    png_path = output_stem.with_suffix(".png")
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf_path)
    fig.savefig(png_path)
    plt.close(fig)
    return pdf_path, png_path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results",
        type=Path,
        default=root / "analysis/recorded_noise_robustness_patient_bootstrap.json",
    )
    parser.add_argument(
        "--output-stem",
        type=Path,
        default=root / "figures/recorded_noise_snr_assignment_robustness",
    )
    args = parser.parse_args()
    for path in make_figure(args.results, args.output_stem):
        print(path)


if __name__ == "__main__":
    main()