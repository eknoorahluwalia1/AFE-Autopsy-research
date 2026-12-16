"""Plot patient-cluster intervals for the recorded-noise AFE interaction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

SOURCE_LABELS = {
    "bw": "Baseline wander",
    "em": "Electrode motion",
    "ma": "Muscle artifact",
}
SEED_COLORS = {0: "#0072B2", 1: "#D55E00", 2: "#009E73"}
SEED_MARKERS = {0: "o", 1: "s", 2: "^"}


def make_figure(results_path: Path, output_stem: Path) -> tuple[Path, Path]:
    result = json.loads(results_path.read_text(encoding="utf-8"))
    rows = result["assignment_results"]
    assignment_seeds = [int(seed) for seed in result["assignment_seeds"]]
    model_seeds = [int(seed) for seed in result["model_seeds"]]
    sources = result["sources"]

    if len(rows) != len(assignment_seeds) * len(model_seeds) * len(sources):
        raise ValueError("aggregate does not have one row per source, assignment, and seed")

    mean_clean_auroc = float(np.mean([row["macro_auroc"]["clean"] for row in rows]))
    margin_pp = 100.0 * mean_clean_auroc * 0.01

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 8.5,
            "axes.titlesize": 9,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.5,
            "legend.fontsize": 7.5,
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

    fig, axes = plt.subplots(
        1, len(sources), figsize=(7.15, 3.55), sharey=True, squeeze=False
    )
    axes = axes[0]
    offsets = np.linspace(-0.14, 0.14, len(model_seeds))

    for axis, source in zip(axes, sources, strict=True):
        axis.axhspan(
            -margin_pp,
            margin_pp,
            color="#E9ECEF",
            zorder=0,
            label="Relative 1% margin",
        )
        axis.axhline(0, color="#444444", linewidth=0.85, zorder=1)
        axis.axhline(margin_pp, color="#888888", linestyle=":", linewidth=0.7)
        axis.axhline(-margin_pp, color="#888888", linestyle=":", linewidth=0.7)

        for model_seed, offset in zip(model_seeds, offsets, strict=True):
            seed_rows = [
                row
                for row in rows
                if row["source"] == source
                and int(row["model_seed"]) == model_seed
            ]
            seed_rows.sort(key=lambda row: int(row["assignment_seed"]))
            if [int(row["assignment_seed"]) for row in seed_rows] != assignment_seeds:
                raise ValueError(f"missing assignments for source {source}, seed {model_seed}")

            x = np.arange(1, len(assignment_seeds) + 1, dtype=float) + offset
            y = np.asarray([row["auroc_interaction_pp"] for row in seed_rows], dtype=float)
            intervals = np.asarray(
                [row["auroc_interaction_ci95_pp"] for row in seed_rows], dtype=float
            )
            yerr = np.vstack((y - intervals[:, 0], intervals[:, 1] - y))
            if np.any(yerr < -1e-10):
                raise ValueError("an interval does not contain its point estimate")

            axis.errorbar(
                x,
                y,
                yerr=np.maximum(yerr, 0),
                fmt=SEED_MARKERS[model_seed],
                color=SEED_COLORS[model_seed],
                markersize=4,
                capsize=2,
                elinewidth=0.8,
                markeredgewidth=0.5,
                zorder=3,
            )

        axis.set_title(SOURCE_LABELS[source])
        axis.set_xticks(np.arange(1, len(assignment_seeds) + 1))
        axis.set_xlabel("Noise-window assignment")
        axis.set_ylim(-1.0, 1.0)
        axis.grid(axis="y")
        axis.grid(axis="x", visible=False)

    axes[0].set_ylabel("Δ AFE-chain effect under noise (AUROC pp)")
    seed_handles = [
        Line2D(
            [0],
            [0],
            marker=SEED_MARKERS[seed],
            color=SEED_COLORS[seed],
            linestyle="none",
            markersize=4,
            label=f"Model seed {seed}",
        )
        for seed in model_seeds
    ]
    fig.legend(
        handles=seed_handles,
        loc="upper center",
        ncol=len(model_seeds),
        bbox_to_anchor=(0.5, 0.97),
    )
    fig.suptitle(
        "Recorded-noise interaction with filtering and quantization",
        y=1.04,
        fontsize=10,
    )
    fig.text(
        0.5,
        0.012,
        "Bars: paired 95% patient-cluster intervals (5,000 draws). "
        "Shading: ±1% of mean clean AUROC.\n"
        "Intervals condition on one assignment and model seed; assignments reuse "
        "the same NSTDB recordings.",
        ha="center",
        va="bottom",
        fontsize=6.8,
    )
    fig.subplots_adjust(left=0.10, right=0.995, top=0.82, bottom=0.25, wspace=0.12)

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
        default=root / "analysis/recorded_noise_afe_adc_interaction.json",
    )
    parser.add_argument(
        "--output-stem",
        type=Path,
        default=root / "figures/recorded_noise_afe_adc_interaction",
    )
    args = parser.parse_args()
    for path in make_figure(args.results, args.output_stem):
        print(path)


if __name__ == "__main__":
    main()
