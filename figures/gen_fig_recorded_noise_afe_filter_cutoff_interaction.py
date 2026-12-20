"""Plot paired recorded-noise interactions by high-pass cutoff."""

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
SOURCE_COLORS = {"bw": "#0072B2", "em": "#D55E00", "ma": "#009E73"}
SOURCE_MARKERS = {"bw": "o", "em": "s", "ma": "^"}


def make_figure(results_path: Path, output_stem: Path) -> tuple[Path, Path]:
    result = json.loads(results_path.read_text(encoding="utf-8"))
    cutoffs = [float(cutoff) for cutoff in result["highpass_cutoffs_hz"]]
    sources = result["sources"]
    summaries = {
        (row["source"], float(row["highpass_cutoff_hz"])): row
        for row in result["summaries_by_source_and_cutoff"]
    }
    expected_count = len(sources) * len(cutoffs)
    if len(summaries) != expected_count:
        raise ValueError("aggregate is missing a source and cutoff summary")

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
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, axis = plt.subplots(figsize=(6.8, 3.8))
    x = np.arange(len(cutoffs), dtype=float)
    offsets = {"bw": -0.08, "em": 0.0, "ma": 0.08}
    for source in sources:
        rows = [summaries[(source, cutoff)] for cutoff in cutoffs]
        means = np.asarray([row["mean_delta_vs_0p05_pp"] for row in rows])
        ranges = np.asarray([row["delta_point_range_pp"] for row in rows])
        yerr = np.vstack((means - ranges[:, 0], ranges[:, 1] - means))
        if np.any(yerr < -1e-10):
            raise ValueError("a point-estimate range does not contain its mean")
        axis.errorbar(
            x + offsets[source],
            means,
            yerr=np.maximum(yerr, 0),
            fmt=SOURCE_MARKERS[source],
            color=SOURCE_COLORS[source],
            markersize=4.5,
            capsize=2.5,
            elinewidth=0.9,
            linewidth=1.0,
            label=SOURCE_LABELS[source],
            zorder=3,
        )

    axis.axhline(0, color="#444444", linewidth=0.85, zorder=1)
    axis.set_xticks(x, [f"{cutoff:g}" for cutoff in cutoffs])
    axis.set_xlabel("High-pass cutoff (Hz)")
    axis.set_ylabel("Change in noise-by-chain interaction vs 0.05 Hz (AUROC pp)")
    axis.set_title("Recorded-noise AFE interaction across high-pass cutoffs")
    axis.grid(axis="y")
    axis.grid(axis="x", visible=False)
    axis.legend(loc="best")
    fig.text(
        0.5,
        0.012,
        "Points: mean paired change across 5 window assignments × 3 model seeds. "
        "Whiskers: range of the 15 point estimates, not confidence intervals.\n"
        "Patient-bootstrap intervals for each paired contrast are reported in the run note.",
        ha="center",
        va="bottom",
        fontsize=6.8,
    )
    fig.subplots_adjust(left=0.13, right=0.99, top=0.90, bottom=0.23)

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
        default=root / "analysis/recorded_noise_afe_filter_cutoff_interaction.json",
    )
    parser.add_argument(
        "--output-stem",
        type=Path,
        default=root / "figures/recorded_noise_afe_filter_cutoff_interaction",
    )
    args = parser.parse_args()
    for path in make_figure(args.results, args.output_stem):
        print(path)


if __name__ == "__main__":
    main()
