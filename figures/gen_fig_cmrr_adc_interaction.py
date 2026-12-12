"""Generate the patient-cluster interval figure for the primary interaction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


def load_results(path: Path) -> tuple[list[int], dict[int, dict[str, Any]]]:
    """Load the per-seed primary interaction estimates and intervals."""
    summary = json.loads(path.read_text(encoding="utf-8"))
    results = summary["results_by_model_seed"]
    seeds = sorted(int(seed) for seed in results)
    if not seeds:
        raise ValueError("summary contains no model-seed results")

    estimates = {}
    for seed in seeds:
        item = results[str(seed)]["primary_8_vs_16_difference_in_differences"]
        point = float(item["difference_pp"])
        lower, upper = (float(value) for value in item["ci95_pp"])
        if not lower <= point <= upper:
            raise ValueError(f"seed {seed} point estimate is outside its interval")
        estimates[seed] = {"point": point, "lower": lower, "upper": upper}
    return seeds, estimates


def plot(summary_path: Path, output_prefix: Path) -> tuple[Path, Path]:
    """Write vector PDF and 300 DPI PNG versions of the primary contrast."""
    seeds, estimates = load_results(summary_path)
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.frameon": False,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    colors = ["#0072B2", "#E76F51", "#2A9D8F"]
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    positions = np.arange(len(seeds))
    for position, seed in zip(positions, seeds, strict=True):
        estimate = estimates[seed]
        point = estimate["point"]
        errors = np.array(
            [[point - estimate["lower"]], [estimate["upper"] - point]]
        )
        ax.errorbar(
            point,
            position,
            xerr=errors,
            fmt="o",
            color=colors[position % len(colors)],
            ecolor=colors[position % len(colors)],
            capsize=3,
            markersize=5,
            linewidth=1.5,
            zorder=3,
        )

    ax.axvline(0, color="#666666", linestyle="--", linewidth=1, zorder=1)
    ax.set_yticks(positions, [f"Seed {seed}" for seed in seeds])
    ax.invert_yaxis()
    ax.set_xlabel("Difference-in-differences (percentage points)")
    ax.set_title("8-bit vs 16-bit interaction")
    ax.grid(axis="x", alpha=0.18, linewidth=0.7)
    ax.text(
        0.01,
        -0.25,
        "Points and pointwise 95% paired patient-cluster intervals; same fold-10 patients.",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7,
        color="#444444",
    )

    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    pdf_path = output_prefix.with_suffix(".pdf")
    png_path = output_prefix.with_suffix(".png")
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    return pdf_path, png_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output-prefix", type=Path, required=True)
    args = parser.parse_args()
    for path in plot(args.summary, args.output_prefix):
        print(f"Saved figure to {path}")


if __name__ == "__main__":
    main()
