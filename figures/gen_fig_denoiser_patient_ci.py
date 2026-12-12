"""Plot patient-bootstrap contrasts for the digital-denoiser H4 follow-up."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = ROOT / "analysis" / "denoiser_patient_bootstrap.json"


def _contrast(result: dict[str, Any], seed: str, name: str) -> dict[str, Any]:
    if seed == "mean":
        return result["mean_across_fixed_seeds"]["contrasts"][name]
    return result["point_estimates_by_seed"][seed]["contrasts"][name]


def render() -> tuple[Path, Path]:
    result = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    seeds = ["0", "1", "2", "mean"]
    labels = ["Seed 0", "Seed 1", "Seed 2", "Mean across fixed seeds"]
    y_positions = np.arange(len(seeds))[::-1]
    colors = ["#477FA8", "#477FA8", "#477FA8", "#C56B32"]
    markers = ["o", "o", "o", "D"]
    panels = [
        (
            "denoised_minus_corrupted_macro_auroc_pp",
            "Denoised − raw high-pass",
            "Change in macro AUROC (percentage points)",
        ),
        (
            "denoised_minus_halfway_macro_auroc_pp",
            "Denoised − halfway point",
            "Excess over 50% gap recovery (percentage points)",
        ),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2), sharey=True)
    for axis, (contrast_name, title, xlabel) in zip(axes, panels, strict=True):
        for index, (seed, y, color, marker) in enumerate(
            zip(seeds, y_positions, colors, markers, strict=True)
        ):
            contrast = _contrast(result, seed, contrast_name)
            estimate = float(contrast["estimate"])
            lower, upper = (float(value) for value in contrast["ci95"])
            axis.errorbar(
                estimate,
                y,
                xerr=np.asarray([[estimate - lower], [upper - estimate]]),
                color=color,
                marker=marker,
                markersize=6,
                capsize=3,
                linewidth=1.6,
                label=labels[index] if index == 3 else None,
                zorder=3,
            )
        axis.axvline(0.0, color="#333333", linewidth=1.0, linestyle="--", zorder=1)
        axis.set_title(title)
        axis.set_xlabel(xlabel)
        axis.grid(axis="x", color="#D9DEE3", linewidth=0.7, zorder=0)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.tick_params(axis="y", length=0)

    axes[0].set_yticks(y_positions, labels)
    axes[0].set_ylabel("Classifier seed")
    axes[0].invert_yaxis()
    axes[0].set_xlim(-0.35, 1.65)
    axes[1].set_xlim(-0.65, 0.8)
    fig.suptitle("Patient-cluster uncertainty for the 1 Hz denoiser pilot", y=1.03)
    fig.text(
        0.5,
        -0.01,
        "Points show paired differences; bars show 95% patient-bootstrap intervals "
        "(10,000 draws, 1,877 fold-10 patients). Positive values in the right panel "
        "support recovery of more than half the clean-to-corrupted AUROC gap.",
        ha="center",
        va="top",
        fontsize=8.5,
    )
    fig.tight_layout(rect=(0, 0.08, 1, 0.96))

    figures_dir = ROOT / "figures"
    png_path = figures_dir / "denoiser_patient_ci.png"
    pdf_path = figures_dir / "denoiser_patient_ci.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


if __name__ == "__main__":
    for output_path in render():
        print(output_path.relative_to(ROOT))
