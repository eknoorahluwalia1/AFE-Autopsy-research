"""Plot paired recorded-noise AFE interactions by classifier family."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

SOURCES = ("bw", "em", "ma")
SOURCE_LABELS = {
    "bw": "Baseline wander",
    "em": "Electrode motion",
    "ma": "Muscle artifact",
}


def _plot_points_with_intervals(
    axis: plt.Axes,
    x: np.ndarray,
    values: np.ndarray,
    intervals: np.ndarray,
    *,
    color: str,
    marker: str,
    label: str | None = None,
) -> None:
    axis.plot(x, values, marker=marker, color=color, linewidth=1.1, markersize=5, label=label)
    axis.vlines(x, intervals[:, 0], intervals[:, 1], color=color, linewidth=1.0)
    cap_width = 0.045
    axis.hlines(intervals[:, 0], x - cap_width, x + cap_width, color=color, linewidth=1.0)
    axis.hlines(intervals[:, 1], x - cap_width, x + cap_width, color=color, linewidth=1.0)


def plot(input_path: Path, png_path: Path, pdf_path: Path) -> None:
    aggregate = json.loads(input_path.read_text(encoding="utf-8"))
    figure, axes = plt.subplots(2, 3, figsize=(15, 8), sharex="row", sharey="row")

    for column, source in enumerate(SOURCES):
        rows = sorted(
            (row for row in aggregate["classifier_family_results"] if row["source"] == source),
            key=lambda row: row["assignment_seed"],
        )
        x = np.arange(len(rows), dtype=np.float64)
        resnet = np.asarray(
            [row["resnet_family_mean"]["auroc_interaction_pp"] for row in rows],
            dtype=np.float64,
        )
        dsp = np.asarray(
            [row["dsp_single_model"]["auroc_interaction_pp"] for row in rows],
            dtype=np.float64,
        )
        resnet_ci = np.asarray(
            [row["resnet_family_mean"]["auroc_interaction_ci95_pp"] for row in rows],
            dtype=np.float64,
        )
        dsp_ci = np.asarray(
            [row["dsp_single_model"]["auroc_interaction_ci95_pp"] for row in rows],
            dtype=np.float64,
        )
        change = np.asarray(
            [row["resnet_family_minus_dsp"]["auroc_interaction_change_pp"] for row in rows],
            dtype=np.float64,
        )
        change_ci = np.asarray(
            [row["resnet_family_minus_dsp"]["auroc_interaction_change_ci95_pp"] for row in rows],
            dtype=np.float64,
        )

        top = axes[0, column]
        bottom = axes[1, column]
        _plot_points_with_intervals(
            top,
            x - 0.08,
            resnet,
            resnet_ci,
            color="#1769AA",
            label="ResNet mean across 3 fixed seeds",
            marker="D",
        )
        _plot_points_with_intervals(
            top,
            x + 0.08,
            dsp,
            dsp_ci,
            color="#D1495B",
            label="DSP logistic (one fixed model)",
            marker="o",
        )
        _plot_points_with_intervals(
            bottom,
            x,
            change,
            change_ci,
            color="#333333",
            marker="o",
        )

        top.set_title(SOURCE_LABELS[source])
        for axis in (top, bottom):
            axis.set_xticks(x, [str(row["assignment_seed"])[-2:] for row in rows])
            axis.axhline(0, color="0.35", linewidth=1, linestyle="--")
            axis.grid(axis="y", color="0.86", linewidth=0.7)
        bottom.axhline(0.853, color="0.55", linewidth=0.8, linestyle=":")
        bottom.axhline(-0.853, color="0.55", linewidth=0.8, linestyle=":")

    axes[0, 0].set_ylabel("AFE interaction (AUROC pp)")
    axes[1, 0].set_ylabel("ResNet minus DSP interaction (pp)")
    for axis in axes[1, :]:
        axis.set_xlabel("NSTDB assignment seed (last two digits)")
    axes[0, 0].legend(frameon=True, fontsize=8)
    figure.suptitle("Recorded-noise AFE interaction by classifier family", fontsize=15)
    figure.text(
        0.5,
        0.02,
        "Error bars show paired patient-bootstrap 95% intervals for each assignment, "
        "conditional on fixed models and noise waveforms. They do not include model-seed "
        "or independent recording-session variation. Dotted lines mark ±0.853 pp; this "
        "is not a formal equivalence test.",
        ha="center",
        fontsize=9,
    )
    figure.tight_layout(rect=(0, 0.06, 1, 0.94))
    png_path.parent.mkdir(parents=True, exist_ok=True)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(png_path, dpi=300, bbox_inches="tight")
    figure.savefig(pdf_path, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--png", type=Path, required=True)
    parser.add_argument("--pdf", type=Path, required=True)
    args = parser.parse_args()
    plot(args.input, args.png, args.pdf)


if __name__ == "__main__":
    main()
