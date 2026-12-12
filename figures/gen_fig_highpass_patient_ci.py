#!/usr/bin/env python3
"""Regenerate the high-pass patient-bootstrap figure from its aggregate JSON."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]

TARGET_CLASSES = {"MI", "STTC"}
TARGET_COLOR = "#c43c39"
OTHER_COLOR = "#276fbf"


def plot_results(payload: dict[str, Any], path: Path) -> None:
    """Plot class-wise patient-bootstrap intervals for the high-pass sweep."""
    path.parent.mkdir(parents=True, exist_ok=True)
    conditions = payload["conditions"]
    class_names = payload["class_names"]
    figure, axes = plt.subplots(2, 2, figsize=(11, 7), sharey=True)
    for axis, condition in zip(axes.flat, conditions, strict=True):
        metrics = condition["bootstrap"]["mean_of_fixed_model_seeds"]["metrics"]
        points = [metrics[name]["point_drop_pp"] for name in class_names]
        lower = [metrics[name]["ci95_pp"][0] for name in class_names]
        upper = [metrics[name]["ci95_pp"][1] for name in class_names]
        y_positions = np.arange(len(class_names))
        for index, class_name in enumerate(class_names):
            color = TARGET_COLOR if class_name in TARGET_CLASSES else OTHER_COLOR
            axis.errorbar(
                points[index],
                y_positions[index],
                xerr=[
                    [points[index] - lower[index]],
                    [upper[index] - points[index]],
                ],
                fmt="o",
                color=color,
                capsize=2.5,
                markersize=5,
            )
        axis.axvline(0.0, color="#555555", linewidth=0.9, linestyle="--")
        axis.set_title(f"{condition['hp_cutoff_hz']:g} Hz")
        axis.set_yticks(y_positions, class_names)
        axis.grid(axis="x", alpha=0.2)
        axis.set_xlabel("Clean minus filtered AUROC (pp)")

    handles = [
        Line2D([0], [0], color=TARGET_COLOR, marker="o", label="MI / STTC"),
        Line2D([0], [0], color=OTHER_COLOR, marker="o", label="NORM / CD / HYP"),
    ]
    figure.suptitle("High-pass filtering: per-class fold-10 AUROC loss", y=0.99)
    figure.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.93),
        ncol=2,
        frameon=False,
    )
    figure.text(
        0.5,
        0.01,
        "Points and 95% bars summarize the mean effect across three fixed checkpoints; "
        "bars resample patients, not model training.",
        ha="center",
        fontsize=8,
    )
    figure.tight_layout(rect=(0, 0.04, 1, 0.88))
    figure.savefig(path, dpi=300, bbox_inches="tight")
    if path.suffix.lower() == ".png":
        figure.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    summary_path = ROOT / "analysis/highpass_patient_bootstrap.json"
    figure_path = ROOT / "figures/highpass_patient_ci.png"
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    plot_results(payload, figure_path)
    print(f"Saved figure to {figure_path}")


if __name__ == "__main__":
    main()
