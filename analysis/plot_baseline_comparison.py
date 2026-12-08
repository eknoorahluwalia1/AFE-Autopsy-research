"""Render the recorded PTB-XL fold-10 baseline comparison metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize

ROOT = Path(__file__).resolve().parents[1]
METRICS_PATH = Path(__file__).with_name("baseline_comparison_metrics.json")
DEFAULT_OUTPUT_DIR = ROOT / "figures"


def load_metrics(path: Path) -> dict:
    with path.open(encoding="utf-8") as metrics_file:
        data = json.load(metrics_file)

    metadata = data["metadata"]
    expected_classes = metadata["class_order"]
    if not data["methods"]:
        raise ValueError("metrics file must contain at least one method")
    for method in data["methods"]:
        if set(method["class_auroc"]) != set(expected_classes):
            raise ValueError(f"{method['label']} has an incomplete per-class AUROC set")
        if method["seed_count"] == 1 and (
            method["macro_auroc"]["sd"] is not None
            or method["macro_f1"]["sd"] is not None
        ):
            raise ValueError(f"{method['label']} has no seed spread, so its SD must be null")
    return data


def plot_comparison(data: dict, output_dir: Path) -> tuple[Path, Path]:
    metadata = data["metadata"]
    methods = data["methods"]
    labels = [method["label"] for method in methods]
    y_positions = np.arange(len(methods))[::-1]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 11,
            "axes.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig = plt.figure(figsize=(11.2, 7.3), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=(1.1, 1.25))
    auroc_axis = fig.add_subplot(grid[0, 0])
    f1_axis = fig.add_subplot(grid[0, 1])
    class_axis = fig.add_subplot(grid[1, :])

    fig.suptitle(
        "PTB-XL fold-10 baseline comparison",
        fontsize=15,
        fontweight="bold",
        x=0.02,
        ha="left",
    )

    def draw_metric(axis: plt.Axes, metric: str, title: str, x_limits: tuple[float, float]) -> None:
        for y, method in zip(y_positions, methods, strict=True):
            value = method[metric]
            spread = value["sd"]
            axis.errorbar(
                value["mean"],
                y,
                xerr=spread,
                fmt="o",
                color=method["color"],
                markersize=6,
                capsize=3 if spread is not None else 0,
                linewidth=1.5,
                elinewidth=1.5,
                zorder=3,
            )
            text = (
                f"{value['mean']:.3f} ± {spread:.3f}"
                if spread is not None
                else f"{value['mean']:.3f} (one run)"
            )
            label_x = value["mean"] + (spread or 0.0) + 0.002
            axis.text(
                label_x,
                y,
                text,
                va="center",
                fontsize=8,
                color="#333333",
            )

        axis.set_title(title, loc="left", fontweight="bold", pad=9)
        axis.set_xlim(*x_limits)
        axis.set_ylim(-0.6, len(methods) - 0.4)
        axis.set_yticks(y_positions, labels)
        axis.set_xlabel("Score (axis starts above zero)")
        axis.grid(axis="x", color="#D9DDE2", linewidth=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(axis="y", length=0, pad=7)

    draw_metric(auroc_axis, "macro_auroc", "Macro AUROC", (0.78, 0.94))
    draw_metric(f1_axis, "macro_f1", "Macro F1", (0.55, 0.76))

    class_order = metadata["class_order"]
    matrix = np.array(
        [[method["class_auroc"][class_name] for class_name in class_order] for method in methods]
    )
    image = class_axis.imshow(
        matrix,
        cmap="cividis",
        norm=Normalize(vmin=0.70, vmax=0.92),
        aspect="auto",
    )
    class_axis.set_title("Per-class AUROC", loc="left", fontweight="bold", pad=9)
    class_axis.set_xticks(np.arange(len(class_order)), class_order)
    class_axis.set_yticks(np.arange(len(methods)), labels)
    class_axis.tick_params(axis="both", length=0, pad=7)
    class_axis.set_xticks(np.arange(-0.5, len(class_order), 1), minor=True)
    class_axis.set_yticks(np.arange(-0.5, len(methods), 1), minor=True)
    class_axis.grid(which="minor", color="white", linewidth=2)
    class_axis.tick_params(which="minor", bottom=False, left=False)
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            color = "white" if matrix[row, col] < 0.79 else "#202020"
            class_axis.text(
                col,
                row,
                f"{matrix[row, col]:.3f}",
                ha="center",
                va="center",
                fontsize=8,
                color=color,
            )
    colorbar = fig.colorbar(image, ax=class_axis, fraction=0.025, pad=0.018)
    colorbar.set_label("AUROC (scale: 0.70–0.92)", rotation=90, labelpad=10)
    colorbar.set_ticks([0.70, 0.80, 0.90])

    fig.text(
        0.02,
        -0.025,
        (
            f"PTB-XL 1.0.3 · lead {metadata['lead']} · {metadata['sampling_rate_hz']} Hz · "
            f"official fold {metadata['test_fold']} · n={metadata['test_records']:,}. "
            "Error bars show population SD across 3 seeds; DSP is one deterministic run. "
            "Seed SD is not patient- or split-level uncertainty. One lead and one test fold; "
            "descriptive pilot, not clinical performance or a hardware-cost analysis."
        ),
        ha="left",
        va="top",
        fontsize=8,
        color="#4C5661",
        wrap=True,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / "ptbxl_fold10_baseline_comparison.png"
    pdf_path = output_dir / "ptbxl_fold10_baseline_comparison.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return png_path, pdf_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=METRICS_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    data = load_metrics(args.metrics)
    for path in plot_comparison(data, args.output_dir):
        print(path.resolve())


if __name__ == "__main__":
    main()
