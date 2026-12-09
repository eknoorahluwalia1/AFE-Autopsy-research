"""Validate an ADC bit-depth sweep and render accuracy/cost sensitivity plots."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from adc_cost_model import (
    REFERENCE_BITS,
    REFERENCE_SAMPLE_RATE_HZ,
    adc_cost_proxies,
    pareto_frontier,
)
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SUMMARY = ROOT / "results" / "adc_bit_depth_sweep" / "summary.json"
DEFAULT_METRICS = Path(__file__).with_name("adc_bit_depth_cost_metrics.json")
DEFAULT_FIGURES = ROOT / "figures"
CLASS_ORDER = ("NORM", "MI", "STTC", "CD", "HYP")


def _mean_sd(values: list[float | None]) -> dict[str, float | None]:
    valid = [float(value) for value in values if value is not None]
    return {
        "mean": float(mean(valid)) if valid else None,
        "sd": float(pstdev(valid)) if len(valid) > 1 else (0.0 if valid else None),
    }


def _check_summary_aggregates(condition: dict[str, Any], seeds: list[int]) -> None:
    runs = condition.get("runs", [])
    if [run.get("model_seed") for run in runs] != seeds:
        raise ValueError("condition is missing a model seed or its seed order changed")
    for metric in ("macro_auroc", "macro_f1"):
        recomputed = _mean_sd([run["test"][metric] for run in runs])
        stored = condition["summary_across_model_seeds"][metric]
        for recomputed_key, stored_key in (("mean", "mean"), ("sd", "std")):
            if recomputed[recomputed_key] is None or stored[stored_key] is None:
                raise ValueError(
                    f"{metric} {stored_key} is missing from the per-seed summary"
                )
            if not math.isclose(
                recomputed[recomputed_key],
                stored[stored_key],
                rel_tol=0.0,
                abs_tol=1e-12,
            ):
                raise ValueError(
                    f"{metric} {stored_key} does not match "
                    "the per-seed values in summary.json"
                )
    for run in runs:
        for metric in ("macro_auroc", "macro_f1"):
            value = run["test"][metric]
            if value is not None and not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"invalid {metric} value {value!r}")


def _clean_metric_reference(summary: dict[str, Any], metric: str) -> dict[str, float | None]:
    values = [entry[metric] for entry in summary["clean_reference"].values()]
    return _mean_sd(values)


def load_and_validate_summaries(paths: list[Path]) -> tuple[list[dict], dict]:
    points = []
    source_records = []
    seen_conditions = set()
    class_order = None
    sample_rate_references = {}
    reference_record_ids = None
    reference_seeds = None

    for path in paths:
        summary = json.loads(path.read_text(encoding="utf-8"))
        data = summary["data"]
        if data["test_fold"] != 10:
            raise ValueError(f"{path} is not an official fold-10 evaluation")
        record_ids = data["record_ids"]
        if len(record_ids) != data["records"] or len(set(record_ids)) != len(record_ids):
            raise ValueError(f"{path} has an invalid fold-10 record ID list")

        seeds = [int(seed) for seed in summary["model_seeds"]]
        if not seeds or set(summary["clean_reference"]) != {str(seed) for seed in seeds}:
            raise ValueError(f"{path} has incomplete clean-reference results")
        if reference_record_ids is None:
            reference_record_ids = record_ids
            reference_seeds = seeds
        elif record_ids != reference_record_ids:
            raise ValueError("sample-rate summaries must use the same fold-10 record IDs")
        elif seeds != reference_seeds:
            raise ValueError(
                "sample-rate summaries must use the same model seeds in the same order"
            )
        sample_rate = int(data["sampling_rate"])
        clean = {
            metric: _clean_metric_reference(summary, metric)
            for metric in ("macro_auroc", "macro_f1")
        }
        if sample_rate in sample_rate_references:
            old = sample_rate_references[sample_rate]
            if any(
                not math.isclose(old[metric]["mean"], clean[metric]["mean"], abs_tol=1e-12)
                for metric in clean
            ):
                raise ValueError(f"multiple different clean baselines found at {sample_rate} Hz")
        else:
            sample_rate_references[sample_rate] = clean

        for condition in summary["conditions"]:
            _check_summary_aggregates(condition, seeds)
            afe = condition["afe"]
            bits = int(afe["adc_bits"])
            condition_rate = int(round(float(afe["fs_out"])))
            if condition_rate != sample_rate or int(round(float(afe["analog_fs"]))) != sample_rate:
                raise ValueError("AFE sample rates do not match the matching baseline")
            condition_key = (condition_rate, bits)
            if condition_key in seen_conditions:
                raise ValueError(f"duplicate ADC condition: {bits} bits at {condition_rate} Hz")
            seen_conditions.add(condition_key)

            test_metrics = {
                metric: _mean_sd([run["test"][metric] for run in condition["runs"]])
                for metric in ("macro_auroc", "macro_f1")
            }
            class_scores = {}
            classes = set(condition["runs"][0]["test"]["per_class_auroc"])
            if class_order is None:
                class_order = [name for name in CLASS_ORDER if name in classes]
            if set(class_order) != classes:
                raise ValueError("per-class AUROC class set differs across conditions")
            for class_name in class_order:
                class_scores[class_name] = _mean_sd(
                    [run["test"]["per_class_auroc"][class_name] for run in condition["runs"]]
                )
            point = {
                "adc_bits": bits,
                "sampling_rate_hz": sample_rate,
                **adc_cost_proxies(bits, sample_rate),
                **test_metrics,
                "per_class_auroc": class_scores,
                "clean_reference": clean,
                "within_relative_1pct_clean_auroc": (
                    test_metrics["macro_auroc"]["mean"]
                    >= clean["macro_auroc"]["mean"] * 0.99
                ),
            }
            points.append(point)
        source_records.append(
            {
                "path": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
                "sampling_rate_hz": sample_rate,
                "test_records": data["records"],
                "model_seeds": seeds,
            }
        )

    if len(points) < 2:
        raise ValueError("at least two ADC operating points are needed for cost comparison")
    points.sort(key=lambda point: (point["sampling_rate_hz"], point["adc_bits"]))
    for metric in ("macro_auroc", "macro_f1"):
        for cost_key in ("bit_rate_index", "relative_energy_index"):
            frontier = pareto_frontier(points, metric, cost_key)
            for index, point in enumerate(points):
                point.setdefault("pareto", {}).setdefault(metric, {})[cost_key] = index in frontier

    metrics = {
        "title": "PTB-XL ADC bit-depth cost sensitivity",
        "dataset": "PTB-XL 1.0.3",
        "lead": "II",
        "test_fold": 10,
        "sources": source_records,
        "class_order": class_order,
        "cost_model": {
            "bit_rate_bps": "adc_bits * sample_rate_hz",
            "bit_rate_index": "bit_rate_bps / (16 * 500 Hz)",
            "relative_energy_index": "(sample_rate_hz / 500 Hz) * 2 ** (adc_bits - 16)",
            "energy_assumption": (
                "Conversion energy doubles per added ADC bit and scales linearly with sample rate. "
                "This is a relative sensitivity proxy, not measured power or a component "
                "specification."
            ),
            "excluded_costs": [
                "analog amplifier and filter power",
                "ADC area and monetary cost",
                "digital processing and memory power",
                "real component-specific power data",
            ],
        },
        "acceptance_gate": {
            "metric": "macro_auroc",
            "rule": "at least 99% of the clean mean at the same sample rate",
            "interpretation": "relative 1% margin, applied separately at each sample rate",
        },
        "points": points,
    }
    return points, metrics


def render_figure(points: list[dict], metrics: dict, output_dir: Path) -> tuple[Path, Path]:
    unique_bits = sorted({point["adc_bits"] for point in points})
    rates = sorted({point["sampling_rate_hz"] for point in points})
    marker_cycle = ("o", "^", "s", "D")
    rate_markers = {
        rate: marker_cycle[index % len(marker_cycle)]
        for index, rate in enumerate(rates)
    }
    cmap = plt.get_cmap("viridis")
    norm = Normalize(vmin=min(unique_bits), vmax=max(unique_bits) or 1)
    colors = {bits: cmap(norm(bits)) for bits in unique_bits}
    metric_names = ("macro_auroc", "macro_f1")
    cost_settings = (
        ("bit_rate_index", "ADC output bit rate", False),
        ("relative_energy_index", "Relative conversion-energy proxy", True),
    )

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.titlesize": 10,
            "axes.labelsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig = plt.figure(figsize=(11.2, 9.0), layout="constrained")
    grid = fig.add_gridspec(3, 2, height_ratios=(1.0, 1.0, 1.15))
    axes = [[fig.add_subplot(grid[row, col]) for col in range(2)] for row in range(2)]
    heatmap_axis = fig.add_subplot(grid[2, :])
    fig.suptitle(
        "ADC bit depth: fold-10 performance and relative cost",
        fontsize=14,
        fontweight="bold",
        x=0.02,
        ha="left",
    )

    for row, metric in enumerate(metric_names):
        for col, (cost_key, cost_title, logarithmic) in enumerate(cost_settings):
            axis = axes[row][col]
            for point in points:
                x_value = point[cost_key]
                y_value = point[metric]["mean"]
                y_error = point[metric]["sd"]
                axis.errorbar(
                    x_value,
                    y_value,
                    yerr=y_error,
                    fmt=rate_markers[point["sampling_rate_hz"]],
                    color=colors[point["adc_bits"]],
                    markersize=5.5,
                    capsize=2.5,
                    linewidth=1.1,
                    zorder=3,
                )
                rate = point["sampling_rate_hz"]
                bit_depth = point["adc_bits"]
                offsets_100hz = {6: (4, 5), 8: (4, 8), 10: (4, 16), 12: (4, 24), 16: (4, 7)}
                label_offset = (
                    offsets_100hz.get(bit_depth, (4, 5))
                    if len(rates) > 1 and rate == rates[0]
                    else (4, 5)
                )
                axis.annotate(
                    f"{point['adc_bits']}b",
                    (x_value, y_value),
                    xytext=label_offset,
                    textcoords="offset points",
                    fontsize=7,
                    color="#30343B",
                )

            frontier_indices = sorted(
                pareto_frontier(points, metric, cost_key),
                key=lambda index: points[index][cost_key],
            )
            if frontier_indices:
                axis.plot(
                    [points[index][cost_key] for index in frontier_indices],
                    [points[index][metric]["mean"] for index in frontier_indices],
                    color="#30343B",
                    linewidth=1.0,
                    zorder=2,
                )

            line_styles = ("--", ":")
            for rate in rates:
                reference = next(
                    point["clean_reference"][metric]["mean"]
                    for point in points
                    if point["sampling_rate_hz"] == rate
                )
                label = f"clean {rate} Hz" if len(rates) > 1 else "clean reference"
                axis.axhline(
                    reference,
                    color="#4C5661",
                    linestyle=line_styles[0],
                    linewidth=0.9,
                    label=label,
                )
                axis.axhline(
                    reference * 0.99,
                    color="#8C959F",
                    linestyle=line_styles[1],
                    linewidth=0.9,
                    label=(f"99% of clean {rate} Hz" if len(rates) > 1 else "99% of clean"),
                )

            axis.set_xscale("log" if logarithmic else "linear")
            axis.set_xlabel(
                f"{cost_title} (relative to {REFERENCE_BITS}b at "
                f"{REFERENCE_SAMPLE_RATE_HZ} Hz)"
            )
            axis.set_ylabel("Mean score")
            metric_title = "Macro AUROC" if metric == "macro_auroc" else "Macro F1"
            axis.set_title(
                f"{metric_title} vs {cost_title}",
                loc="left",
                fontweight="bold",
            )
            if logarithmic:
                low = min(point[cost_key] for point in points)
                high = max(point[cost_key] for point in points)
                axis.set_xlim(low / 1.8, high * 1.8)
            else:
                low = min(point[cost_key] for point in points)
                high = max(point[cost_key] for point in points)
                pad = max((high - low) * 0.12, 0.025)
                axis.set_xlim(max(0.0, low - pad), high + pad)
            values = [point[metric]["mean"] for point in points]
            values.extend(
                point["clean_reference"][metric]["mean"] * scale
                for point in points
                for scale in (1.0, 0.99)
            )
            span = max(values) - min(values)
            padding = max(0.015, span * 0.18)
            axis.set_ylim(max(0.0, min(values) - padding), min(1.0, max(values) + padding))
            axis.grid(axis="both", color="#D9DDE2", linewidth=0.7)
            axis.set_axisbelow(True)
            if row == 0 and col == 0 and len(rates) > 1:
                rate_handles = [
                    Line2D(
                        [],
                        [],
                        color="#30343B",
                        marker=rate_markers[rate],
                        linestyle="None",
                        markersize=5.5,
                        label=f"{rate} Hz",
                    )
                    for rate in rates
                ]
                axis.legend(
                    handles=rate_handles,
                    title="Sample rate",
                    fontsize=7,
                    title_fontsize=7,
                    frameon=False,
                    loc="lower right",
                )
            if row == 0 and col == 1:
                rate_handles = [
                    Line2D(
                        [],
                        [],
                        color="#30343B",
                        marker=rate_markers[rate],
                        linestyle="None",
                        markersize=5.5,
                        label=f"{rate} Hz sweep",
                    )
                    for rate in rates
                ] if len(rates) > 1 else []
                handles, labels = axis.get_legend_handles_labels()
                axis.legend(
                    rate_handles + handles,
                    [handle.get_label() for handle in rate_handles] + labels,
                    fontsize=7,
                    frameon=False,
                    loc="lower right",
                )

    heatmap_points = sorted(
        points,
        key=lambda point: (point["sampling_rate_hz"], point["adc_bits"]),
    )
    matrix = np.array(
        [
            [point["per_class_auroc"][class_name]["mean"] for class_name in metrics["class_order"]]
            for point in heatmap_points
        ]
    )
    image = heatmap_axis.imshow(
        matrix,
        cmap="cividis",
        norm=Normalize(vmin=0.70, vmax=0.92),
        aspect="auto",
    )
    heatmap_axis.set_title("Per-class AUROC", loc="left", fontweight="bold", pad=8)
    heatmap_axis.set_xticks(np.arange(len(metrics["class_order"])), metrics["class_order"])
    row_labels = [
        f"{point['adc_bits']} bits @ {point['sampling_rate_hz']} Hz"
        for point in heatmap_points
    ]
    heatmap_axis.set_yticks(np.arange(len(row_labels)), row_labels)
    heatmap_axis.tick_params(axis="both", length=0, pad=6)
    heatmap_axis.set_xticks(np.arange(-0.5, matrix.shape[1], 1), minor=True)
    heatmap_axis.set_yticks(np.arange(-0.5, matrix.shape[0], 1), minor=True)
    heatmap_axis.grid(which="minor", color="white", linewidth=1.5)
    heatmap_axis.tick_params(which="minor", bottom=False, left=False)
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            text_color = "white" if matrix[row, col] < 0.79 else "#202020"
            heatmap_axis.text(
                col,
                row,
                f"{matrix[row, col]:.3f}",
                ha="center",
                va="center",
                fontsize=7.5,
                color=text_color,
            )
    colorbar = fig.colorbar(image, ax=heatmap_axis, fraction=0.025, pad=0.018)
    colorbar.set_label("AUROC (scale: 0.70–0.92)", rotation=90, labelpad=9)
    colorbar.set_ticks([0.70, 0.80, 0.90])
    fig.text(
        0.02,
        -0.023,
        (
            "Error bars are population SD across model seeds on the same official fold-10 records; "
            "they are not patient- or split-level confidence intervals. The relative energy curve "
            "assumes E/conversion ∝ 2^bits and scales with sample rate. It excludes analog power, "
            "digital processing, area, and component prices. The 99% line is a relative 1% "
            "macro-AUROC margin from the clean model at the same sample rate."
        ),
        ha="left",
        va="top",
        fontsize=7.5,
        color="#4C5661",
        wrap=True,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / "ptbxl_adc_bit_depth_cost_frontier.png"
    pdf_path = output_dir / "ptbxl_adc_bit_depth_cost_frontier.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return png_path, pdf_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary",
        type=Path,
        action="append",
        help="One run.py summary.json; repeat to combine additional sample rates",
    )
    parser.add_argument("--metrics-output", type=Path, default=DEFAULT_METRICS)
    parser.add_argument("--figure-dir", type=Path, default=DEFAULT_FIGURES)
    args = parser.parse_args()

    summary_paths = args.summary or [DEFAULT_SUMMARY]
    points, metrics = load_and_validate_summaries(summary_paths)
    png_path, pdf_path = render_figure(points, metrics, args.figure_dir)
    args.metrics_output.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_output.write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    for path in (args.metrics_output, png_path, pdf_path):
        print(path.resolve())


if __name__ == "__main__":
    main()
