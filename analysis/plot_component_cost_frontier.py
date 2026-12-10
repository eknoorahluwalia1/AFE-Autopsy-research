"""Join fold-10 ADC sweep metrics with representative component data.

Prices, package dimensions, and electrical specifications are external reference
points. The simulated classifier still uses an ideal quantizer and generic AFE.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PERFORMANCE = ROOT / "analysis" / "adc_bit_depth_cost_metrics_sample_rates.json"
DEFAULT_COMPONENTS = Path(__file__).with_name("component_cost_reference_points.json")
DEFAULT_OUTPUT = Path(__file__).with_name("component_cost_frontier_metrics.json")
DEFAULT_FIGURES = ROOT / "figures" / "component_cost_frontier"
COLORS = {8: "#147D64", 12: "#2864A5", 16: "#B85C00"}


def load_analysis(performance_path: Path, component_path: Path) -> dict[str, Any]:
    performance = json.loads(performance_path.read_text(encoding="utf-8-sig"))
    reference = json.loads(component_path.read_text(encoding="utf-8-sig"))
    adc_by_bits = {
        int(adc["modeled_resolution_bits"]): adc for adc in reference["adcs"]
    }
    if len(adc_by_bits) != len(reference["adcs"]):
        raise ValueError("each ADC resolution must map to exactly one component")

    points = []
    for point in performance["points"]:
        bits = int(point["adc_bits"])
        if bits not in adc_by_bits:
            continue
        adc = adc_by_bits[bits]
        sample_rate = int(point["sampling_rate_hz"])
        if int(adc["max_sample_rate_sps"]) < sample_rate:
            raise ValueError(
                f"{adc['part_number']} maximum data rate is below {sample_rate} Hz"
            )
        clean_mean = float(point["clean_reference"]["macro_auroc"]["mean"])
        model_mean = float(point["macro_auroc"]["mean"])
        points.append(
            {
                "sampling_rate_hz": sample_rate,
                "modeled_adc_bits": bits,
                "representative_adc_part": adc["part_number"],
                "adc_single_unit_price_usd": float(adc["single_unit_price_usd"]),
                "adc_package_body_area_mm2": float(adc["package_body_area_mm2"]),
                "adc_power_mw_reference": float(
                    adc.get("power_mw_typ", adc.get("power_mw_estimate"))
                ),
                "adc_power_basis": adc["power_basis"],
                "adc_max_sample_rate_sps": int(adc["max_sample_rate_sps"]),
                "macro_auroc_mean": model_mean,
                "model_seed_sd": float(point["macro_auroc"]["sd"]),
                "clean_macro_auroc_mean": clean_mean,
                "delta_from_clean_pp": 100.0 * (model_mean - clean_mean),
                "within_relative_1pct_by_mean": bool(
                    point["within_relative_1pct_clean_auroc"]
                ),
            }
        )

    required = {(100, 8), (100, 12), (100, 16), (500, 8), (500, 12), (500, 16)}
    found = {(row["sampling_rate_hz"], row["modeled_adc_bits"]) for row in points}
    if found != required:
        raise ValueError(f"expected points {sorted(required)}, found {sorted(found)}")

    return {
        "title": "PTB-XL fold-10 performance with representative ADC component data",
        "dataset": performance["dataset"],
        "lead": performance["lead"],
        "test_fold": int(performance["test_fold"]),
        "test_records_per_rate": 2158,
        "model_seeds": [0, 1, 2],
        "source_performance_metrics": str(performance_path.relative_to(ROOT)),
        "source_component_reference": str(component_path.relative_to(ROOT)),
        "price_snapshot_date": reference["price_snapshot_date"],
        "price_basis": reference["price_basis"],
        "acceptance_gate": performance["acceptance_gate"],
        "analog_front_ends": reference["analog_front_ends"],
        "adcs": reference["adcs"],
        "points": sorted(
            points, key=lambda row: (row["sampling_rate_hz"], row["modeled_adc_bits"])
        ),
        "interpretation": (
            "Classifier results are from the existing ideal-quantizer simulation, "
            "not measurements with these parts. Error bars in the figure show "
            "standard deviation across three model seeds, not patient-level "
            "confidence intervals. ADC power values use different mode bases."
        ),
        "limitations": reference["limitations"],
    }


def plot_analysis(analysis: dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    rates = sorted({int(row["sampling_rate_hz"]) for row in analysis["points"]})
    fig, axes = plt.subplots(1, len(rates), figsize=(11.2, 4.6), squeeze=False)
    for ax, rate in zip(axes[0], rates, strict=True):
        rows = [row for row in analysis["points"] if row["sampling_rate_hz"] == rate]
        clean = rows[0]["clean_macro_auroc_mean"]
        gate = 0.99 * clean
        for row in rows:
            bits = row["modeled_adc_bits"]
            price = row["adc_single_unit_price_usd"]
            auroc = row["macro_auroc_mean"]
            area = row["adc_package_body_area_mm2"]
            ax.errorbar(
                price,
                auroc,
                yerr=row["model_seed_sd"],
                fmt="none",
                ecolor="#333333",
                elinewidth=1,
                capsize=3,
                zorder=2,
            )
            ax.scatter(
                price,
                auroc,
                s=38 + 4 * area,
                color=COLORS[bits],
                edgecolor="#222222",
                linewidth=0.7,
                zorder=3,
            )
            offsets = {8: (12, -34), 12: (-36, -40), 16: (18, -40)}
            ax.annotate(
                f"{bits}-bit {row['representative_adc_part']}\n"
                f"USD {price:.2f}, {area:g} mm²",
                (price, auroc),
                xytext=offsets[bits],
                textcoords="offset points",
                horizontalalignment="right" if bits in (12, 16) else "left",
                fontsize=7.5,
            )
        ax.axhline(gate, color="#555555", linestyle="--", linewidth=1)
        ax.text(
            0.02,
            gate + 0.00006,
            "99% of clean mean",
            transform=ax.get_yaxis_transform(),
            fontsize=8,
            color="#444444",
        )
        lows = [row["macro_auroc_mean"] - row["model_seed_sd"] for row in rows]
        highs = [row["macro_auroc_mean"] + row["model_seed_sd"] for row in rows]
        ax.set_ylim(min(lows + [gate]) - 0.0004, max(highs + [clean]) + 0.00035)
        ax.set_xlim(0, max(row["adc_single_unit_price_usd"] for row in rows) + 1.8)
        ax.set_title(f"{rate} Hz model input")
        ax.set_xlabel("ADC IC single-unit price (USD)")
        ax.grid(True, alpha=0.25)
    axes[0][0].set_ylabel("Macro AUROC")
    fig.suptitle("Simulated ECG classifier performance and ADC part prices", y=0.98)
    fig.text(
        0.5,
        0.015,
        "Existing ideal-quantizer fold-10 results; bars show SD across 3 model seeds. "
        "Part prices and package areas are reference data, not hardware measurements.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.93))
    fig.savefig(output_dir / "ptbxl_adc_component_cost.png", dpi=300, bbox_inches="tight")
    fig.savefig(output_dir / "ptbxl_adc_component_cost.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--performance", type=Path, default=DEFAULT_PERFORMANCE)
    parser.add_argument("--components", type=Path, default=DEFAULT_COMPONENTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--figures", type=Path, default=DEFAULT_FIGURES)
    args = parser.parse_args()

    analysis = load_analysis(args.performance, args.components)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    plot_analysis(analysis, args.figures)


if __name__ == "__main__":
    main()
