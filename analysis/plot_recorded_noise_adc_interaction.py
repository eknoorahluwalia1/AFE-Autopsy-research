"""Plot patient-cluster intervals for recorded-noise × ADC interactions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

SEED_STYLES = {
    0: ("#1f77b4", "o"),
    1: ("#ff7f0e", "s"),
    2: ("#2ca02c", "^"),
}


def plot(input_path: Path, output_path: Path) -> tuple[Path, Path]:
    result = json.loads(input_path.read_text(encoding="utf-8"))
    rows = result["assignment_results"]
    sources = list(result["sources"])
    assignment_seeds = list(result["assignment_seeds"])
    model_seeds = list(result["model_seeds"])
    offsets = {
        seed: (index - (len(model_seeds) - 1) / 2) * 0.18
        for index, seed in enumerate(model_seeds)
    }

    figure, axes = plt.subplots(
        1, len(sources), figsize=(12, 4.2), sharey=True, layout="constrained"
    )
    if len(sources) == 1:
        axes = [axes]
    for axis, source in zip(axes, sources, strict=True):
        source_rows = [row for row in rows if row["source"] == source]
        for model_seed in model_seeds:
            color, marker = SEED_STYLES[int(model_seed)]
            seed_rows = [
                row for row in source_rows if row["model_seed"] == model_seed
            ]
            seed_rows.sort(key=lambda row: row["assignment_seed"])
            x_values = [
                assignment_seeds.index(row["assignment_seed"]) + offsets[model_seed]
                for row in seed_rows
            ]
            effects = [row["auroc_interaction_pp"] for row in seed_rows]
            intervals = [row["auroc_interaction_ci95_pp"] for row in seed_rows]
            axis.scatter(
                x_values,
                effects,
                color=color,
                marker=marker,
                s=20,
                label=f"Model seed {model_seed}",
            )
            for x_value, interval in zip(x_values, intervals, strict=True):
                axis.vlines(x_value, interval[0], interval[1], color=color, linewidth=0.9)
                axis.hlines(
                    [interval[0], interval[1]],
                    x_value - 0.035,
                    x_value + 0.035,
                    color=color,
                    linewidth=0.9,
                )
        axis.axhline(0, color="#555555", linewidth=0.8, linestyle="--")
        axis.set_title(source.upper())
        axis.set_xticks(range(len(assignment_seeds)))
        axis.set_xticklabels([str(seed)[-2:] for seed in assignment_seeds])
        axis.grid(axis="y", color="#dddddd", linewidth=0.6)
        axis.set_axisbelow(True)

    figure.supxlabel("NSTDB window assignment seed (suffix)")
    figure.supylabel("Noise × ADC interaction (macro-AUROC pp)")
    figure.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 1.08),
        ncol=3,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pdf_path = output_path.with_suffix(".pdf")
    figure.savefig(output_path, dpi=220, bbox_inches="tight", pad_inches=0.1)
    figure.savefig(pdf_path, bbox_inches="tight", pad_inches=0.1)
    plt.close(figure)
    return output_path, pdf_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=Path("analysis/recorded_noise_adc_interaction.json")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("figures/recorded_noise_adc_interaction.png")
    )
    args = parser.parse_args()
    print("\n".join(str(path) for path in plot(args.input, args.output)))


if __name__ == "__main__":
    main()
