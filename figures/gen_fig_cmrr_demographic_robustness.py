"""Plot the demographic subgroup CMRR/mismatch analysis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
GROUP_ORDER = (
    "male_under_50",
    "male_50_64",
    "male_65+",
    "female_under_50",
    "female_50_64",
    "female_65+",
)
LABELS = {
    "male_under_50": "Male, under 50",
    "male_50_64": "Male, 50-64",
    "male_65+": "Male, 65+",
    "female_under_50": "Female, under 50",
    "female_50_64": "Female, 50-64",
    "female_65+": "Female, 65+",
}
COLORS = {"male": "#2878B5", "female": "#D95F02"}


def generate(summary_path: Path, output_prefix: Path) -> None:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    groups = summary["groups"]
    missing = set(GROUP_ORDER) - set(groups)
    if missing:
        raise ValueError(f"summary is missing demographic groups: {sorted(missing)}")

    points = [groups[key]["difference_pp_mean_across_fixed_seeds"] for key in GROUP_ORDER]
    intervals = [groups[key]["difference_pp_ci95_patient_bootstrap"] for key in GROUP_ORDER]
    errors = [
        [points[index] - interval[0], interval[1] - points[index]]
        for index, interval in enumerate(intervals)
    ]
    colors = [groups[key]["recorded_sex"] for key in GROUP_ORDER]
    y_positions = list(range(len(GROUP_ORDER)))

    fig, ax = plt.subplots(figsize=(7.6, 4.4), constrained_layout=True)
    for index, sex in enumerate(colors):
        ax.errorbar(
            points[index],
            y_positions[index],
            xerr=[[errors[index][0]], [errors[index][1]]],
            fmt="o",
            color=COLORS[sex],
            capsize=3.5,
            markersize=5,
            linewidth=1.4,
        )

    ax.axvline(0.0, color="#555555", linewidth=1.0, linestyle="--")
    ax.set_yticks(y_positions, [LABELS[key] for key in GROUP_ORDER])
    ax.invert_yaxis()
    ax.set_xlabel("Macro AUROC change: severe minus reference (percentage points)")
    ax.set_title("CMRR and electrode mismatch effect by age and recorded sex")
    ax.grid(axis="x", color="#dddddd", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_prefix.with_suffix(".png"), dpi=300)
    fig.savefig(output_prefix.with_suffix(".pdf"))
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary",
        type=Path,
        default=ROOT / "results/cmrr_demographic_robustness/summary.json",
    )
    parser.add_argument(
        "--output-prefix",
        type=Path,
        default=ROOT / "figures/cmrr_demographic_robustness",
    )
    args = parser.parse_args()
    generate(args.summary, args.output_prefix)


if __name__ == "__main__":
    main()
