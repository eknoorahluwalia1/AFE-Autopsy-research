"""Plot AFE-chain interaction estimates across recorded-noise SNRs."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SUMMARY = ROOT / "analysis" / "recorded_noise_afe_snr_interaction.json"
DEFAULT_PNG = ROOT / "figures" / "recorded_noise_afe_snr_interaction.png"
DEFAULT_PDF = ROOT / "figures" / "recorded_noise_afe_snr_interaction.pdf"
SOURCE_LABELS = {
    "bw": "Baseline wander",
    "em": "Electrode motion",
    "ma": "Muscle artifact",
}


def plot(summary_path: Path, png_path: Path, pdf_path: Path) -> None:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("experiment") != "recorded_noise_afe_chain_snr_interaction":
        raise ValueError("the input JSON is not the AFE-chain SNR interaction aggregate")

    grouped: dict[tuple[str, float, int], list[float]] = defaultdict(list)
    for row in summary["assignment_results"]:
        grouped[
            (
                row["source"],
                float(row["target_pooled_snr_db"]),
                int(row["model_seed"]),
            )
        ].append(float(row["macro_auroc_interaction_pp"]))

    snrs = sorted({key[1] for key in grouped})
    model_seeds = sorted({key[2] for key in grouped})
    colors = {0: "#0072B2", 1: "#D55E00", 2: "#009E73"}
    markers = {0: "o", 1: "s", 2: "^"}
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.0), sharey=True)

    for axis, source in zip(axes, ("bw", "em", "ma"), strict=True):
        for model_seed in model_seeds:
            means = []
            lower = []
            upper = []
            for snr_db in snrs:
                values = np.asarray(grouped[(source, snr_db, model_seed)])
                means.append(float(np.mean(values)))
                lower.append(float(np.mean(values) - np.min(values)))
                upper.append(float(np.max(values) - np.mean(values)))
            axis.errorbar(
                snrs,
                means,
                yerr=np.asarray([lower, upper]),
                color=colors[model_seed],
                marker=markers[model_seed],
                linewidth=1.5,
                markersize=5,
                capsize=3,
                label=f"Model seed {model_seed}",
            )
        axis.axhline(0.0, color="#555555", linewidth=0.9, linestyle="--")
        axis.set_title(SOURCE_LABELS[source])
        axis.set_xticks(snrs)
        axis.set_xlabel("Pooled SNR (dB)")
        axis.grid(axis="y", color="#DDDDDD", linewidth=0.6)
        axis.spines[["top", "right"]].set_visible(False)

    axes[0].set_ylabel("AFE-chain interaction (AUROC pp)")
    fig.suptitle("Recorded-noise interaction with the nominal AFE chain", y=0.98)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.92),
        ncol=3,
    )
    fig.text(
        0.5,
        0.01,
        "Points average five window assignments; whiskers show the min–max, "
        "not confidence intervals.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.07, 1, 0.86))
    png_path.parent.mkdir(parents=True, exist_ok=True)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=220, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {png_path} and {pdf_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--png", type=Path, default=DEFAULT_PNG)
    parser.add_argument("--pdf", type=Path, default=DEFAULT_PDF)
    args = parser.parse_args()
    plot(args.summary, args.png, args.pdf)


if __name__ == "__main__":
    main()
