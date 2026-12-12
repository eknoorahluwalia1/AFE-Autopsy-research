"""Summarize recorded-noise effects across NSTDB windows and pooled SNRs."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from analysis.patient_bootstrap import _load, _paired_interval

DEFAULT_ASSIGNMENTS = [20261209, 20261210, 20261211, 20261212, 20261213]
DEFAULT_SOURCES = ["bw", "em", "ma"]
DEFAULT_SNRS = [6.0, 12.0, 18.0]


def _condition_key(source: str, snr_db: float) -> str:
    return f"{source}_{float(snr_db)}db"


def _margin_class(ci_pp: list[float], margin_pp: float) -> str:
    lower, upper = ci_pp
    if lower >= -margin_pp and upper <= margin_pp:
        return "within_margin"
    if upper < -margin_pp:
        return "below_margin"
    if lower > margin_pp:
        return "above_margin"
    return "inconclusive"


def _check_aligned(reference: dict[str, np.ndarray], current: dict[str, np.ndarray]) -> None:
    for key in ("record_ids", "patient_ids", "labels"):
        if key not in reference or key not in current:
            raise ValueError(f"prediction archives must include {key}")
        if not np.array_equal(reference[key], current[key]):
            raise ValueError(f"prediction archives disagree on {key}")


def compare_runs(args: argparse.Namespace) -> dict[str, Any]:
    if args.replicates < 1:
        raise ValueError("--replicates must be positive")
    if len(set(args.assignment_seeds)) != len(args.assignment_seeds):
        raise ValueError("--assignment-seeds must be distinct")
    if len(set(args.sources)) != len(args.sources):
        raise ValueError("--sources must not contain duplicates")
    if len(set(args.snr_db)) != len(args.snr_db):
        raise ValueError("--snr-db values must be distinct")

    assignment_hashes = set()
    condition_rows = []
    grouped: dict[tuple[str, float, int], list[dict[str, Any]]] = defaultdict(list)
    reference_arrays: dict[int, dict[str, np.ndarray]] = {}
    reference_metadata: dict[str, Any] | None = None

    for assignment_seed in args.assignment_seeds:
        run_dir = args.run_root / f"assignment_{assignment_seed}"
        result_path = run_dir / "results.json"
        metadata = json.loads(result_path.read_text(encoding="utf-8"))
        if metadata.get("noise_seed") != assignment_seed:
            raise ValueError(f"noise seed does not match directory: {result_path}")
        if metadata.get("sources") != args.sources or metadata.get("snr_db") != args.snr_db:
            raise ValueError(f"run settings do not match requested settings: {result_path}")
        assignment_hash = metadata.get("recorded_window_assignment_sha256")
        if not assignment_hash:
            raise ValueError(f"missing window assignment hash: {result_path}")
        if assignment_hash in assignment_hashes:
            raise ValueError("two noise seeds produced the same window assignment")
        assignment_hashes.add(assignment_hash)

        signature = {
            key: metadata.get(key)
            for key in (
                "sampling_rate_hz",
                "lead",
                "fold",
                "records",
                "patients",
                "model_seeds",
                "nstdb_sha256",
                "recorded_window_count",
            )
        }
        if reference_metadata is None:
            reference_metadata = signature
        elif signature != reference_metadata:
            raise ValueError("assignment runs used different cohorts or NSTDB files")

        prediction_dir = run_dir / "predictions"
        clean_by_seed = {}
        for model_seed in metadata["model_seeds"]:
            clean_path = prediction_dir / f"seed_{model_seed}_clean.npz"
            clean_data = _load(clean_path)
            if model_seed in reference_arrays:
                _check_aligned(reference_arrays[model_seed], clean_data)
            else:
                reference_arrays[model_seed] = clean_data
            clean_by_seed[model_seed] = (clean_path, clean_data)

        for source in args.sources:
            for snr_db in args.snr_db:
                key = _condition_key(source, snr_db)
                if key not in metadata["conditions"]:
                    raise ValueError(f"missing condition {key} in {result_path}")
                condition = metadata["conditions"][key]

                for model_seed in metadata["model_seeds"]:
                    noisy_path = prediction_dir / f"seed_{model_seed}_{key}.npz"
                    noisy_data = _load(noisy_path)
                    _check_aligned(clean_by_seed[model_seed][1], noisy_data)
                    interval = _paired_interval(
                        clean_by_seed[model_seed][1],
                        noisy_data,
                        replicates=args.replicates,
                        seed=args.bootstrap_seed + int(model_seed),
                    )
                    margin_pp = 100 * interval["first_macro_auroc"] * 0.01
                    row = {
                        "assignment_seed": assignment_seed,
                        "assignment_sha256": assignment_hash,
                        "source": source,
                        "target_pooled_snr_db": float(snr_db),
                        "achieved_pooled_snr_db": condition["achieved_pooled_snr_db"],
                        "model_seed": int(model_seed),
                        "clean_macro_auroc": interval["first_macro_auroc"],
                        "noisy_macro_auroc": interval["second_macro_auroc"],
                        "auroc_drop_pp": interval["paired_difference_pp"],
                        "patient_ci95_drop_pp": interval["ci95_pp"],
                        "relative_1pct_margin_pp": margin_pp,
                        "margin_classification": _margin_class(
                            interval["ci95_pp"], margin_pp
                        ),
                        "patient_clusters": interval["patient_clusters"],
                        "valid_bootstrap_replicates": interval[
                            "valid_bootstrap_replicates"
                        ],
                    }
                    condition_rows.append(row)
                    grouped[(source, float(snr_db), int(model_seed))].append(row)

    summaries = []
    for (source, snr_db, model_seed), rows in sorted(grouped.items()):
        drops = np.asarray([row["auroc_drop_pp"] for row in rows], dtype=float)
        counts = Counter(row["margin_classification"] for row in rows)
        summaries.append(
            {
                "source": source,
                "target_pooled_snr_db": snr_db,
                "model_seed": model_seed,
                "assignment_count": len(rows),
                "mean_assignment_drop_pp": float(np.mean(drops)),
                "sd_across_assignments_pp": (
                    float(np.std(drops, ddof=1)) if len(drops) > 1 else None
                ),
                "assignment_range_drop_pp": [
                    float(np.min(drops)),
                    float(np.max(drops)),
                ],
                "patient_interval_classifications": {
                    name: counts.get(name, 0)
                    for name in (
                        "within_margin",
                        "below_margin",
                        "above_margin",
                        "inconclusive",
                    )
                },
            }
        )

    if reference_metadata is None:
        raise ValueError("no assignment runs were provided")
    return {
        "experiment": "recorded_noise_assignment_and_snr_robustness",
        **reference_metadata,
        "assignment_seeds": args.assignment_seeds,
        "assignment_count": len(args.assignment_seeds),
        "sources": args.sources,
        "target_pooled_snr_db": args.snr_db,
        "patient_bootstrap_replicates": args.replicates,
        "patient_bootstrap_seed_policy": (
            "The same patient resamples are reused across conditions for each model seed."
        ),
        "patient_ci_interpretation": (
            "Each interval is conditional on one NSTDB window assignment. "
            "Assignment ranges are descriptive across five permutations."
        ),
        "assignment_results": condition_rows,
        "condition_summaries_by_model_seed": summaries,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument(
        "--assignment-seeds", type=int, nargs="+", default=DEFAULT_ASSIGNMENTS
    )
    parser.add_argument("--sources", choices=("bw", "em", "ma"), nargs="+", default=DEFAULT_SOURCES)
    parser.add_argument("--snr-db", type=float, nargs="+", default=DEFAULT_SNRS)
    parser.add_argument("--replicates", type=int, default=2_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261215)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not np.all(np.isfinite(args.snr_db)):
        parser.error("--snr-db values must be finite")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = compare_runs(args)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()