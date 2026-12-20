"""Compare independently computed classifier interactions with the earlier run."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from train_baseline import _atomic_json_write


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reconcile(current_path: Path, reference_path: Path, tolerance_pp: float) -> dict:
    current, reference = _read(current_path), _read(reference_path)
    manifest = current["manifest"]
    checks = {
        "records": (manifest["records"], reference["records"]),
        "patients": (manifest["patients"], reference["patients"]),
        "assignments": (current["checks"]["assignment_hashes"], reference["assignments"]),
        "nstdb_sha256": (manifest["nstdb_sha256"], reference["nstdb_sha256"]),
        "dsp_model_sha256": (
            manifest["dsp_model_sha256"],
            reference["dsp_baseline"]["artifact_sha256"],
        ),
    }
    for name, (observed, expected) in checks.items():
        if observed != expected:
            raise ValueError(f"{name} differs between the two runs")

    earlier = {
        (row["assignment_seed"], row["source"]): row
        for row in reference["classifier_family_results"]
    }
    later = {(row["assignment_seed"], row["source"]): row for row in current["condition_results"]}
    if len(earlier) != 15 or earlier.keys() != later.keys():
        raise ValueError("the two runs must cover the same 15 conditions")

    rows = []
    for key in sorted(earlier):
        old, new = earlier[key], later[key]["interaction"]
        errors = {}
        for metric, old_name in (("macro_auroc", "auroc"), ("macro_f1", "macro_f1")):
            comparisons = (
                ("dsp", old["dsp_single_model"][f"{old_name}_interaction_pp"], 1),
                ("resnet_mean", old["resnet_family_mean"][f"{old_name}_interaction_pp"], 1),
                (
                    "dsp_minus_resnet",
                    old["resnet_family_minus_dsp"][f"{old_name}_interaction_change_pp"],
                    -1,
                ),
            )
            for family, expected_pp, sign in comparisons:
                observed_pp = 100.0 * new[family][metric]["point"]
                error = abs(observed_pp - sign * expected_pp)
                errors[f"{family}_{metric}_pp"] = error
        rows.append({"assignment_seed": key[0], "source": key[1], "absolute_errors_pp": errors})

    max_error = max(error for row in rows for error in row["absolute_errors_pp"].values())
    if max_error > tolerance_pp:
        raise ValueError(
            f"maximum interaction difference {max_error:.8g} pp exceeds {tolerance_pp:g}"
        )
    return {
        "experiment": "classifier_family_point_estimate_reconciliation",
        "current_sha256": _sha256(current_path),
        "reference_sha256": _sha256(reference_path),
        "condition_count": len(rows),
        "comparison_count": 6 * len(rows),
        "max_absolute_error_pp": max_error,
        "tolerance_pp": tolerance_pp,
        "conditions": rows,
        "interval_note": (
            "Intervals use different bootstrap draws and are not compared for equality."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--current", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tolerance-pp", type=float, default=1e-7)
    args = parser.parse_args()
    if args.tolerance_pp <= 0:
        parser.error("--tolerance-pp must be positive")
    result = reconcile(args.current, args.reference, args.tolerance_pp)
    _atomic_json_write(result, args.output)
    print(
        f"Reconciled {result['comparison_count']} estimates; "
        f"max error {result['max_absolute_error_pp']:.8g} pp"
    )


if __name__ == "__main__":
    main()
