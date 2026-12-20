"""Stratify the primary CMRR/mismatch classifier contrast by age and recorded sex."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from analysis.patient_bootstrap import _WeightedBinaryAUC, macro_auc

CLASS_NAMES = ("NORM", "MI", "STTC", "CD", "HYP")
AGE_GROUPS = (
    ("<50", 0.0, 50.0),
    ("50-64", 50.0, 65.0),
    ("65+", 65.0, float("inf")),
)
SEX_LABELS = {0: "male", 1: "female"}
REFERENCE = (120.0, 1_000.0, 16)
SEVERE = (60.0, 100_000.0, 16)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_sweep(sweep_root: Path) -> tuple[dict[str, Any], dict[tuple[float, float, int], int]]:
    progress_path = sweep_root / "progress.json"
    summary_path = sweep_root / "summary.json"
    progress = json.loads(progress_path.read_text(encoding="utf-8"))
    if progress.get("complete") is not True:
        raise ValueError("CMRR/ADC sweep progress does not say complete: true")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    data = summary["data"]
    if int(data["test_fold"]) != 10 or int(data["records"]) != 2_158:
        raise ValueError("expected the 2,158 labeled records from PTB-XL fold 10")
    if len(data["record_ids"]) != 2_158:
        raise ValueError("sweep summary has an unexpected record-ID count")

    conditions: dict[tuple[float, float, int], int] = {}
    for index, condition in enumerate(summary["conditions"], start=1):
        afe = condition["afe"]
        key = (
            float(afe["cmrr_db"]),
            float(afe["z_b_ohm"]),
            int(afe["adc_bits"]),
        )
        if key in conditions:
            raise ValueError(f"duplicate CMRR/impedance/ADC condition {key}")
        if float(afe["z_a_ohm"]) != 1_000.0:
            raise ValueError("the CMRR sweep must keep z_a_ohm at 1 kOhm")
        if float(afe["full_scale_v"]) != 0.005:
            raise ValueError("the CMRR sweep must keep the ADC range at +/-5 mV")
        if float(afe["mains_amp_v"]) != 0.1 or float(afe["mains_hz"]) != 60.0:
            raise ValueError("expected a 100 mV, 60 Hz common-mode input")
        if int(afe["fs_out"]) != 500 or float(afe["noise_uvrms"]) != 0.0:
            raise ValueError("unexpected sample rate or added AFE noise in sweep")
        conditions[key] = index

    for key in (REFERENCE, SEVERE):
        if key not in conditions:
            raise ValueError(f"required condition {key} is missing from the sweep")
    return summary, conditions


def _demographic_rows(
    data_dir: Path,
    record_ids: np.ndarray,
    patient_ids: np.ndarray,
) -> pd.DataFrame:
    metadata_path = data_dir / "ptbxl_database.csv"
    metadata = pd.read_csv(metadata_path)
    if metadata["ecg_id"].duplicated().any():
        raise ValueError("PTB-XL metadata contains duplicate ECG IDs")
    indexed = metadata.set_index("ecg_id")
    if not np.isin(record_ids, indexed.index.to_numpy()).all():
        raise ValueError("some prediction record IDs are absent from PTB-XL metadata")

    rows = indexed.loc[record_ids].reset_index()
    if not rows["strat_fold"].eq(10).all():
        raise ValueError("prediction records do not all belong to PTB-XL fold 10")
    metadata_patient_ids = pd.to_numeric(rows["patient_id"], errors="raise").to_numpy(
        dtype=np.int64
    )
    if not np.array_equal(metadata_patient_ids, patient_ids.astype(np.int64)):
        raise ValueError("prediction patient IDs do not match PTB-XL metadata")

    rows["age"] = pd.to_numeric(rows["age"], errors="coerce")
    rows["sex"] = pd.to_numeric(rows["sex"], errors="coerce")
    unknown_sex = rows["sex"].notna() & ~rows["sex"].isin(SEX_LABELS)
    if unknown_sex.any():
        raise ValueError("PTB-XL contains an unrecognized recorded-sex code")

    sex_per_patient = rows.groupby("patient_id")["sex"].nunique(dropna=True)
    if sex_per_patient.gt(1).any():
        raise ValueError("recorded-sex codes disagree across a patient's ECG records")

    rows["sex_label"] = rows["sex"].map(SEX_LABELS)
    rows["age_group"] = pd.cut(
        rows["age"],
        bins=[0.0, 50.0, 65.0, float("inf")],
        labels=["<50", "50-64", "65+"],
        right=False,
    ).astype("object")
    # PTB-XL uses age=300 for patients older than 89; that code belongs in 65+.
    unknown = rows["age_group"].isna() | rows["sex_label"].isna()
    if unknown.any():
        raise ValueError(f"{int(unknown.sum())} prediction records lack usable age/sex")
    return rows


def _load_predictions(
    sweep_root: Path,
    condition_index: int,
    model_seeds: list[int],
    expected_record_ids: np.ndarray,
    expected_patient_ids: np.ndarray,
    expected_labels: np.ndarray,
) -> dict[int, dict[str, np.ndarray]]:
    loaded: dict[int, dict[str, np.ndarray]] = {}
    for model_seed in model_seeds:
        path = sweep_root / "predictions" / (
            f"seed_{model_seed}_condition_{condition_index:03d}.npz"
        )
        with np.load(path, allow_pickle=False) as archive:
            required = {"patient_ids", "record_ids", "labels", "predictions"}
            if not required.issubset(archive.files):
                raise ValueError(f"{path} is missing one of {sorted(required)}")
            item = {key: archive[key] for key in required}

        if not np.array_equal(item["record_ids"], expected_record_ids):
            raise ValueError(f"{path} does not match the sweep's record order")
        if not np.array_equal(item["patient_ids"], expected_patient_ids):
            raise ValueError(f"{path} does not match the sweep's patient IDs")
        if not np.array_equal(item["labels"], expected_labels):
            raise ValueError(f"{path} does not match the sweep's labels")
        if item["predictions"].shape != expected_labels.shape:
            raise ValueError(f"{path} has an unexpected prediction shape")
        if not np.isfinite(item["predictions"]).all():
            raise ValueError(f"{path} contains non-finite predictions")
        loaded[model_seed] = item
    return loaded


def _weighted_macro_auc(
    specs: list[_WeightedBinaryAUC], record_weights: np.ndarray
) -> float | None:
    values = [spec.score(record_weights) for spec in specs]
    if any(value is None for value in values):
        return None
    return float(np.mean(values))


def _group_result(
    *,
    group_rows: pd.DataFrame,
    labels: np.ndarray,
    reference: dict[int, dict[str, np.ndarray]],
    severe: dict[int, dict[str, np.ndarray]],
    model_seeds: list[int],
    replicates: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    row_indices = group_rows.index.to_numpy(dtype=np.int64)
    group_labels = labels[row_indices]
    group_patient_ids = group_rows["patient_id"].to_numpy(dtype=np.int64)
    unique_patients, patient_index = np.unique(group_patient_ids, return_inverse=True)
    active_classes = [
        index
        for index in range(group_labels.shape[1])
        if np.unique(group_labels[:, index]).size == 2
    ]
    if not active_classes:
        raise ValueError("demographic subgroup has no class with both labels")

    seed_points: dict[str, dict[str, float]] = {}
    ref_specs: dict[int, list[_WeightedBinaryAUC]] = {}
    severe_specs: dict[int, list[_WeightedBinaryAUC]] = {}
    for model_seed in model_seeds:
        ref_predictions = reference[model_seed]["predictions"][row_indices]
        severe_predictions = severe[model_seed]["predictions"][row_indices]
        ref_specs[model_seed] = [
            _WeightedBinaryAUC(group_labels[:, index], ref_predictions[:, index])
            for index in active_classes
        ]
        severe_specs[model_seed] = [
            _WeightedBinaryAUC(group_labels[:, index], severe_predictions[:, index])
            for index in active_classes
        ]
        reference_auc = macro_auc(group_labels, ref_predictions)
        severe_auc = macro_auc(group_labels, severe_predictions)
        seed_points[str(model_seed)] = {
            "reference_macro_auroc": reference_auc,
            "severe_macro_auroc": severe_auc,
            "difference_pp": 100.0 * (severe_auc - reference_auc),
        }

    draw_differences = np.full(replicates, np.nan, dtype=np.float64)
    rng = np.random.default_rng(bootstrap_seed)
    for draw in range(replicates):
        sampled_patients = rng.integers(
            0, len(unique_patients), size=len(unique_patients)
        )
        patient_weights = np.bincount(
            sampled_patients, minlength=len(unique_patients)
        )
        record_weights = patient_weights[patient_index]
        seed_differences = []
        for model_seed in model_seeds:
            ref_auc = _weighted_macro_auc(ref_specs[model_seed], record_weights)
            severe_auc = _weighted_macro_auc(severe_specs[model_seed], record_weights)
            if ref_auc is None or severe_auc is None:
                break
            seed_differences.append(severe_auc - ref_auc)
        if len(seed_differences) == len(model_seeds):
            draw_differences[draw] = float(np.mean(seed_differences))

    valid = draw_differences[np.isfinite(draw_differences)]
    valid_fraction = len(valid) / replicates
    if valid_fraction < 0.95:
        raise ValueError(
            f"only {len(valid)}/{replicates} bootstrap draws were valid for subgroup"
        )

    seed_delta = [value["difference_pp"] for value in seed_points.values()]
    reference_points = [
        value["reference_macro_auroc"] for value in seed_points.values()
    ]
    severe_points = [value["severe_macro_auroc"] for value in seed_points.values()]
    interval = 100.0 * np.percentile(valid, [2.5, 97.5])
    class_counts = {
        name: {
            "positive_records": int(np.sum(group_labels[:, index] == 1)),
            "negative_records": int(np.sum(group_labels[:, index] == 0)),
        }
        for index, name in enumerate(CLASS_NAMES)
    }
    return {
        "patient_clusters": int(len(unique_patients)),
        "records": int(len(group_rows)),
        "classes_in_macro_auroc": [CLASS_NAMES[index] for index in active_classes],
        "class_record_counts": class_counts,
        "reference_macro_auroc_mean_across_fixed_seeds": float(
            np.mean(reference_points)
        ),
        "severe_macro_auroc_mean_across_fixed_seeds": float(
            np.mean(severe_points)
        ),
        "difference_pp_mean_across_fixed_seeds": float(np.mean(seed_delta)),
        "difference_pp_ci95_patient_bootstrap": interval.tolist(),
        "bootstrap_replicates_requested": replicates,
        "bootstrap_replicates_valid": int(len(valid)),
        "per_seed": seed_points,
    }


def analyze(
    sweep_root: Path,
    data_dir: Path,
    *,
    replicates: int = 5_000,
    bootstrap_seed: int = 20261213,
) -> dict[str, Any]:
    """Compare severe and reference 16-bit performance within age/sex strata."""
    if replicates < 1:
        raise ValueError("replicates must be positive")

    sweep, conditions = _load_sweep(sweep_root)
    record_ids = np.asarray(sweep["data"]["record_ids"], dtype=np.int64)
    model_seeds = sorted(int(seed) for seed in sweep["model_seeds"])
    if model_seeds != [0, 1, 2]:
        raise ValueError(f"expected the three fixed model seeds 0, 1, 2; got {model_seeds}")

    reference_index = conditions[REFERENCE]
    severe_index = conditions[SEVERE]
    first_reference_path = (
        sweep_root
        / "predictions"
        / f"seed_{model_seeds[0]}_condition_{reference_index:03d}.npz"
    )
    with np.load(first_reference_path, allow_pickle=False) as archive:
        expected_record_ids = archive["record_ids"]
        expected_patient_ids = archive["patient_ids"]
        labels = archive["labels"]
    if not np.array_equal(expected_record_ids, record_ids):
        raise ValueError("saved predictions do not match the sweep summary's record order")
    if labels.shape != (len(record_ids), len(CLASS_NAMES)):
        raise ValueError("saved prediction labels have an unexpected shape")

    reference = _load_predictions(
        sweep_root,
        reference_index,
        model_seeds,
        record_ids,
        expected_patient_ids,
        labels,
    )
    severe = _load_predictions(
        sweep_root,
        severe_index,
        model_seeds,
        record_ids,
        expected_patient_ids,
        labels,
    )
    labels = np.asarray(labels, dtype=np.float32)
    patient_ids = np.asarray(expected_patient_ids, dtype=np.int64)
    rows = _demographic_rows(data_dir, record_ids, patient_ids)

    group_results: dict[str, Any] = {}
    for sex_index, sex in enumerate(SEX_LABELS.values()):
        for age_index, (age_group, _, _) in enumerate(AGE_GROUPS):
            mask = rows["sex_label"].eq(sex) & rows["age_group"].eq(age_group)
            group_rows = rows.loc[mask].copy()
            if group_rows.empty:
                raise ValueError(f"no records in demographic group {sex}, {age_group}")
            key = f"{sex}_{age_group.replace('-', '_').replace('<', 'under_')}"
            group_results[key] = {
                "recorded_sex": sex,
                "age_at_recording_group": age_group,
                **_group_result(
                    group_rows=group_rows,
                    labels=labels,
                    reference=reference,
                    severe=severe,
                    model_seeds=model_seeds,
                    replicates=replicates,
                    bootstrap_seed=bootstrap_seed + sex_index * len(AGE_GROUPS) + age_index,
                ),
            }

    input_paths = [
        data_dir / "ptbxl_database.csv",
        sweep_root / "progress.json",
        sweep_root / "summary.json",
    ]
    for model_seed in model_seeds:
        input_paths.extend(
            [
                sweep_root
                / "predictions"
                / f"seed_{model_seed}_condition_{reference_index:03d}.npz",
                sweep_root
                / "predictions"
                / f"seed_{model_seed}_condition_{severe_index:03d}.npz",
            ]
        )

    return {
        "experiment": "cmrr_demographic_robustness",
        "description": (
            "Exploratory age-at-recording and recorded-sex stratification of the "
            "primary 16-bit CMRR/electrode-mismatch contrast from the fixed-model sweep."
        ),
        "data": {
            "dataset": "PTB-XL v1.0.3",
            "fold": 10,
            "lead": "II",
            "sampling_rate_hz": 500,
            "records": int(len(record_ids)),
            "patients": int(len(np.unique(patient_ids))),
            "classes": list(CLASS_NAMES),
        },
        "conditions": {
            "reference": {
                "condition_index": reference_index,
                "cmrr_db": REFERENCE[0],
                "z_b_ohm": REFERENCE[1],
                "adc_bits": REFERENCE[2],
                "mains_amplitude_v": 0.1,
                "mains_frequency_hz": 60.0,
                "z_a_ohm": 1_000.0,
                "adc_full_scale_v": 0.005,
            },
            "severe": {
                "condition_index": severe_index,
                "cmrr_db": SEVERE[0],
                "z_b_ohm": SEVERE[1],
                "adc_bits": SEVERE[2],
                "mains_amplitude_v": 0.1,
                "mains_frequency_hz": 60.0,
                "z_a_ohm": 1_000.0,
                "adc_full_scale_v": 0.005,
            },
            "estimand": (
                "Severe-condition macro AUROC minus reference-condition macro AUROC "
                "in percentage points"
            ),
        },
        "demographics": {
            "recorded_sex_field": "PTB-XL sex code (0=male, 1=female)",
            "age_field": "PTB-XL age at ECG recording; age=300 is placed in the 65+ group",
            "age_groups_years": [group[0] for group in AGE_GROUPS],
            "age_subgroups_are_record_level": True,
            "a_patient_can_contribute_records_to_multiple_age_groups": True,
            "gender_identity_field_available": False,
            "missing_demographic_records_excluded": 0,
        },
        "models": {
            "family": "fixed clean-trained 1D ResNet",
            "seeds": model_seeds,
            "seed_interpretation": "three fixed models; not independent patient samples",
        },
        "bootstrap": {
            "method": "paired patient-cluster percentile bootstrap",
            "replicates_requested": replicates,
            "seed": bootstrap_seed,
            "unit": "patient IDs sampled with replacement within each subgroup",
            "paired_conditions": True,
            "fixed_model_seeds_averaged_within_each_draw": model_seeds,
            "intervals": "pointwise 95% intervals; no multiplicity adjustment",
        },
        "groups": group_results,
        "input_sha256": {str(path): _sha256(path) for path in input_paths},
        "limitations": [
            "Exploratory analysis of one official test fold and three fixed models.",
            (
                "Age and recorded-sex strata are descriptive, not randomized; they "
                "do not establish causal effects or fairness certification."
            ),
            "Age=300 identifies the oldest age band but not exact age.",
            (
                "Patients can have records in multiple age-at-recording groups; "
                "patient clusters are preserved within each group."
            ),
            "Pointwise intervals are not adjusted for the six subgroup comparisons.",
            (
                "This simulated AFE analysis does not establish performance on "
                "other sites or physical hardware."
            ),
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sweep-root",
        type=Path,
        default=Path("outputs/cmrr_adc_interaction_100mv"),
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/ptbxl/ptb-xl-1.0.3"))
    parser.add_argument("--replicates", type=int, default=5_000)
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/cmrr_demographic_robustness/summary.json"),
    )
    args = parser.parse_args()
    result = analyze(
        args.sweep_root,
        args.data_dir,
        replicates=args.replicates,
        bootstrap_seed=args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
