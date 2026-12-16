"""Summarize age and recorded-sex fields for the PTB-XL fold-10 cohort."""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
from typing import Any

import pandas as pd

TARGET_CLASSES = {"NORM", "MI", "STTC", "CD", "HYP"}
SEX_LABELS = {0: "male", 1: "female"}


def summarize(data_dir: Path) -> dict[str, Any]:
    """Return record- and patient-level demographics for the labeled test fold."""
    database_path = data_dir / "ptbxl_database.csv"
    statements_path = data_dir / "scp_statements.csv"
    metadata = pd.read_csv(database_path)
    statements = pd.read_csv(statements_path)

    if "scp_code" in statements.columns:
        statements = statements.set_index("scp_code")
    elif statements.columns[0].startswith("Unnamed:"):
        statements = statements.set_index(statements.columns[0])

    is_diagnostic = (
        pd.to_numeric(statements["diagnostic"], errors="coerce")
        .fillna(0)
        .astype(bool)
    )
    class_by_code = {
        str(code): str(row["diagnostic_class"])
        for code, row in statements.loc[is_diagnostic].iterrows()
        if pd.notna(row["diagnostic_class"])
        and str(row["diagnostic_class"]) in TARGET_CLASSES
    }

    def has_target_class(value: object) -> bool:
        codes = ast.literal_eval(value) if isinstance(value, str) else {}
        if not isinstance(codes, dict):
            raise ValueError("PTB-XL scp_codes must contain a dictionary")
        return any(class_by_code.get(str(code)) for code in codes)

    records = metadata.loc[
        metadata["strat_fold"].eq(10) & metadata["scp_codes"].map(has_target_class)
    ].copy()
    if records.empty:
        raise ValueError("No PTB-XL fold-10 records matched the target classes")

    records["age"] = pd.to_numeric(records["age"], errors="coerce")
    records["sex"] = pd.to_numeric(records["sex"], errors="coerce")
    unknown_sex = records["sex"].notna() & ~records["sex"].isin(SEX_LABELS)
    if unknown_sex.any():
        raise ValueError("PTB-XL fold 10 contains an unrecognized recorded-sex code")

    patient_sex = records.groupby("patient_id")["sex"].apply(
        lambda values: tuple(int(value) for value in values.dropna().unique())
    )
    if patient_sex.map(len).gt(1).any():
        raise ValueError("Recorded-sex codes disagree across ECGs from one patient")
    patient_sex = patient_sex.map(lambda values: values[0] if values else pd.NA)

    # PTB-XL uses age=300 to protect the ages of people older than 89.
    age = records.loc[records["age"].ne(300), "age"].dropna()
    age_summary = {
        "unshifted_record_count": int(age.size),
        "missing_record_count": int(records["age"].isna().sum()),
        "privacy_code_300_count": int(records["age"].eq(300).sum()),
        "median_years": float(age.median()),
        "q1_years": float(age.quantile(0.25)),
        "q3_years": float(age.quantile(0.75)),
    }

    def counts(values: pd.Series) -> dict[str, int]:
        observed = values.dropna().astype(int).value_counts()
        return {
            SEX_LABELS[code]: int(observed.get(code, 0)) for code in SEX_LABELS
        }

    record_sex = counts(records["sex"])
    patient_sex_counts = counts(patient_sex)
    return {
        "dataset": "PTB-XL v1.0.3",
        "fold": 10,
        "target_superclasses": sorted(TARGET_CLASSES),
        "record_count": int(len(records)),
        "patient_count": int(records["patient_id"].nunique()),
        "age_at_recording_years": age_summary,
        "recorded_sex": {
            "source_field": "sex (0=male, 1=female)",
            "gender_identity_field_available": "gender" in metadata.columns,
            "record_counts": record_sex,
            "patient_counts": patient_sex_counts,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/raw/ptbxl/ptb-xl-1.0.3"),
        help="directory containing PTB-XL metadata CSVs",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("analysis/ptbxl_fold10_demographics.json"),
        help="path for the aggregate JSON summary",
    )
    args = parser.parse_args()
    summary = summarize(args.data_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
