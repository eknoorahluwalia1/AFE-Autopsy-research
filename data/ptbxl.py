"""PTB-XL loading helpers for the clean ECG baseline."""

from __future__ import annotations

import ast
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

CLASSES = ("NORM", "MI", "STTC", "CD", "HYP")
CACHE_PROGRESS_EVERY = 128
CACHE_FORMAT_VERSION = 1


@dataclass(frozen=True)
class PTBXLData:
    """Single-lead signals and superclass labels, with official PTB-XL folds."""

    signals_v: np.ndarray
    labels: np.ndarray
    folds: np.ndarray
    record_ids: np.ndarray
    patient_ids: np.ndarray
    skipped_unlabeled: int


def _parse_scp_codes(value: object) -> dict[str, float]:
    if isinstance(value, dict):
        parsed = value
    elif value is None or (isinstance(value, float) and np.isnan(value)):
        return {}
    else:
        parsed = ast.literal_eval(str(value))
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected PTB-XL scp_codes to contain a dictionary, got {type(parsed)}")
    return parsed


def _unit_scale_to_volts(unit: str) -> float:
    scale = {"v": 1.0, "mv": 1e-3, "uv": 1e-6, "µv": 1e-6}
    key = unit.strip().lower()
    if key not in scale:
        raise ValueError(f"Unsupported WFDB signal unit {unit!r}; expected V, mV, or uV")
    return scale[key]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _cache_manifest(
    database_file: Path,
    statements_file: Path,
    records: list[tuple[str, int, str, int, np.ndarray]],
    skipped_unlabeled: int,
    lead: str,
    sampling_rate: int,
    duration_seconds: float,
    num_samples: int,
) -> dict[str, Any]:
    identity = hashlib.sha256()
    for relative_path, fold, record_id, _patient_id, target in records:
        identity.update(relative_path.encode("utf-8"))
        identity.update(b"\0")
        identity.update(np.asarray([fold, int(record_id)], dtype=np.int64).tobytes())
        identity.update(np.ascontiguousarray(target, dtype=np.float32).tobytes())
    return {
        "format_version": CACHE_FORMAT_VERSION,
        "lead": lead,
        "sampling_rate": int(sampling_rate),
        "duration_seconds": float(duration_seconds),
        "shape": [len(records), int(num_samples)],
        "dtype": "float32",
        "skipped_unlabeled": int(skipped_unlabeled),
        "input_identity": identity.hexdigest(),
        "source_sha256": {
            "ptbxl_database.csv": _sha256_file(database_file),
            "scp_statements.csv": _sha256_file(statements_file),
        },
    }


def _atomic_json_write(value: dict[str, Any], path: Path) -> None:
    temporary_path = path.with_name(path.name + ".tmp")
    temporary_path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary_path, path)


def _load_cached_signals(cache_dir: Path, expected_manifest: dict[str, Any]) -> np.ndarray:
    manifest_path = cache_dir / "manifest.json"
    signals_path = cache_dir / "signals_v.npy"
    if not manifest_path.is_file() or not signals_path.is_file():
        raise FileNotFoundError(
            f"PTB-XL cache {cache_dir} is incomplete; run `python -m data.cache_ptbxl` first."
        )
    cached_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if cached_manifest != expected_manifest:
        raise ValueError(
            f"PTB-XL cache {cache_dir} does not match this dataset/configuration; "
            "use a separate cache directory."
        )
    signals = np.load(signals_path, mmap_mode="c")
    if list(signals.shape) != expected_manifest["shape"] or signals.dtype != np.float32:
        raise ValueError(f"PTB-XL signal cache {signals_path} has the wrong shape or dtype")
    return signals


def _write_cache_progress(path: Path, manifest: dict[str, Any], next_index: int) -> None:
    _atomic_json_write(
        {"manifest": manifest, "next_index": int(next_index)}, path
    )


def _read_record_signal(
    root: Path,
    relative_path: str,
    lead: str,
    sampling_rate: int,
    num_samples: int,
) -> np.ndarray:
    try:
        import wfdb
    except ImportError as exc:
        raise RuntimeError("Install requirements.txt to load PTB-XL data") from exc

    record_path = root / relative_path
    signal, fields = wfdb.rdsamp(str(record_path))
    actual_rate = float(fields["fs"])
    if actual_rate != sampling_rate:
        raise ValueError(
            f"Expected {sampling_rate} Hz for {record_path}, found {actual_rate} Hz. "
            "Use the matching PTB-XL filename column and sampling_rate."
        )
    names = list(fields["sig_name"])
    if lead not in names:
        raise ValueError(
            f"Lead {lead!r} is missing from {record_path}; available leads: {names}"
        )
    lead_index = names.index(lead)
    units = list(fields["units"])
    if len(units) != len(names):
        raise ValueError(f"WFDB lead/unit metadata does not match in {record_path}")
    scale = _unit_scale_to_volts(units[lead_index])
    values = signal[:, lead_index].astype(np.float32, copy=False) * scale
    output = np.zeros(num_samples, dtype=np.float32)
    count = min(len(values), num_samples)
    output[:count] = values[:count]
    return output


def _build_cached_signals(
    cache_dir: Path,
    root: Path,
    records: list[tuple[str, int, str, int, np.ndarray]],
    manifest: dict[str, Any],
    lead: str,
    sampling_rate: int,
    num_samples: int,
) -> np.ndarray:
    cache_dir.mkdir(parents=True, exist_ok=True)
    signals_path = cache_dir / "signals_v.npy"
    partial_path = cache_dir / "signals_v.partial.npy"
    progress_path = cache_dir / "progress.json"
    manifest_path = cache_dir / "manifest.json"

    if manifest_path.is_file():
        return _load_cached_signals(cache_dir, manifest)

    if signals_path.is_file():
        if progress_path.is_file():
            progress = json.loads(progress_path.read_text(encoding="utf-8"))
            if (
                progress.get("manifest") == manifest
                and progress.get("next_index") == len(records)
            ):
                signals = np.load(signals_path, mmap_mode="c")
                if list(signals.shape) != manifest["shape"] or signals.dtype != np.float32:
                    raise ValueError(
                        f"PTB-XL signal cache {signals_path} has the wrong shape or dtype"
                    )
                _atomic_json_write(manifest, manifest_path)
                return signals
        raise FileExistsError(
            f"Unverified PTB-XL cache file exists at {signals_path}; preserve it and "
            "choose a new cache directory."
        )

    if progress_path.is_file():
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        if progress.get("manifest") != manifest:
            raise ValueError(
                f"Partial PTB-XL cache {cache_dir} belongs to a different input; "
                "preserve it and choose a new cache directory."
            )
        if not partial_path.is_file():
            raise FileNotFoundError(
                f"PTB-XL cache progress exists without {partial_path}; preserve the "
                "directory and investigate."
            )
        start_index = int(progress["next_index"])
        if not 0 <= start_index <= len(records):
            raise ValueError(f"Invalid PTB-XL cache progress index {start_index}")
        signals = np.load(partial_path, mmap_mode="r+")
        if list(signals.shape) != manifest["shape"] or signals.dtype != np.float32:
            raise ValueError(
                f"Partial PTB-XL signal cache {partial_path} has the wrong shape or dtype"
            )
    else:
        start_index = 0
        signals = np.lib.format.open_memmap(
            partial_path,
            mode="w+",
            dtype=np.float32,
            shape=tuple(manifest["shape"]),
        )
        _write_cache_progress(progress_path, manifest, 0)

    for index in range(start_index, len(records)):
        relative_path, _, _, _, _ = records[index]
        signals[index] = _read_record_signal(
            root, relative_path, lead, sampling_rate, num_samples
        )
        next_index = index + 1
        if next_index % CACHE_PROGRESS_EVERY == 0 or next_index == len(records):
            signals.flush()
            _write_cache_progress(progress_path, manifest, next_index)

    signals.flush()
    _write_cache_progress(progress_path, manifest, len(records))
    signals._mmap.close()
    del signals
    os.replace(partial_path, signals_path)
    _atomic_json_write(manifest, manifest_path)
    return np.load(signals_path, mmap_mode="c")


def load_ptbxl(
    data_dir: str | Path,
    lead: str = "II",
    sampling_rate: int = 500,
    duration_seconds: float = 10.0,
    cache_dir: str | Path | None = None,
    cache_mode: str | None = None,
) -> PTBXLData:
    """Load a single lead and five diagnostic labels from PTB-XL.

    Labels follow the diagnostic superclass mapping in ``scp_statements.csv``.
    Records without one of the five target labels are skipped. Signals are
    returned in volts so they can later pass through the AFE simulator.
    """
    try:
        import pandas as pd
    except ImportError as exc:
        raise RuntimeError("Install requirements.txt to load PTB-XL data") from exc

    if cache_mode not in (None, "read", "build"):
        raise ValueError("cache_mode must be None, 'read', or 'build'")
    if (cache_dir is None) != (cache_mode is None):
        raise ValueError("cache_dir and cache_mode must be supplied together")

    root = Path(data_dir).expanduser().resolve()
    database_file = root / "ptbxl_database.csv"
    statements_file = root / "scp_statements.csv"
    for path in (database_file, statements_file):
        if not path.is_file():
            raise FileNotFoundError(
                f"Could not find {path}. Download PTB-XL with `python data/download.py ptbxl`."
            )

    metadata = pd.read_csv(database_file)
    statements = pd.read_csv(statements_file)
    if "scp_code" in statements.columns:
        statements = statements.set_index("scp_code")
    elif statements.columns[0].startswith("Unnamed:"):
        # PTB-XL 1.0.3 stores SCP codes in the CSV index without a column name.
        statements = statements.set_index(statements.columns[0])
    for required in ("diagnostic", "diagnostic_class"):
        if required not in statements.columns:
            raise ValueError(f"{statements_file} is missing the {required!r} column")
    filename_columns = {100: "filename_lr", 500: "filename_hr"}
    try:
        filename_column = filename_columns[sampling_rate]
    except KeyError as exc:
        raise ValueError(
            f"PTB-XL provides configured 100 Hz and 500 Hz records, not {sampling_rate} Hz"
        ) from exc

    for required in ("ecg_id", "strat_fold", "scp_codes", filename_column):
        if required not in metadata.columns:
            raise ValueError(f"{database_file} is missing the {required!r} column")

    is_diagnostic = pd.to_numeric(statements["diagnostic"], errors="coerce").fillna(0).astype(bool)
    superclass_by_code = {
        str(code): str(row["diagnostic_class"])
        for code, row in statements.loc[is_diagnostic].iterrows()
        if pd.notna(row["diagnostic_class"])
        and str(row["diagnostic_class"]) in CLASSES
    }

    num_samples = int(round(sampling_rate * duration_seconds))
    if num_samples < 1:
        raise ValueError("duration_seconds and sampling_rate must produce at least one sample")

    records: list[tuple[str, int, str, int, np.ndarray]] = []
    skipped_unlabeled = 0
    for row in metadata.itertuples(index=False):
        fold = int(row.strat_fold)
        if fold not in range(1, 11):
            raise ValueError(f"Unexpected PTB-XL official fold {fold} for ECG {row.ecg_id}")

        labels = np.zeros(len(CLASSES), dtype=np.float32)
        code_values = _parse_scp_codes(row.scp_codes)
        for code in code_values:
            superclass = superclass_by_code.get(str(code))
            if superclass is not None:
                labels[CLASSES.index(superclass)] = 1.0
        if not labels.any():
            skipped_unlabeled += 1
            continue
        records.append(
            (str(getattr(row, filename_column)), fold, str(row.ecg_id), int(row.patient_id), labels)
        )

    if not records:
        raise ValueError("No labeled PTB-XL records were found")

    labels = np.stack([target for _, _, _, _, target in records]).astype(np.float32, copy=False)
    folds = np.fromiter((fold for _, fold, _, _, _ in records), dtype=np.int8, count=len(records))
    record_ids = np.fromiter(
        (int(record_id) for _, _, record_id, _, _ in records), dtype=np.int32, count=len(records)
    )
    patient_ids = np.fromiter(
        (patient_id for _, _, _, patient_id, _ in records), dtype=np.int32, count=len(records)
    )

    if cache_mode is not None:
        resolved_cache_dir = Path(cache_dir).expanduser().resolve()
        manifest = _cache_manifest(
            database_file,
            statements_file,
            records,
            skipped_unlabeled,
            lead,
            sampling_rate,
            duration_seconds,
            num_samples,
        )
        if cache_mode == "read":
            signals = _load_cached_signals(resolved_cache_dir, manifest)
        else:
            signals = _build_cached_signals(
                resolved_cache_dir,
                root,
                records,
                manifest,
                lead,
                sampling_rate,
                num_samples,
            )
    else:
        signals = np.empty((len(records), num_samples), dtype=np.float32)
        for index, (relative_path, _, _, _, _) in enumerate(records):
            signals[index] = _read_record_signal(
                root, relative_path, lead, sampling_rate, num_samples
            )

    return PTBXLData(
        signals_v=signals,
        labels=labels,
        folds=folds,
        record_ids=record_ids,
        patient_ids=patient_ids,
        skipped_unlabeled=skipped_unlabeled,
    )
