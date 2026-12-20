"""Compare the recorded-noise AFE interaction across two frozen classifiers."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import recorded_noise_afe_adc_interaction as core

from models.dsp_baseline import feature_names, handcrafted_features
from train_baseline import _atomic_json_write

DEFAULT_ASSIGNMENTS = [20261209, 20261210, 20261211, 20261212, 20261213]
DEFAULT_SOURCES = ["bw", "em", "ma"]
BOOTSTRAP_REPLICATES = 5_000
AUROC_MARGIN_PP = 0.853
CONDITIONS = ("clean", "chain_clean", "noisy", "chain_noisy")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _interval_pp(values: np.ndarray) -> list[float]:
    finite = values[np.isfinite(values)]
    if not finite.size:
        raise ValueError("no valid patient-bootstrap draws")
    return (100.0 * np.percentile(finite, [2.5, 97.5])).tolist()


def _interaction(values: dict[str, float]) -> float:
    return (
        values["chain_noisy"]
        - values["noisy"]
        - values["chain_clean"]
        + values["clean"]
    )


def _extract_features(
    signals_v: np.ndarray,
    *,
    sampling_rate_hz: float,
    detector: dict[str, Any],
    feature_config: dict[str, Any],
    feature_count: int,
    description: str,
) -> np.ndarray:
    features = np.empty((len(signals_v), feature_count), dtype=np.float32)
    for index, signal_v in enumerate(signals_v):
        features[index] = handcrafted_features(
            signal_v,
            sampling_rate_hz,
            **detector,
            **feature_config,
        )
        if (index + 1) % 250 == 0 or index + 1 == len(signals_v):
            print(f"Extracted {description} DSP features {index + 1}/{len(signals_v)}", flush=True)
    return features


def _predict_dsp(model: dict[str, Any], features: np.ndarray) -> np.ndarray:
    probabilities = np.asarray(model["pipeline"].predict_proba(features), dtype=np.float64)
    if probabilities.ndim != 2 or probabilities.shape[1] != len(core.CLASSES):
        raise ValueError("DSP model returned an unexpected probability matrix")
    if not np.isfinite(probabilities).all():
        raise ValueError("DSP model returned non-finite probabilities")
    return probabilities


def _validate_dsp_reference(
    path: Path,
    record_ids: np.ndarray,
    labels: np.ndarray,
    probabilities: np.ndarray,
) -> float:
    expected: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            record_id = int(row["record_id"])
            target = np.asarray([int(row[f"target_{name}"]) for name in core.CLASSES])
            prediction = np.asarray(
                [float(row[f"probability_{name}"]) for name in core.CLASSES],
                dtype=np.float64,
            )
            expected[record_id] = (target, prediction)
    if list(expected) != record_ids.astype(int).tolist():
        raise ValueError("DSP reference predictions have a different fold-10 record order")
    max_error = 0.0
    for index, record_id in enumerate(record_ids.astype(int)):
        target, prediction = expected[record_id]
        if not np.array_equal(target, labels[index]):
            raise ValueError(f"DSP reference labels differ for record {record_id}")
        max_error = max(max_error, float(np.max(np.abs(prediction - probabilities[index]))))
    if max_error > 1e-8:
        raise ValueError(f"re-extracted clean DSP predictions differ by {max_error:.3g}")
    return max_error


def _load_resnet_bundle(
    root: Path,
    assignment_seed: int,
    source: str,
    model_seed: int,
) -> dict[str, dict[str, np.ndarray]]:
    clean_root = root / "clean"
    noisy_root = root / f"assignment_{assignment_seed}"
    prefix = f"seed_{model_seed}"
    return {
        "clean": core._load(clean_root / f"{prefix}_raw.npz"),
        "chain_clean": core._load(clean_root / f"{prefix}_chain.npz"),
        "noisy": core._load(noisy_root / f"{prefix}_{source}_raw.npz"),
        "chain_noisy": core._load(noisy_root / f"{prefix}_{source}_chain.npz"),
    }


def _family_bootstrap(
    model_predictions: dict[str, dict[str, np.ndarray]],
    labels: np.ndarray,
    patient_ids: np.ndarray,
    *,
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    unique_patients, patient_index = np.unique(patient_ids, return_inverse=True)
    class_indices = [
        index
        for index in range(labels.shape[1])
        if np.unique(labels[:, index]).size == 2
    ]
    auc_specs = {
        model_name: {
            condition: [
                core._WeightedBinaryAUC(labels[:, class_index], probabilities[:, class_index])
                for class_index in class_indices
            ]
            for condition, probabilities in conditions.items()
        }
        for model_name, conditions in model_predictions.items()
    }
    point_auc = {
        model_name: {
            condition: core.macro_auc(labels, probabilities)
            for condition, probabilities in conditions.items()
        }
        for model_name, conditions in model_predictions.items()
    }
    point_f1 = {
        model_name: {
            condition: core._macro_f1(labels, probabilities)
            for condition, probabilities in conditions.items()
        }
        for model_name, conditions in model_predictions.items()
    }
    point_auc_interactions = {
        model_name: _interaction(values) for model_name, values in point_auc.items()
    }
    point_f1_interactions = {
        model_name: _interaction(values) for model_name, values in point_f1.items()
    }

    names = list(model_predictions)
    draws_auc = np.full((replicates, len(names)), np.nan, dtype=np.float64)
    draws_f1 = np.full_like(draws_auc, np.nan)
    rng = np.random.default_rng(seed)
    for draw in range(replicates):
        sampled_patients = rng.integers(0, len(unique_patients), size=len(unique_patients))
        patient_weights = np.bincount(sampled_patients, minlength=len(unique_patients))
        record_weights = patient_weights[patient_index]
        try:
            for model_index, model_name in enumerate(names):
                auc_values = {
                    condition: core._weighted_macro_auc(specs, record_weights)
                    for condition, specs in auc_specs[model_name].items()
                }
                f1_values = {
                    condition: core._macro_f1(labels, probabilities, record_weights)
                    for condition, probabilities in model_predictions[model_name].items()
                }
                draws_auc[draw, model_index] = _interaction(auc_values)
                draws_f1[draw, model_index] = _interaction(f1_values)
        except ValueError:
            draws_auc[draw, :] = np.nan
            draws_f1[draw, :] = np.nan

    resnet_names = [name for name in names if name.startswith("resnet_seed_")]
    dsp_name = "dsp_single"
    if not resnet_names or dsp_name not in names:
        raise ValueError("expected ResNet seeds and one DSP model for the family comparison")
    resnet_indices = [names.index(name) for name in resnet_names]
    dsp_index = names.index(dsp_name)
    resnet_auc_draws = np.mean(draws_auc[:, resnet_indices], axis=1)
    resnet_f1_draws = np.mean(draws_f1[:, resnet_indices], axis=1)
    difference_auc_draws = resnet_auc_draws - draws_auc[:, dsp_index]
    difference_f1_draws = resnet_f1_draws - draws_f1[:, dsp_index]

    seed_rows = []
    for model_index, model_name in enumerate(names):
        if not model_name.startswith("resnet_seed_"):
            continue
        seed_rows.append(
            {
                "model_seed": int(model_name.rsplit("_", maxsplit=1)[1]),
                "auroc_interaction_pp": 100.0 * point_auc_interactions[model_name],
                "auroc_interaction_ci95_pp": _interval_pp(draws_auc[:, model_index]),
                "macro_f1_interaction_pp": 100.0 * point_f1_interactions[model_name],
                "macro_f1_interaction_ci95_pp": _interval_pp(draws_f1[:, model_index]),
            }
        )

    resnet_auc_point = float(np.mean([point_auc_interactions[name] for name in resnet_names]))
    resnet_f1_point = float(np.mean([point_f1_interactions[name] for name in resnet_names]))
    dsp_auc_point = point_auc_interactions[dsp_name]
    dsp_f1_point = point_f1_interactions[dsp_name]
    return {
        "resnet_seed_results": seed_rows,
        "resnet_family_mean": {
            "fixed_seed_count": len(resnet_names),
            "auroc_interaction_pp": 100.0 * resnet_auc_point,
            "auroc_interaction_ci95_pp": _interval_pp(resnet_auc_draws),
            "macro_f1_interaction_pp": 100.0 * resnet_f1_point,
            "macro_f1_interaction_ci95_pp": _interval_pp(resnet_f1_draws),
        },
        "dsp_single_model": {
            "auroc_interaction_pp": 100.0 * dsp_auc_point,
            "auroc_interaction_ci95_pp": _interval_pp(draws_auc[:, dsp_index]),
            "macro_f1_interaction_pp": 100.0 * dsp_f1_point,
            "macro_f1_interaction_ci95_pp": _interval_pp(draws_f1[:, dsp_index]),
        },
        "resnet_family_minus_dsp": {
            "auroc_interaction_change_pp": 100.0 * (resnet_auc_point - dsp_auc_point),
            "auroc_interaction_change_ci95_pp": _interval_pp(difference_auc_draws),
            "macro_f1_interaction_change_pp": 100.0 * (resnet_f1_point - dsp_f1_point),
            "macro_f1_interaction_change_ci95_pp": _interval_pp(difference_f1_draws),
        },
        "valid_bootstrap_replicates": int(np.count_nonzero(np.isfinite(draws_auc[:, dsp_index]))),
        "bootstrap_seed": int(seed),
    }


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    if len(set(args.assignment_seeds)) != len(args.assignment_seeds):
        raise ValueError("--assignment-seeds must be distinct")
    if len(set(args.sources)) != len(args.sources) or not args.sources:
        raise ValueError("--sources must be non-empty and contain no duplicates")
    if any(source not in {"bw", "em", "ma"} for source in args.sources):
        raise ValueError("--sources must be selected from bw, em, and ma")
    if args.replicates < 1:
        raise ValueError("--replicates must be positive")

    reference = json.loads(args.reference_results.read_text(encoding="utf-8"))
    dsp_artifact = joblib.load(args.dsp_model)
    if list(dsp_artifact["classes"]) != list(core.CLASSES):
        raise ValueError("DSP and ResNet class orders do not match")
    detector = dsp_artifact["detector"]
    feature_config = dsp_artifact["features"]
    expected_names = feature_names(int(feature_config.get("morphology_points", 61)))
    if dsp_artifact["feature_names"] != expected_names:
        raise ValueError("saved DSP feature names do not match the feature extractor")

    signals_v, labels, record_ids, patient_ids = core._load_fold10(args.ptbxl)
    clean_mv = signals_v * 1_000.0
    if (
        len(clean_mv) != reference["records"]
        or len(np.unique(patient_ids)) != reference["patients"]
    ):
        raise ValueError("DSP cohort does not match the recorded-noise reference cohort")
    args.predictions_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"Re-extracting frozen DSP baseline features for {len(clean_mv)} fold-10 records",
        flush=True,
    )

    clean_features = _extract_features(
        signals_v,
        sampling_rate_hz=core.FS,
        detector=detector,
        feature_config=feature_config,
        feature_count=len(expected_names),
        description="clean",
    )
    _, chain_clean_mv, clean_clip_fraction = core._filter_and_quantize(
        clean_mv,
        hp_cutoff_hz=args.hp_cutoff_hz,
        lp_cutoff_hz=args.lp_cutoff_hz,
    )
    chain_clean_features = _extract_features(
        chain_clean_mv / 1_000.0,
        sampling_rate_hz=core.FS,
        detector=detector,
        feature_config=feature_config,
        feature_count=len(expected_names),
        description="AFE-clean",
    )
    dsp_predictions = {
        "clean": _predict_dsp(dsp_artifact, clean_features),
        "chain_clean": _predict_dsp(dsp_artifact, chain_clean_features),
    }
    reference_clean_error = _validate_dsp_reference(
        args.dsp_test_predictions,
        record_ids,
        labels,
        dsp_predictions["clean"],
    )
    core._save_predictions(
        args.predictions_dir / "clean" / "dsp_single_raw.npz",
        labels,
        dsp_predictions["clean"],
        record_ids,
        patient_ids,
    )
    core._save_predictions(
        args.predictions_dir / "clean" / "dsp_single_chain.npz",
        labels,
        dsp_predictions["chain_clean"],
        record_ids,
        patient_ids,
    )
    print(
        f"Clean DSP reference reproduction max abs error: {reference_clean_error:.3g}",
        flush=True,
    )

    noise_windows = {
        source: core.recorded_windows(args.nstdb, source, clean_mv.shape[-1])
        for source in args.sources
    }
    window_counts = {len(values) for values in noise_windows.values()}
    if len(window_counts) != 1:
        raise ValueError("NSTDB sources must have the same number of windows")
    window_count = next(iter(window_counts))
    nstd_sha256 = {
        f"{source}.{extension}": _sha256(args.nstdb / f"{source}.{extension}")
        for source in args.sources
        for extension in ("hea", "dat")
    }

    expected_assignments = {
        int(row["seed"]): row["sha256"] for row in reference["assignments"]
    }
    assignment_rows = []
    family_rows = []
    assignment_metadata = []
    resnet_max_reproduction_error = 0.0
    for assignment_seed in args.assignment_seeds:
        rng = np.random.default_rng(assignment_seed)
        assignments = np.concatenate(
            [
                rng.permutation(window_count)
                for _ in range((len(clean_mv) + window_count - 1) // window_count)
            ]
        )[: len(clean_mv)]
        assignment_sha256 = hashlib.sha256(
            np.asarray(assignments, dtype=np.int64).tobytes()
        ).hexdigest()
        if expected_assignments.get(int(assignment_seed)) != assignment_sha256:
            raise ValueError(f"NSTDB assignment {assignment_seed} differs from the reference")
        assignment_metadata.append({"seed": int(assignment_seed), "sha256": assignment_sha256})

        for source_index, source in enumerate(args.sources):
            print(
                f"Extracting DSP features assignment={assignment_seed} source={source}",
                flush=True,
            )
            noisy_mv, achieved_snr_db = core.match_pooled_snr(
                clean_mv,
                noise_windows[source][assignments],
                core.TARGET_SNR_DB,
            )
            _, chain_noisy_mv, noisy_clip_fraction = core._filter_and_quantize(
                noisy_mv,
                hp_cutoff_hz=args.hp_cutoff_hz,
                lp_cutoff_hz=args.lp_cutoff_hz,
            )
            noisy_features = _extract_features(
                noisy_mv / 1_000.0,
                sampling_rate_hz=core.FS,
                detector=detector,
                feature_config=feature_config,
                feature_count=len(expected_names),
                description=f"{assignment_seed}-{source}-raw-noisy",
            )
            chain_noisy_features = _extract_features(
                chain_noisy_mv / 1_000.0,
                sampling_rate_hz=core.FS,
                detector=detector,
                feature_config=feature_config,
                feature_count=len(expected_names),
                description=f"{assignment_seed}-{source}-AFE-noisy",
            )
            dsp_predictions["noisy"] = _predict_dsp(dsp_artifact, noisy_features)
            dsp_predictions["chain_noisy"] = _predict_dsp(dsp_artifact, chain_noisy_features)
            noisy_root = args.predictions_dir / f"assignment_{assignment_seed}"
            core._save_predictions(
                noisy_root / f"dsp_single_{source}_raw.npz",
                labels,
                dsp_predictions["noisy"],
                record_ids,
                patient_ids,
            )
            core._save_predictions(
                noisy_root / f"dsp_single_{source}_chain.npz",
                labels,
                dsp_predictions["chain_noisy"],
                record_ids,
                patient_ids,
            )

            model_predictions: dict[str, dict[str, np.ndarray]] = {}
            for model_seed in core.MODEL_SEEDS:
                bundle = _load_resnet_bundle(
                    args.resnet_predictions,
                    assignment_seed,
                    source,
                    model_seed,
                )
                for condition in CONDITIONS:
                    core._check_aligned(
                        {"record_ids": record_ids, "patient_ids": patient_ids, "labels": labels},
                        bundle[condition],
                    )
                model_name = f"resnet_seed_{model_seed}"
                model_predictions[model_name] = {
                    condition: bundle[condition]["predictions"] for condition in CONDITIONS
                }
                reference_row = next(
                    row
                    for row in reference["assignment_results"]
                    if row["assignment_seed"] == assignment_seed
                    and row["source"] == source
                    and row["model_seed"] == model_seed
                )
                point_auc = {
                    condition: core.macro_auc(labels, values)
                    for condition, values in model_predictions[model_name].items()
                }
                point_f1 = {
                    condition: core._macro_f1(labels, values)
                    for condition, values in model_predictions[model_name].items()
                }
                errors = [
                    abs(100.0 * _interaction(point_auc) - reference_row["auroc_interaction_pp"]),
                    abs(100.0 * _interaction(point_f1) - reference_row["macro_f1_interaction_pp"]),
                ]
                resnet_max_reproduction_error = max(resnet_max_reproduction_error, *errors)
                if max(errors) > 1e-8:
                    raise ValueError(
                        f"saved ResNet predictions differ from the reference for "
                        f"assignment={assignment_seed}, source={source}, seed={model_seed}"
                    )
            model_predictions["dsp_single"] = {
                "clean": dsp_predictions["clean"],
                "chain_clean": dsp_predictions["chain_clean"],
                "noisy": dsp_predictions["noisy"],
                "chain_noisy": dsp_predictions["chain_noisy"],
            }
            bootstrap = _family_bootstrap(
                model_predictions,
                labels,
                patient_ids,
                replicates=args.replicates,
                seed=(args.bootstrap_seed + assignment_seed + source_index * 100),
            )
            family_rows.append(
                {
                    "assignment_seed": int(assignment_seed),
                    "assignment_sha256": assignment_sha256,
                    "source": source,
                    "target_pooled_snr_db": core.TARGET_SNR_DB,
                    "achieved_pooled_snr_db": float(achieved_snr_db),
                    "adc_bits": core.ADC_BITS,
                    "adc_half_range_mv": 1_000.0 * core.ADC_FULL_SCALE_V,
                    "adc_clipped_fraction_clean": clean_clip_fraction,
                    "adc_clipped_fraction_noisy": noisy_clip_fraction,
                    **bootstrap,
                }
            )
            assignment_rows.append(
                {
                    "assignment_seed": int(assignment_seed),
                    "source": source,
                    "assignment_sha256": assignment_sha256,
                    "achieved_pooled_snr_db": float(achieved_snr_db),
                    "adc_clipped_fraction_clean": clean_clip_fraction,
                    "adc_clipped_fraction_noisy": noisy_clip_fraction,
                }
            )

    summaries = []
    for source in args.sources:
        rows = [row for row in family_rows if row["source"] == source]
        resnet_values = [row["resnet_family_mean"]["auroc_interaction_pp"] for row in rows]
        dsp_values = [row["dsp_single_model"]["auroc_interaction_pp"] for row in rows]
        difference_values = [
            row["resnet_family_minus_dsp"]["auroc_interaction_change_pp"] for row in rows
        ]
        difference_intervals = [
            row["resnet_family_minus_dsp"]["auroc_interaction_change_ci95_pp"]
            for row in rows
        ]
        summaries.append(
            {
                "source": source,
                "assignment_count": len(rows),
                "mean_resnet_family_interaction_pp": float(np.mean(resnet_values)),
                "assignment_minmax_resnet_family_interaction_pp": [
                    float(np.min(resnet_values)), float(np.max(resnet_values))
                ],
                "mean_dsp_interaction_pp": float(np.mean(dsp_values)),
                "assignment_minmax_dsp_interaction_pp": [
                    float(np.min(dsp_values)), float(np.max(dsp_values))
                ],
                "mean_resnet_minus_dsp_interaction_pp": float(np.mean(difference_values)),
                "assignment_minmax_resnet_minus_dsp_interaction_pp": [
                    float(np.min(difference_values)), float(np.max(difference_values))
                ],
                "paired_patient_intervals_excluding_zero": sum(
                    interval[0] > 0 or interval[1] < 0 for interval in difference_intervals
                ),
                "paired_patient_intervals_with_endpoints_outside_1pct_margin": sum(
                    interval[0] < -AUROC_MARGIN_PP or interval[1] > AUROC_MARGIN_PP
                    for interval in difference_intervals
                ),
            }
        )

    return {
        "experiment": "recorded_noise_afe_classifier_family_interaction",
        "sampling_rate_hz": core.FS,
        "lead": core.LEAD,
        "fold": 10,
        "records": int(len(record_ids)),
        "patients": int(len(np.unique(patient_ids))),
        "sources": args.sources,
        "assignment_seeds": args.assignment_seeds,
        "assignments": assignment_metadata,
        "target_pooled_snr_db": core.TARGET_SNR_DB,
        "afe_chain": {
            "highpass_cutoff_hz": args.hp_cutoff_hz,
            "lowpass_cutoff_hz": args.lp_cutoff_hz,
            "adc_bits": core.ADC_BITS,
            "adc_half_range_mv": 1_000.0 * core.ADC_FULL_SCALE_V,
        },
        "dsp_baseline": {
            "artifact_sha256": _sha256(args.dsp_model),
            "test_predictions_sha256": _sha256(args.dsp_test_predictions),
            "selected_c": dsp_artifact["selected_c"],
            "threshold": dsp_artifact["threshold"],
            "feature_count": len(expected_names),
            "clean_reference_max_abs_error": reference_clean_error,
            "model_count": 1,
        },
        "resnet_baseline": {
            "model_seeds": core.MODEL_SEEDS,
            "interaction_reference_max_abs_error_pp": resnet_max_reproduction_error,
        },
        "nstdb_sha256": nstd_sha256,
        "patient_bootstrap_replicates": args.replicates,
        "bootstrap_seed": args.bootstrap_seed,
        "primary_contrast": (
            "Compare the recorded-noise-by-AFE interaction for the fixed DSP logistic "
            "baseline with the mean interaction across three fixed ResNet seeds, using "
            "the same fold-10 patient resamples for all four conditions and both families."
        ),
        "assignment_results": assignment_rows,
        "classifier_family_results": family_rows,
        "summaries_by_source": summaries,
        "inference_limit": (
            "The DSP family is one deterministic model and ResNet is represented by three "
            "fixed seeds. Patient-bootstrap intervals condition on these models and the "
            "five assignments, which permute windows from the same three NSTDB recordings. "
            "Intervals are pointwise and unadjusted. The approximate ±0.853 pp margin is "
            "not a formal equivalence test. This comparison uses one lead and one test fold."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ptbxl", type=Path, required=True)
    parser.add_argument("--nstdb", type=Path, required=True)
    parser.add_argument("--dsp-model", type=Path, required=True)
    parser.add_argument("--dsp-test-predictions", type=Path, required=True)
    parser.add_argument("--reference-results", type=Path, required=True)
    parser.add_argument("--resnet-predictions", type=Path, required=True)
    parser.add_argument("--predictions-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--assignment-seeds", nargs="+", type=int, default=DEFAULT_ASSIGNMENTS)
    parser.add_argument("--sources", nargs="+", default=DEFAULT_SOURCES)
    parser.add_argument("--replicates", type=int, default=BOOTSTRAP_REPLICATES)
    parser.add_argument("--bootstrap-seed", type=int, default=20261215)
    parser.add_argument("--hp-cutoff-hz", type=float, default=0.05)
    parser.add_argument("--lp-cutoff-hz", type=float, default=150.0)
    args = parser.parse_args()
    result = evaluate(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    _atomic_json_write(result, args.output)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "records": result["records"],
                "patients": result["patients"],
                "condition_count": len(result["classifier_family_results"]),
                "summaries_by_source": result["summaries_by_source"],
                "dsp_clean_reproduction_error": result["dsp_baseline"][
                    "clean_reference_max_abs_error"
                ],
                "resnet_reference_error_pp": result["resnet_baseline"][
                    "interaction_reference_max_abs_error_pp"
                ],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
