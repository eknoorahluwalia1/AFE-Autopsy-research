"""Compare recorded-noise AFE interactions across high-pass cutoffs."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np
import recorded_noise_afe_adc_interaction as core

from analysis.evaluate_recorded_noise import match_pooled_snr, recorded_windows

DEFAULT_ASSIGNMENTS = [20261209, 20261210, 20261211, 20261212, 20261213]
DEFAULT_SOURCES = ["bw", "em", "ma"]
DEFAULT_CUTOFFS = [0.5, 0.67, 1.0]
NOMINAL_HP_HZ = 0.05
LP_CUTOFF_HZ = 150.0


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _cutoff_slug(cutoff: float) -> str:
    return f"{cutoff:g}".replace(".", "p")


def _interval_pp(values: np.ndarray) -> list[float]:
    finite = values[np.isfinite(values)]
    if not finite.size:
        raise ValueError("no valid patient-bootstrap draws")
    return (100.0 * np.percentile(finite, [2.5, 97.5])).tolist()


def _paired_cutoff_bootstrap(
    clean: dict[str, np.ndarray],
    chain_clean: dict[float, dict[str, np.ndarray]],
    noisy: dict[str, np.ndarray],
    chain_noisy: dict[float, dict[str, np.ndarray]],
    cutoffs: list[float],
    *,
    replicates: int,
    seed: int,
) -> dict[float, dict[str, Any]]:
    """Bootstrap all cutoff contrasts with identical patient resamples."""
    for current in [noisy, *chain_clean.values(), *chain_noisy.values()]:
        core._check_aligned(clean, current)

    labels = clean["labels"]
    patient_ids = clean["patient_ids"]
    unique_patients, patient_index = np.unique(patient_ids, return_inverse=True)
    class_indices = [
        index
        for index in range(labels.shape[1])
        if np.unique(labels[:, index]).size == 2
    ]

    predictions: dict[str, np.ndarray] = {
        "clean": clean["predictions"],
        "noisy": noisy["predictions"],
    }
    for cutoff in cutoffs:
        slug = _cutoff_slug(cutoff)
        predictions[f"chain_clean_{slug}"] = chain_clean[cutoff]["predictions"]
        predictions[f"chain_noisy_{slug}"] = chain_noisy[cutoff]["predictions"]

    auc_specs = {
        name: [
            core._WeightedBinaryAUC(labels[:, index], values[:, index])
            for index in class_indices
        ]
        for name, values in predictions.items()
    }
    point_auc = {
        name: core.macro_auc(labels, values) for name, values in predictions.items()
    }
    point_f1 = {
        name: core._macro_f1(labels, values) for name, values in predictions.items()
    }

    point_interaction_auc: dict[float, float] = {}
    point_interaction_f1: dict[float, float] = {}
    draw_interaction_auc = {
        cutoff: np.full(replicates, np.nan, dtype=np.float64) for cutoff in cutoffs
    }
    draw_delta_auc = {
        cutoff: np.full(replicates, np.nan, dtype=np.float64) for cutoff in cutoffs
    }
    draw_interaction_f1 = {
        cutoff: np.full(replicates, np.nan, dtype=np.float64) for cutoff in cutoffs
    }
    draw_delta_f1 = {
        cutoff: np.full(replicates, np.nan, dtype=np.float64) for cutoff in cutoffs
    }

    for cutoff in cutoffs:
        slug = _cutoff_slug(cutoff)
        point_interaction_auc[cutoff] = 100.0 * (
            (point_auc[f"chain_noisy_{slug}"] - point_auc["noisy"])
            - (point_auc[f"chain_clean_{slug}"] - point_auc["clean"])
        )
        point_interaction_f1[cutoff] = 100.0 * (
            (point_f1[f"chain_noisy_{slug}"] - point_f1["noisy"])
            - (point_f1[f"chain_clean_{slug}"] - point_f1["clean"])
        )

    rng = np.random.default_rng(seed)
    nominal_cutoff = cutoffs[0]
    for draw in range(replicates):
        sampled_patients = rng.integers(
            0, len(unique_patients), size=len(unique_patients)
        )
        patient_weights = np.bincount(sampled_patients, minlength=len(unique_patients))
        record_weights = patient_weights[patient_index]

        f1_scores = {
            name: core._macro_f1(labels, values, record_weights)
            for name, values in predictions.items()
        }
        nominal_slug = _cutoff_slug(nominal_cutoff)
        nominal_f1 = (
            (f1_scores[f"chain_noisy_{nominal_slug}"] - f1_scores["noisy"])
            - (f1_scores[f"chain_clean_{nominal_slug}"] - f1_scores["clean"])
        )
        for cutoff in cutoffs:
            slug = _cutoff_slug(cutoff)
            interaction_f1 = (
                (f1_scores[f"chain_noisy_{slug}"] - f1_scores["noisy"])
                - (f1_scores[f"chain_clean_{slug}"] - f1_scores["clean"])
            )
            draw_interaction_f1[cutoff][draw] = interaction_f1
            draw_delta_f1[cutoff][draw] = interaction_f1 - nominal_f1

        auc_scores: dict[str, float]
        try:
            auc_scores = {
                name: core._weighted_macro_auc(specs, record_weights)
                for name, specs in auc_specs.items()
            }
        except ValueError:
            continue

        nominal_auc = (
            (auc_scores[f"chain_noisy_{nominal_slug}"] - auc_scores["noisy"])
            - (auc_scores[f"chain_clean_{nominal_slug}"] - auc_scores["clean"])
        )
        for cutoff in cutoffs:
            slug = _cutoff_slug(cutoff)
            interaction_auc = (
                (auc_scores[f"chain_noisy_{slug}"] - auc_scores["noisy"])
                - (auc_scores[f"chain_clean_{slug}"] - auc_scores["clean"])
            )
            draw_interaction_auc[cutoff][draw] = interaction_auc
            draw_delta_auc[cutoff][draw] = interaction_auc - nominal_auc

    results: dict[float, dict[str, Any]] = {}
    for cutoff in cutoffs:
        results[cutoff] = {
            "chain_clean_macro_auroc": point_auc[
                f"chain_clean_{_cutoff_slug(cutoff)}"
            ],
            "chain_noisy_macro_auroc": point_auc[
                f"chain_noisy_{_cutoff_slug(cutoff)}"
            ],
            "interaction_pp": point_interaction_auc[cutoff],
            "interaction_ci95_pp": _interval_pp(draw_interaction_auc[cutoff]),
            "interaction_delta_vs_0p05_pp": point_interaction_auc[cutoff]
            - point_interaction_auc[nominal_cutoff],
            "interaction_delta_vs_0p05_ci95_pp": _interval_pp(draw_delta_auc[cutoff]),
            "macro_f1_interaction_pp": point_interaction_f1[cutoff],
            "macro_f1_interaction_ci95_pp": _interval_pp(
                draw_interaction_f1[cutoff]
            ),
            "macro_f1_delta_vs_0p05_pp": point_interaction_f1[cutoff]
            - point_interaction_f1[nominal_cutoff],
            "macro_f1_delta_vs_0p05_ci95_pp": _interval_pp(draw_delta_f1[cutoff]),
            "valid_bootstrap_replicates": int(
                np.count_nonzero(np.isfinite(draw_interaction_auc[cutoff]))
            ),
            "macro_f1_valid_bootstrap_replicates": int(
                np.count_nonzero(np.isfinite(draw_interaction_f1[cutoff]))
            ),
            "bootstrap_seed": int(seed),
        }
    return results


def _load_reference_predictions(
    directory: Path, assignment_seed: int | None, model_seed: int, source: str | None
) -> dict[str, np.ndarray]:
    if assignment_seed is None:
        path = directory / "clean" / f"seed_{model_seed}_raw.npz"
    else:
        path = (
            directory
            / f"assignment_{assignment_seed}"
            / f"seed_{model_seed}_{source}_raw.npz"
        )
    if not path.is_file():
        raise FileNotFoundError(f"the nominal run prediction is missing: {path}")
    return core._load_archive(path)


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    if args.replicates < 1:
        raise ValueError("--replicates must be positive")
    if len(set(args.assignment_seeds)) != len(args.assignment_seeds):
        raise ValueError("--assignment-seeds must be distinct")
    if len(set(args.sources)) != len(args.sources) or not args.sources:
        raise ValueError("--sources must be non-empty and contain no duplicates")
    if any(source not in {"bw", "em", "ma"} for source in args.sources):
        raise ValueError("--sources must be selected from bw, em, and ma")
    if not args.hp_cutoffs or len(set(args.hp_cutoffs)) != len(args.hp_cutoffs):
        raise ValueError("--hp-cutoffs must be non-empty and contain no duplicates")
    if any(cutoff <= 0 or cutoff >= core.ANALOG_FS / 2 for cutoff in args.hp_cutoffs):
        raise ValueError("high-pass cutoffs must be between 0 and the analog Nyquist")
    if NOMINAL_HP_HZ in args.hp_cutoffs:
        raise ValueError("--hp-cutoffs are alternatives; 0.05 Hz is loaded from the nominal run")

    reference_results = json.loads(args.reference_results.read_text(encoding="utf-8"))
    if reference_results["afe_chain"]["highpass_cutoff_hz"] != NOMINAL_HP_HZ:
        raise ValueError("reference aggregate is not the 0.05 Hz nominal run")
    if reference_results["afe_chain"]["lowpass_cutoff_hz"] != LP_CUTOFF_HZ:
        raise ValueError("reference aggregate does not use the 150 Hz low-pass")
    if reference_results["sources"] != args.sources:
        raise ValueError("--sources differ from the nominal run")
    if reference_results["assignment_seeds"] != args.assignment_seeds:
        raise ValueError("--assignment-seeds differ from the nominal run")

    device = core._device_for(args.device)
    models = core._load_models(core.MODEL_SEEDS, args.baseline_dir, device, core.LEAD, core.FS)
    signals_v, labels, record_ids, patient_ids = core._load_fold10(args.ptbxl)
    clean_mv = signals_v * 1_000.0
    if len(clean_mv) != 2_158 or len(np.unique(patient_ids)) != 1_877:
        raise ValueError("expected the 2,158-record, 1,877-patient PTB-XL fold-10 cohort")

    checkpoint_hashes = {
        str(seed): core._sha256(args.baseline_dir / f"seed_{seed}" / "best.pt")
        for seed in core.MODEL_SEEDS
    }
    if checkpoint_hashes != reference_results["afe_chain"]["model_checkpoint_sha256"]:
        raise ValueError("local checkpoint hashes do not match the nominal PR #36 run")

    source_hashes = {
        f"{source}.{extension}": _sha256(args.nstdb / f"{source}.{extension}")
        for source in args.sources
        for extension in ("hea", "dat")
    }
    if source_hashes != reference_results["nstdb_sha256"]:
        raise ValueError("NSTDB files do not match the nominal PR #36 run")

    assignment_metadata = {
        item["seed"]: item["sha256"] for item in reference_results["assignments"]
    }
    base_assignment_rows = {
        (row["assignment_seed"], row["source"], row["model_seed"]): row
        for row in reference_results["assignment_results"]
    }
    noise_windows = {
        source: recorded_windows(args.nstdb, source, clean_mv.shape[-1])
        for source in args.sources
    }
    window_counts = {len(windows) for windows in noise_windows.values()}
    if len(window_counts) != 1:
        raise ValueError("NSTDB sources must have the same number of windows")
    window_count = next(iter(window_counts))

    assignments: dict[int, np.ndarray] = {}
    for assignment_seed in args.assignment_seeds:
        rng = np.random.default_rng(assignment_seed)
        current = np.concatenate(
            [
                rng.permutation(window_count)
                for _ in range((len(clean_mv) + window_count - 1) // window_count)
            ]
        )[: len(clean_mv)]
        digest = hashlib.sha256(np.asarray(current, dtype=np.int64).tobytes()).hexdigest()
        if digest != assignment_metadata[assignment_seed]:
            raise ValueError(f"assignment {assignment_seed} differs from nominal run")
        assignments[assignment_seed] = current

    nominal_predictions = args.reference_predictions
    raw_clean_by_seed = {
        seed: _load_reference_predictions(nominal_predictions, None, seed, None)
        for seed in core.MODEL_SEEDS
    }
    nominal_chain_clean_by_seed = {
        seed: core._load_archive(
            nominal_predictions / "clean" / f"seed_{seed}_chain.npz"
        )
        for seed in core.MODEL_SEEDS
    }
    for seed in core.MODEL_SEEDS:
        for reference in (raw_clean_by_seed[seed], nominal_chain_clean_by_seed[seed]):
            if not np.array_equal(reference["record_ids"], record_ids):
                raise ValueError(f"nominal seed {seed} record IDs do not match PTB-XL")
            if not np.array_equal(reference["patient_ids"], patient_ids):
                raise ValueError(f"nominal seed {seed} patient IDs do not match PTB-XL")
            if not np.array_equal(reference["labels"], labels):
                raise ValueError(f"nominal seed {seed} labels do not match PTB-XL")

    cutoffs = [NOMINAL_HP_HZ, *args.hp_cutoffs]
    predictions_dir = args.predictions_dir
    predictions_dir.mkdir(parents=True, exist_ok=True)
    chain_clean_by_cutoff: dict[float, dict[int, dict[str, np.ndarray]]] = {
        NOMINAL_HP_HZ: nominal_chain_clean_by_seed
    }
    clip_fractions_clean: dict[float, float] = {
        NOMINAL_HP_HZ: float(
            reference_results["assignment_results"][0]["adc_clipped_fraction_clean"]
        )
    }

    print(f"Evaluating {len(clean_mv)} fold-10 records on {device}", flush=True)
    for cutoff in args.hp_cutoffs:
        _, chain_clean_mv, clipped_fraction = core._filter_and_quantize(
            clean_mv, hp_cutoff_hz=cutoff, lp_cutoff_hz=LP_CUTOFF_HZ
        )
        clip_fractions_clean[cutoff] = clipped_fraction
        chain_clean_by_cutoff[cutoff] = {}
        cutoff_dir = predictions_dir / f"hp_{_cutoff_slug(cutoff)}"
        for model_seed, model in models.items():
            _, probabilities = core._evaluate(
                model,
                chain_clean_mv,
                labels,
                args.batch_size,
                device,
                return_predictions=True,
            )
            prediction = core._save_predictions(
                cutoff_dir / "clean" / f"seed_{model_seed}_chain.npz",
                labels,
                probabilities,
                record_ids,
                patient_ids,
            )
            core._check_aligned(raw_clean_by_seed[model_seed], prediction)
            chain_clean_by_cutoff[cutoff][model_seed] = prediction

    assignment_rows: list[dict[str, Any]] = []
    for assignment_seed in args.assignment_seeds:
        print(f"Evaluating assignment={assignment_seed}", flush=True)
        assigned_windows = assignments[assignment_seed]
        for source_index, source in enumerate(args.sources):
            noise = noise_windows[source][assigned_windows]
            noisy_mv, achieved_snr_db = match_pooled_snr(
                clean_mv, noise, core.TARGET_SNR_DB
            )
            chain_noisy_by_cutoff: dict[float, dict[int, dict[str, np.ndarray]]] = {
                NOMINAL_HP_HZ: {}
            }
            clip_fractions_noisy: dict[float, float] = {}
            for model_seed in core.MODEL_SEEDS:
                expected = base_assignment_rows[(assignment_seed, source, model_seed)]
                if abs(achieved_snr_db - expected["achieved_pooled_snr_db"]) > 1e-6:
                    raise ValueError("achieved pooled SNR differs from nominal run")
                raw_noisy = _load_reference_predictions(
                    nominal_predictions, assignment_seed, model_seed, source
                )
                nominal_chain_noisy = core._load_archive(
                    nominal_predictions
                    / f"assignment_{assignment_seed}"
                    / f"seed_{model_seed}_{source}_chain.npz"
                )
                core._check_aligned(raw_clean_by_seed[model_seed], raw_noisy)
                core._check_aligned(raw_clean_by_seed[model_seed], nominal_chain_noisy)
                chain_noisy_by_cutoff[NOMINAL_HP_HZ][model_seed] = nominal_chain_noisy

            for cutoff in args.hp_cutoffs:
                _, chain_noisy_mv, clipped_fraction = core._filter_and_quantize(
                    noisy_mv, hp_cutoff_hz=cutoff, lp_cutoff_hz=LP_CUTOFF_HZ
                )
                clip_fractions_noisy[cutoff] = clipped_fraction
                chain_noisy_by_cutoff[cutoff] = {}
                cutoff_dir = predictions_dir / f"hp_{_cutoff_slug(cutoff)}"
                for model_seed, model in models.items():
                    _, probabilities = core._evaluate(
                        model,
                        chain_noisy_mv,
                        labels,
                        args.batch_size,
                        device,
                        return_predictions=True,
                    )
                    prediction = core._save_predictions(
                        cutoff_dir
                        / f"assignment_{assignment_seed}"
                        / f"seed_{model_seed}_{source}_chain.npz",
                        labels,
                        probabilities,
                        record_ids,
                        patient_ids,
                    )
                    core._check_aligned(raw_clean_by_seed[model_seed], prediction)
                    chain_noisy_by_cutoff[cutoff][model_seed] = prediction

            for model_seed in core.MODEL_SEEDS:
                raw_noisy = _load_reference_predictions(
                    nominal_predictions, assignment_seed, model_seed, source
                )
                chain_clean = {
                    cutoff: chain_clean_by_cutoff[cutoff][model_seed]
                    for cutoff in cutoffs
                }
                chain_noisy = {
                    cutoff: chain_noisy_by_cutoff[cutoff][model_seed]
                    for cutoff in cutoffs
                }
                cutoff_results = _paired_cutoff_bootstrap(
                    raw_clean_by_seed[model_seed],
                    chain_clean,
                    raw_noisy,
                    chain_noisy,
                    cutoffs,
                    replicates=args.replicates,
                    seed=(
                        args.bootstrap_seed
                        + assignment_seed
                        + model_seed * 1_000
                        + source_index * 100
                    ),
                )
                base = base_assignment_rows[(assignment_seed, source, model_seed)]
                nominal = cutoff_results[NOMINAL_HP_HZ]
                if nominal["bootstrap_seed"] != int(base["bootstrap_seed"]):
                    raise ValueError("nominal bootstrap seed differs from PR #36")
                nominal_checks = (
                    ("interaction_pp", "auroc_interaction_pp"),
                    ("interaction_ci95_pp", "auroc_interaction_ci95_pp"),
                    ("macro_f1_interaction_pp", "macro_f1_interaction_pp"),
                    ("macro_f1_interaction_ci95_pp", "macro_f1_interaction_ci95_pp"),
                )
                for actual_key, expected_key in nominal_checks:
                    if not np.allclose(
                        nominal[actual_key], base[expected_key], rtol=0, atol=1e-10
                    ):
                        raise ValueError(
                            f"nominal PR #36 value {actual_key} changed for "
                            f"assignment={assignment_seed}, source={source}, "
                            f"model_seed={model_seed}: computed="
                            f"{nominal[actual_key]!r}, "
                            f"PR #36={base[expected_key]!r}"
                        )
                for cutoff, result in cutoff_results.items():
                    assignment_rows.append(
                        {
                            "assignment_seed": int(assignment_seed),
                            "assignment_sha256": assignment_metadata[assignment_seed],
                            "source": source,
                            "model_seed": int(model_seed),
                            "highpass_cutoff_hz": float(cutoff),
                            "lowpass_cutoff_hz": LP_CUTOFF_HZ,
                            "achieved_pooled_snr_db": float(achieved_snr_db),
                            "adc_clipped_fraction_clean": clip_fractions_clean[cutoff],
                            "adc_clipped_fraction_noisy": (
                                float(base["adc_clipped_fraction_noisy"])
                                if cutoff == NOMINAL_HP_HZ
                                else clip_fractions_noisy[cutoff]
                            ),
                            **result,
                        }
                    )

    grouped: dict[tuple[str, float], list[dict[str, Any]]] = defaultdict(list)
    for row in assignment_rows:
        grouped[(row["source"], row["highpass_cutoff_hz"])].append(row)
    summaries = []
    for (source, cutoff), rows in sorted(grouped.items()):
        interactions = [row["interaction_pp"] for row in rows]
        deltas = [row["interaction_delta_vs_0p05_pp"] for row in rows]
        interaction_cis = [row["interaction_ci95_pp"] for row in rows]
        delta_cis = [row["interaction_delta_vs_0p05_ci95_pp"] for row in rows]
        summaries.append(
            {
                "source": source,
                "highpass_cutoff_hz": cutoff,
                "assignment_seed_model_contrast_count": len(rows),
                "mean_interaction_pp": float(mean(interactions)),
                "interaction_point_range_pp": [
                    float(min(interactions)),
                    float(max(interactions)),
                ],
                "interaction_ci_endpoint_envelope_pp": [
                    float(min(ci[0] for ci in interaction_cis)),
                    float(max(ci[1] for ci in interaction_cis)),
                ],
                "interaction_intervals_excluding_zero": sum(
                    ci[0] > 0 or ci[1] < 0 for ci in interaction_cis
                ),
                "mean_delta_vs_0p05_pp": float(mean(deltas)),
                "delta_point_range_pp": [float(min(deltas)), float(max(deltas))],
                "delta_ci_endpoint_envelope_pp": [
                    float(min(ci[0] for ci in delta_cis)),
                    float(max(ci[1] for ci in delta_cis)),
                ],
                "delta_intervals_excluding_zero": sum(
                    ci[0] > 0 or ci[1] < 0 for ci in delta_cis
                ),
            }
        )

    expected_assignment_rows = (
        len(args.assignment_seeds) * len(args.sources) * len(core.MODEL_SEEDS) * len(cutoffs)
    )
    if len(assignment_rows) != expected_assignment_rows:
        raise ValueError("incomplete source, assignment, model-seed, or cutoff results")

    clean_mean_auroc = mean(
        core.macro_auc(labels, raw_clean_by_seed[seed]["predictions"])
        for seed in core.MODEL_SEEDS
    )
    return {
        "experiment": "recorded_noise_afe_filter_cutoff_interaction",
        "input_experiment": "recorded_noise_by_nominal_afe_chain_interaction",
        "input_results_sha256": _sha256(args.reference_results),
        "records": int(len(labels)),
        "patients": int(len(np.unique(patient_ids))),
        "sampling_rate_hz": core.FS,
        "lead": core.LEAD,
        "fold": 10,
        "model_seeds": core.MODEL_SEEDS,
        "assignment_seeds": args.assignment_seeds,
        "assignment_count": len(args.assignment_seeds),
        "assignments": [
            {"seed": int(seed), "sha256": assignment_metadata[seed]}
            for seed in args.assignment_seeds
        ],
        "sources": args.sources,
        "nstdb_sha256": source_hashes,
        "window_count_per_source": int(window_count),
        "target_pooled_snr_db": core.TARGET_SNR_DB,
        "highpass_cutoffs_hz": cutoffs,
        "lowpass_cutoff_hz": LP_CUTOFF_HZ,
        "analog_sampling_hz": core.ANALOG_FS,
        "highpass_order": core.HP_ORDER,
        "lowpass_order": core.LP_ORDER,
        "adc_bits": core.ADC_BITS,
        "adc_half_range_mv": 1_000 * core.ADC_FULL_SCALE_V,
        "adc_lsb_uv": 1e6 * 2 * core.ADC_FULL_SCALE_V / (2**core.ADC_BITS),
        "mean_clean_auroc": float(clean_mean_auroc),
        "relative_1pct_margin_pp": float(100 * 0.01 * clean_mean_auroc),
        "max_abs_snr_deviation_db": float(
            max(
                abs(row["achieved_pooled_snr_db"] - core.TARGET_SNR_DB)
                for row in assignment_rows
            )
        ),
        "max_adc_clipped_fraction_clean": float(
            max(row["adc_clipped_fraction_clean"] for row in assignment_rows)
        ),
        "max_adc_clipped_fraction_noisy": float(
            max(row["adc_clipped_fraction_noisy"] for row in assignment_rows)
        ),
        "model_checkpoint_sha256": checkpoint_hashes,
        "patient_bootstrap_replicates": args.replicates,
        "paired_bootstrap_seed_policy": (
            "The same patient-cluster resample is used across all high-pass cutoffs "
            "within each source, assignment, and model seed."
        ),
        "assignment_interpretation": (
            "Assignments reuse the same NSTDB recordings. Patient intervals are "
            "conditional on each assignment and model seed; assignments are not "
            "independent recording-session replicates."
        ),
        "primary_contrast": (
            "For each high-pass cutoff: (chain effect with recorded noise) minus "
            "(chain effect without noise), in macro-AUROC percentage points."
        ),
        "cutoff_comparison": (
            "Each alternate-cutoff interaction minus the 0.05 Hz interaction, "
            "paired on the same patient bootstrap draws."
        ),
        "pointwise_intervals_unadjusted": True,
        "assignment_results": assignment_rows,
        "summaries_by_source_and_cutoff": summaries,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ptbxl", type=Path, required=True)
    parser.add_argument("--nstdb", type=Path, required=True)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--reference-results", type=Path, required=True)
    parser.add_argument("--reference-predictions", type=Path, required=True)
    parser.add_argument("--predictions-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--assignment-seeds", type=int, nargs="+", default=DEFAULT_ASSIGNMENTS
    )
    parser.add_argument(
        "--sources", choices=("bw", "em", "ma"), nargs="+", default=DEFAULT_SOURCES
    )
    parser.add_argument("--hp-cutoffs", type=float, nargs="+", default=DEFAULT_CUTOFFS)
    parser.add_argument("--replicates", type=int, default=5_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261212)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = evaluate(args)
    core._atomic_json_write(result, args.output)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "records": result["records"],
                "patients": result["patients"],
                "cutoffs_hz": result["highpass_cutoffs_hz"],
                "summary": result["summaries_by_source_and_cutoff"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
