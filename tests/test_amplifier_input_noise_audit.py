from itertools import product

import pytest

from analysis.audit_amplifier_input_noise import ASSIGNMENTS, LEVELS, MODELS, SOURCES, audit


@pytest.fixture
def synthetic_result() -> tuple[dict, dict]:
    reference_rows = [
        {
            "assignment_seed": assignment,
            "source": source,
            "model_seed": model,
            "assignment_sha256": "a" * 64,
            "auroc_interaction_pp": 0,
            "macro_f1_interaction_pp": 0,
        }
        for assignment, source, model in product(ASSIGNMENTS, SOURCES, MODELS)
    ]
    reference = {
        "afe_chain": {"model_checkpoint_sha256": {"0": "b" * 64}},
        "nstdb_sha256": {"bw.dat": "c" * 64},
        "assignments": [],
        "assignment_results": reference_rows,
    }
    rows = [
        {
            "amplifier_input_noise_rms_uv": level,
            "assignment_seed": assignment,
            "source": source,
            "model_seed": model,
            "assignment_sha256": "a" * 64,
            "achieved_pooled_snr_db": 12,
            "valid_bootstrap_replicates": 5000,
            "auroc_interaction_pp": 0,
            "macro_f1_interaction_pp": 0,
            "auroc_change_vs_zero_noise_pp": 0,
            "auroc_change_vs_zero_noise_ci95_pp": [0, 0],
            "macro_f1_change_vs_zero_noise_pp": 0,
            "macro_f1_change_vs_zero_noise_ci95_pp": [0, 0],
            "adc_clipped_fraction_clean": 0,
            "adc_clipped_fraction_noisy": 0,
        }
        for level, assignment, source, model in product(LEVELS, ASSIGNMENTS, SOURCES, MODELS)
    ]
    summaries = [
        {
            "amplifier_input_noise_rms_uv": level,
            "condition_count": 45,
            "mean_auroc_change_vs_zero_noise_pp": 0,
            "range_auroc_change_vs_zero_noise_pp": [0, 0],
            "mean_macro_f1_change_vs_zero_noise_pp": 0,
            "auroc_change_intervals_excluding_zero": 0,
            "auroc_change_intervals_outside_approx_margin": 0,
            "max_adc_clipped_fraction_clean": 0,
            "max_adc_clipped_fraction_noisy": 0,
        }
        for level in LEVELS
    ]
    result = {
        "levels_uv": LEVELS,
        "assignment_seeds": ASSIGNMENTS,
        "sources": SOURCES,
        "model_seeds": MODELS,
        "records": 2158,
        "patients": 1877,
        "noise_seed": 20261221,
        "noise_grid_hz": 1000,
        "noise_field_sha256": "d" * 64,
        "bootstrap_replicates": 5000,
        "model_checkpoint_sha256": reference["afe_chain"]["model_checkpoint_sha256"],
        "nstdb_sha256": reference["nstdb_sha256"],
        "assignments": [],
        "max_raw_prediction_repeat_error": 0,
        "max_pooled_snr_error_db": 0,
        "condition_results": rows,
        "summaries_by_level": summaries,
    }
    return result, reference


def test_amplifier_audit_accepts_complete_grid(synthetic_result: tuple[dict, dict]) -> None:
    audit(*synthetic_result)


def test_amplifier_audit_rejects_duplicate_condition(synthetic_result: tuple[dict, dict]) -> None:
    result, reference = synthetic_result
    result["condition_results"][-1] = result["condition_results"][0]
    with pytest.raises(ValueError, match="duplicate or missing"):
        audit(result, reference)


def test_amplifier_audit_rejects_changed_assignment(synthetic_result: tuple[dict, dict]) -> None:
    result, reference = synthetic_result
    result["condition_results"][1]["assignment_sha256"] = "e" * 64
    with pytest.raises(ValueError, match="assignment hash"):
        audit(result, reference)


def test_amplifier_audit_rejects_inconsistent_interaction(
    synthetic_result: tuple[dict, dict],
) -> None:
    result, reference = synthetic_result
    result["condition_results"][-1]["auroc_interaction_pp"] = 1
    with pytest.raises(ValueError, match="summary differs"):
        audit(result, reference)
