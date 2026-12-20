"""Check manuscript links and selected reported results against archived aggregates."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from analysis.audit_amplifier_input_noise import audit as audit_amplifier
from analysis.audit_recorded_noise_analog_noise_realizations import audit


def normalized_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def check_studies(root: Path, text: str) -> None:
    def load(name: str) -> dict:
        return json.loads((root / "analysis" / f"{name}.json").read_text(encoding="utf-8"))

    def section(number: str) -> str:
        heading = f"### {number}. "
        if text.count(heading) != 1:
            raise ValueError(f"missing section {number}")
        return text.split(heading, 1)[1].split("\n##", 1)[0].split("\n###", 1)[0]

    def signed(value: float) -> str:
        return f"{value:+.3f}".replace("-", "−")

    ranges = load("recorded_noise_afe_adc_range_interaction")["summaries_by_range"]
    for row in ranges:
        if row["adc_half_range_mv"] in (20, 40):
            if row["change_intervals_outside_1pct_margin"] != 43:
                raise ValueError("ADC range result changed")
    if "43 of 45" not in section("3.13"):
        raise ValueError("ADC range result missing from manuscript")

    noise = load("recorded_noise_afe_analog_noise")["summaries_by_noise_level"]
    if sum(r["change_intervals_excluding_zero"] for r in noise) != 18:
        raise ValueError("added-noise interval count changed")
    if any(r["change_intervals_with_endpoints_outside_1pct_margin"] for r in noise):
        raise ValueError("added-noise margin result changed")
    if "18 excluded zero" not in section("3.14"):
        raise ValueError("added-noise interval count missing")

    for name, key, count, sec in (
        ("recorded_noise_afe_filter_cutoff_interaction",
         "summaries_by_source_and_cutoff", 14, "3.10"),
        ("recorded_noise_afe_lowpass_cutoff_interaction",
         "summaries_by_source_and_cutoff", 9, "3.11"),
        ("recorded_noise_afe_snr_interaction", "summaries_by_source_and_snr", 6, "3.12"),
    ):
        rows = load(name)[key]
        if sum(r["delta_intervals_excluding_zero"] for r in rows) != count:
            raise ValueError(f"{name} interval count changed")
        if not section(sec):
            raise ValueError(f"missing section {sec}")
    snr = load("recorded_noise_afe_snr_interaction")["summaries_by_source_and_snr"]
    for level in (6, 12, 18):
        values = [r["mean_interaction_pp"] for r in snr if r["target_pooled_snr_db"] == level]
        if len(values) != 3 or signed(sum(values) / len(values)) not in text:
            raise ValueError("SNR mean differs from manuscript")
    h4 = load("denoiser_patient_bootstrap")["h4_pilot_follow_up"]
    if f"{h4['point_estimate_mean_seed_recovery_fraction']:.3f}" not in section("3.5"):
        raise ValueError("denoiser recovery differs from manuscript")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    root = args.root
    paper = root / "paper" / "manuscript.md"
    text = paper.read_text(encoding="utf-8")
    links = re.findall(r"!?\[[^\]]*\]\(([^)]+)\)", text)
    missing = [
        link for link in links
        if not link.startswith(("https://", "http://", "#"))
        and not (paper.parent / link.split("#")[0]).exists()
    ]
    if missing:
        raise ValueError(f"missing manuscript links: {missing}")
    figures = [int(n) for n in re.findall(r"Figure ([0-9]+)[.]", text)]
    if figures != list(range(1, 19)):
        raise ValueError(f"unexpected figure captions: {figures}")
    check_studies(root, text)

    aggregate = root / "analysis/recorded_noise_classifier_family_shared_bootstrap.json"
    result = json.loads(aggregate.read_text(encoding="utf-8"))
    all_sources = result["source_summaries"][-1]
    if all_sources["source"] != "all" or len(result["condition_results"]) != 15:
        raise ValueError("unexpected classifier grid")
    contrast = all_sources["interaction"]["dsp_minus_resnet"]["macro_auroc"]
    point = contrast["point"] * 100
    low, high = (v * 100 for v in contrast["ci95"])
    if not all(f"{v:+.3f}".replace("-", "−") in text for v in (point, low, high)):
        raise ValueError("classifier summary differs from manuscript")
    reconciliation = json.loads(
        (root / "analysis/recorded_noise_classifier_family_reconciliation.json").read_text(
            encoding="utf-8"
        )
    )
    if normalized_sha256(aggregate) != reconciliation["current_sha256"]:
        raise ValueError("classifier aggregate hash differs from reconciliation")
    if reconciliation["comparison_count"] != 90 or reconciliation["max_absolute_error_pp"] > 1e-7:
        raise ValueError("classifier point reconciliation failed")

    noise_file = root / "analysis/recorded_noise_afe_analog_noise_realizations.json"
    reference_file = root / "analysis/recorded_noise_afe_adc_interaction.json"
    noise = json.loads(noise_file.read_text(encoding="utf-8"))
    reference = json.loads(reference_file.read_text(encoding="utf-8"))
    audit(noise, reference)
    summary = noise["between_realization_summary"]
    for value in [summary["mean_auroc_change_vs_zero_noise_pp"], *summary["student_t_ci95_pp"]]:
        if f"{value:+.4f}".replace("-", "−") not in text:
            raise ValueError("independent-field summary differs from manuscript")
    note_path = root / "notes/runs/2026-12-16-recorded-noise-analog-noise-realizations-results.md"
    note = note_path.read_text(encoding="utf-8")
    if normalized_sha256(noise_file) not in note:
        raise ValueError("independent-field aggregate hash differs from run note")
    amplifier_file = root / "analysis/recorded_noise_afe_amplifier_input_noise.json"
    amplifier = json.loads(amplifier_file.read_text(encoding="utf-8"))
    audit_amplifier(amplifier, reference)
    amplifier_note = (root / "notes/runs/2026-12-16-amplifier-input-noise-results.md").read_text(
        encoding="utf-8"
    )
    if normalized_sha256(amplifier_file) not in amplifier_note:
        raise ValueError("amplifier aggregate hash differs from run note")
    section = text.split("### 3.19. ", 1)[1].split("\n## ", 1)[0]
    def signed(value: float) -> str:
        return f"{value:+.3f}".replace("-", "−")

    for row in amplifier["summaries_by_level"]:
        lo, hi = row["range_auroc_change_vs_zero_noise_pp"]
        expected = (
            f'| {row["amplifier_input_noise_rms_uv"]:g} | '
            f'{signed(row["mean_auroc_change_vs_zero_noise_pp"])} | '
            f'{signed(lo)} to {signed(hi)} | '
            f'{row["auroc_change_intervals_excluding_zero"]}/45 | '
            f'{signed(row["mean_macro_f1_change_vs_zero_noise_pp"])} |'
        )
        if expected not in section:
            raise ValueError("amplifier table differs from aggregate")
    print(f"Manuscript links: {len(links)} checked; classifier and noise audits passed.")


if __name__ == "__main__":
    main()
