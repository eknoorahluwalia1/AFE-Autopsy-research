# Reproduction notes

The manuscript uses the scripts, configs, figures, and aggregate results in this
tree. The original ECG recordings, model checkpoints, and per-record predictions
are not committed. Download the versioned datasets under their PhysioNet terms
and regenerate the checkpoints and predictions before rerunning the analyses.
Use a separate output directory for each run. The individual run notes describe
the exact settings and provenance, including any external compute requirements.

## Start here

```powershell
pip install -r requirements.txt
python data/download.py ptbxl
python train_baseline.py
python -m analysis.audit_publication_artifacts
```

The default baseline uses the official PTB-XL folds. It needs a PyTorch build
appropriate for the machine. The 100 Hz baseline, DSP baseline, and later
experiments have separate commands and output paths in their run notes. The
scripts use patient IDs only for grouping the bootstrap; the published artifacts
contain aggregates and hashes rather than patient-level predictions.

## Experiment map

| Study | Run notes |
|---|---|
| Clean, filtering, quantization, mismatch | [README](../README.md), [CMRR × ADC](../notes/runs/2026-12-11-cmrr-adc-interaction.md) |
| Downsampling and anti-aliasing | [Anti-alias sweep](../notes/runs/2026-12-11-antialias-classifier.md) |
| Analog versus notch | [Notch comparison](../notes/runs/2026-12-11-cmrr-digital-notch-comparison.md), [frequency offsets](../notes/runs/2026-12-12-cmrr-notch-frequency-sensitivity.md), [recorded reference](../notes/runs/2026-12-12-cmrr-notch-reference-filter-effect.md) |
| Recorded noise and ADC | [PTB-XL](../notes/runs/2026-12-10-recorded-noise-adc-interaction.md), [Ningbo](../notes/runs/2026-12-10-ningbo-recorded-noise-adc-interaction.md) |
| Recorded noise and nominal chain | [Nominal](../notes/runs/2026-12-12-recorded-noise-afe-adc-interaction.md), [high-pass](../notes/runs/2026-12-12-recorded-noise-afe-filter-cutoff-interaction.md), [low-pass](../notes/runs/2026-12-12-recorded-noise-afe-lowpass-cutoff-interaction.md), [SNR](../notes/runs/2026-12-12-recorded-noise-afe-snr-interaction.md) |
| ADC range and added noise | [Range](../notes/runs/2026-12-13-recorded-noise-afe-adc-range-interaction.md), [noise](../notes/runs/2026-12-13-recorded-noise-afe-analog-noise-stress.md) |
| Independent ADC-input noise fields | [Protocol](../notes/runs/2026-12-15-recorded-noise-analog-noise-realizations-protocol.md), [results](../notes/runs/2026-12-16-recorded-noise-analog-noise-realizations-results.md) |
| Baseline-wander ADC range | [PTB-XL](../notes/runs/2026-12-10-adc-wander-range.md), [Ningbo](../notes/runs/2026-12-10-ningbo-wander-range.md) |
| Amplifier-input noise | [Locked protocol](../notes/runs/2026-12-16-amplifier-input-noise-protocol.md), [results](../notes/runs/2026-12-16-amplifier-input-noise-results.md) |
| Classifier families | [Original](../notes/runs/2026-12-13-recorded-noise-afe-classifier-families.md), [shared draws](../notes/runs/2026-12-16-recorded-noise-classifier-family-results.md) |
| Age and recorded sex | [Subgroup analysis](../notes/runs/2026-12-13-cmrr-demographic-robustness.md) |

The shared classifier bootstrap and the earlier classifier analysis use different
draws. The point reconciliation checks their estimates, not equality of their
intervals. The reproduction commands in the notes require the saved model and
prediction inputs from the preceding runs. NRP job manifests document the
cluster environment and pinned code revisions used for the reported runs.

To render the internal PDF with an installed Google Chrome:

```powershell
pip install -r paper/requirements-render.txt
python -m analysis.render_manuscript
```

The renderer uses the Markdown source and local figures, preferring the vector PDF when available. Change `--ref` when
rendering a different branch or release. The PDF is for internal review; apply
the selected venue's template before submission.

Render the short draft with `python -m analysis.render_manuscript --manuscript paper/submission.md --output paper/submission.pdf`. Run `python -m analysis.audit_submission_draft` to check its links, figure count, length and amplifier results. See [submission preparation](submission-notes.md) for the provisional venue and outstanding declarations.

The publication audit checks manuscript links, figure captions, selected study
numbers, the classifier reconciliation, and the independent-field results against
committed aggregates. Run `python -m analysis.audit_publication_artifacts` from
the repository root. It does not rerun inference or replace review of the
scientific claims.
