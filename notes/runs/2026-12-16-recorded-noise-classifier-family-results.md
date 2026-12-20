# Recorded noise across classifier families: shared bootstrap

## Run

The NRP CPU job `afe-noise-classifier-families-20261216` ran from commit
`8cfea3bdba53614dca0acf6a5d5003e4a9766728` on `rci-nrp-cpu-03.sdsu.edu`.
It started at 06:01:29 UTC and completed at 06:10:15 UTC on 2026-12-16.
The aggregate result was copied from the research PVC and its SHA-256 verified:
`206fdef3a132a62969065bf68e2184501b802fef9c0ef9fef864becfd29081a0`.
Per-record predictions remain on the PVC.

The [protocol](2026-12-16-recorded-noise-classifier-family-protocol.md) used
the same 2,158 fold-10 records from 1,877 patients, three NSTDB sources, five
assignments, frozen DSP model, and three frozen ResNet seeds as the earlier
[classifier comparison](https://github.com/eknoorahluwalia1/AFE-Autopsy-research/pull/43).
The chain used a 0.05 Hz high-pass, 150 Hz low-pass, and 8-bit ±5 mV ADC with
12 dB pooled recorded noise. No extra ADC-input noise was added.

The interaction is `(chain noisy − raw noisy) − (chain clean − raw clean)`.
The primary difference is DSP minus mean ResNet interaction. The evaluator
used 5,000 shared patient-cluster draws across all conditions and models. It
averaged the three ResNet scores, not their probabilities, and averaged the
five assignments equally within each source. Source summaries and their
intervals use the same draws. Intervals are pointwise and unadjusted.

## Results

| Source | DSP interaction (pp) | ResNet mean (pp) | DSP minus ResNet (pp), 95% patient CI |
|---|---:|---:|---:|
| Baseline wander | +0.059 | +0.061 | −0.001 [−0.381, +0.371] |
| Electrode motion | +0.174 | +0.067 | +0.107 [−0.299, +0.505] |
| Muscle artifact | +0.111 | +0.039 | +0.072 [−0.345, +0.475] |
| All sources | +0.115 | +0.056 | +0.059 [−0.316, +0.415] |

All 15 source-by-assignment AUROC and macro-F1 family-difference intervals
included zero. AUROC point differences ranged from −0.289 to +0.321 pp.
The all-source macro-F1 difference was +0.139 pp [−0.644, +0.887]. Clean macro
AUROC was 0.801 for DSP and 0.853 for the mean ResNet. These scores compare
different models and do not show that their absolute performance is equal.

The archived clean DSP predictions reproduced exactly. The largest pooled
SNR deviation was 4.63 × 10⁻⁷ dB, with no clipping. A separate reconciliation
matched 90 interaction point estimates from the earlier run to within
2.97 × 10⁻¹⁴ pp. The earlier run used different bootstrap draws, so its
intervals need not match. This is a scoring and input consistency check on the
same cohort and recordings, not an independent cohort replication.

See the [aggregate](../../analysis/recorded_noise_classifier_family_shared_bootstrap.json),
[reconciliation](../../analysis/recorded_noise_classifier_family_reconciliation.json),
and [figure](../../figures/recorded_noise_classifier_family_shared.pdf).
The plotting command is:

```powershell
python -m analysis.plot_recorded_noise_classifier_family_shared `
  --results analysis/recorded_noise_classifier_family_shared_bootstrap.json `
  --output-stem figures/recorded_noise_classifier_family_shared
```

To repeat the point reconciliation after checking out the earlier run's
`analysis/recorded_noise_afe_classifier_families.json`:

```powershell
python -m analysis.reconcile_recorded_noise_classifier_families `
  --current analysis/recorded_noise_classifier_family_shared_bootstrap.json `
  --reference analysis/recorded_noise_afe_classifier_families.json `
  --output analysis/recorded_noise_classifier_family_reconciliation.json
```

## Limits

The single DSP fit and three ResNet seeds are fixed. The five assignments reuse
the same three NSTDB recordings. Patient intervals do not measure uncertainty
over training runs or recording sessions, and including zero does not establish
equivalence. The model is a simulation on one lead and one test fold.
