# 2026-12-10 Paired patient-bootstrap follow-up for H4

## Purpose

The initial digital-denoiser pilot met its mean point-estimate criterion: across
three paired model seeds, the denoiser recovered 56.0% of the clean-to-corrupted
macro-AUROC gap. That pilot did not estimate uncertainty over patients. This
follow-up applies a paired patient-cluster bootstrap to the existing fold-10
predictions. It does not retrain the denoisers or classifiers.

## Data and pairing

The prediction file contains clean, raw 1 Hz high-pass, and denoised class
probabilities for each of 2,158 PTB-XL 1.0.3 fold-10 records and classifier seeds
0, 1, and 2. `record_id` is joined to `ecg_id` in `ptbxl_database.csv` to obtain
patient clusters. All three seeds have identical record order, labels, and
patient IDs: 2,158 records from 1,877 patients. The paired bootstrap uses the
same resampled patient multiplicities for all three conditions and fixed model
seeds.

The primary metric is macro AUROC. Macro F1 at the existing fixed 0.5 threshold
is secondary. Each of 10,000 draws resamples 1,877 patients with replacement;
all records for a sampled patient receive the same multiplicity. Percentile 95%
intervals condition on this fold and the saved checkpoints. The three seeds are
not independent patient samples.

## Results

Differences are averaged across the three fixed seeds. Positive values for
clean minus raw high-pass mean a loss from the filter. Positive denoised minus
raw high-pass values mean an AUROC or F1 gain. For the halfway contrast, a
positive value means the denoiser is above the midpoint between clean and raw
high-pass AUROC, corresponding to recovery of more than half the gap.

| Contrast | Estimate (95% patient-bootstrap CI), pp |
|---|---:|
| Clean − raw high-pass macro AUROC | +1.595 [1.111, 2.076] |
| Denoised − raw high-pass macro AUROC | +0.882 [0.438, 1.335] |
| Denoised − clean macro AUROC | −0.713 [−1.012, −0.410] |
| Denoised − halfway point macro AUROC | +0.084 [−0.209, +0.381] |
| Denoised − raw high-pass macro F1 | −0.382 [−1.061, +0.303] |
| Denoised − clean macro F1 | −2.345 [−2.959, −1.743] |

The mean seed-specific recovery fraction is 0.560 with a 95% interval of
[0.328, 0.747]. Every bootstrap draw retained a positive clean-to-corrupted
gap for all three seeds. The point estimate passes the original 0.5 pilot
criterion, but the patient interval includes 0.5. The data do not establish
that the denoiser recovers more than half the gap. The direct halfway contrast
is also inconclusive. Mean denoised AUROC is above raw high-pass AUROC, but its
mean macro F1 is 0.382 points below raw high-pass and 2.345 points below clean;
the denoised-versus-clean F1 interval excludes zero.

Seed-specific recovery fractions (95% patient-bootstrap intervals) are:

| Seed | Fraction of positive AUROC gap recovered |
|---:|---:|
| 0 | 0.467 [0.076, 0.755] |
| 1 | 0.518 [0.349, 0.677] |
| 2 | 0.693 [0.373, 0.965] |

![Patient-bootstrap denoiser contrasts](../../figures/denoiser_patient_ci.png)

The point macro-AUROC and macro-F1 values reproduce the saved denoiser summary
within `1e-12`. All 10,000 draws were valid for each reported interval.

## Reproduction

After running the denoiser pipeline and downloading PTB-XL 1.0.3:

```powershell
python -m analysis.denoiser_patient_bootstrap `
  --predictions-csv outputs/digital_denoiser_hp1/test_predictions.csv `
  --metadata-csv data/raw/ptbxl/ptb-xl-1.0.3/ptbxl_database.csv `
  --replicates 10000 --seed 20261210 `
  --output analysis/denoiser_patient_bootstrap.json
python figures/gen_fig_denoiser_patient_ci.py
```

The checked-in JSON contains aggregate metrics only. Per-record predictions and
patient IDs are not checked into Git.

## Limits

This is a statistical follow-up to the same PTB-XL fold-10 experiment, not an
independent test set or a new denoiser training run. It covers lead II at 500 Hz
and the simulated first-order 1 Hz high-pass condition. The intervals do not
measure training variation, test-split variation, clinical performance, or
hardware performance.
