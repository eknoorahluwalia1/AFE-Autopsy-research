# CMRR and electrode-mismatch age/recorded-sex follow-up

- Run date: 2026-12-13
- Status: complete
- Data: PTB-XL v1.0.3, official fold 10
- Scope: exploratory subgroup reanalysis of the saved predictions from the CMRR × mismatch × ADC sweep in PR #32

## Question and protocol

This follow-up summarizes the primary 16-bit CMRR/electrode-mismatch contrast
within age-at-recording and recorded-sex groups. It does not test a new AFE
configuration or claim that the effect differs between demographic groups.

The reference condition used 120 dB CMRR, a 1 kΩ electrode on each input, and a
16-bit ADC. The severe condition used 60 dB CMRR, a 100 kΩ electrode on one input, and the
same 16-bit ADC. Both used a 100 mV, 60 Hz common-mode input, a fixed 1 kΩ
electrode, a 500 Hz sample rate, and a ±5 mV ADC range. This holds ADC
resolution fixed while comparing the analog conditions.

The analysis used the same 2,158 fold-10 records and 1,877 patients as PR #32,
with three fixed clean-trained ResNet checkpoints. Age groups were assigned
per ECG record as under 50, 50–64, and 65 years or older. PTB-XL records age at
the time of the ECG; its age=300 code represents the oldest age range, so those
records fall in the 65+ group. The PTB-XL sex field is coded 0=male and
1=female. No gender-identity field is available. See the [PTB-XL v1.0.3
documentation](https://physionet.org/content/ptb-xl/1.0.3/) and the [PTB-XL
dataset paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC7248071/).

The effect estimate is severe-condition macro AUROC minus reference-condition
macro AUROC, in percentage points. Each row's 95% interval uses 5,000 paired
patient-cluster bootstrap draws. The same patient draw was applied across both
conditions and all three fixed model seeds, and the seed-specific differences
were averaged within each draw. These intervals describe patient sampling
uncertainty conditional on the three fitted models. They do not estimate
training-seed uncertainty.

Age bands are record-level groups. A patient with ECGs recorded at ages in two
bands can contribute records to both; patient IDs are still resampled as
clusters within each band. Therefore patient counts across the age bands are
not additive.

## Results

| Recorded sex | Age at recording | Records | Patients | Reference macro AUROC | Severe macro AUROC | Difference, pp (95% CI) |
|---|---:|---:|---:|---:|---:|---:|
| Male | <50 | 275 | 249 | 0.8572 | 0.7967 | -6.053 (-9.712, -2.716) |
| Male | 50–64 | 396 | 345 | 0.8379 | 0.7574 | -8.042 (-10.442, -5.696) |
| Male | 65+ | 439 | 364 | 0.8271 | 0.7424 | -8.464 (-10.666, -6.209) |
| Female | <50 | 246 | 226 | 0.7975 | 0.7512 | -4.637 (-9.289, +0.077) |
| Female | 50–64 | 227 | 199 | 0.8134 | 0.7460 | -6.741 (-10.693, -2.921) |
| Female | 65+ | 575 | 501 | 0.8309 | 0.7672 | -6.367 (-7.876, -4.954) |

All six point estimates were negative, from −4.64 to −8.46 pp. Five of the
six pointwise intervals were below zero; the female under-50 interval included
zero. The intervals are unadjusted across six groups. This does not establish
that the simulated AFE effect differs by age or recorded sex, and it is not a
fairness certification.

## Limits

This is an exploratory analysis of one test fold and three fixed model seeds.
It reuses the PR #32 predictions and does not retrain the models. The age=300
code does not give an exact age. The age groups can share patients, and the
pointwise intervals are not adjusted for the six subgroup summaries. The
results describe the simulated conditions above; they do not establish
performance at another site, on physical hardware, or in clinical use.

## Reproduction

First run the baseline training and CMRR sweep commands in
`notes/runs/2026-12-11-cmrr-adc-interaction.md`. This follow-up needs the saved
per-record predictions under `outputs/cmrr_adc_interaction_100mv/` and the
local PTB-XL v1.0.3 metadata.

```powershell
python -m analysis.compare_cmrr_demographic_robustness `
  --sweep-root outputs/cmrr_adc_interaction_100mv `
  --data-dir data/raw/ptbxl/ptb-xl-1.0.3 `
  --replicates 5000 `
  --seed 20261213

python -m figures.gen_fig_cmrr_demographic_robustness
```

The summary records SHA-256 hashes for the metadata and six input prediction
files. Ruff and `git diff --check` passed. No test suite was run.

## Artifacts

- Analysis: `analysis/compare_cmrr_demographic_robustness.py`
- Aggregate results: `results/cmrr_demographic_robustness/summary.json`
- Figure: `figures/cmrr_demographic_robustness.png` and `.pdf`
