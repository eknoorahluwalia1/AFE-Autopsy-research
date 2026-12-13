# PTB-XL low-pass classifier sensitivity

## Question and setup

The chain includes an optional second-order low-pass stage, but the fixed
classifier had not been evaluated with it. This run applies Butterworth
cutoffs of 40, 60, 80, 100, and 150 Hz to the same 500 Hz PTB-XL fold-10
records. The clean-trained model weights are fixed (seeds 0, 1, and 2), and
the low-pass cutoff is the only changed AFE setting. The output remains at
500 Hz.

The evaluation includes 2,158 records from 1,877 patients, all labeled PTB-XL
fold 10, lead II. For each seed and condition, the clean and filtered
predictions use the same ordered records and labels. Paired percentile
bootstrap intervals resample patients, retaining all records from a sampled
patient. There are 10,000 draws per comparison.

## Results

Paired macro-AUROC change is low-pass minus clean, in percentage points.
Negative values mean the low-pass prediction scored lower.

| Cutoff | Seed 0 delta (95% CI), pp | Seed 1 delta (95% CI), pp | Seed 2 delta (95% CI), pp |
|---:|---:|---:|---:|
| 40 Hz | -0.305 (-0.493, -0.112) | -0.085 (-0.264, 0.083) | -0.067 (-0.299, 0.167) |
| 60 Hz | -0.164 (-0.302, -0.028) | -0.007 (-0.129, 0.109) | 0.088 (-0.079, 0.253) |
| 80 Hz | -0.094 (-0.203, 0.012) | 0.023 (-0.066, 0.112) | 0.110 (-0.015, 0.240) |
| 100 Hz | -0.063 (-0.147, 0.023) | 0.022 (-0.051, 0.094) | 0.099 (-0.001, 0.199) |
| 150 Hz | -0.028 (-0.081, 0.026) | 0.011 (-0.037, 0.058) | 0.058 (-0.003, 0.122) |

All 15 pointwise 95% intervals fit inside each model seed's relative 1% clean
macro-AUROC margin (0.853 to 0.854 pp). Two intervals exclude zero: seed 0 at
40 Hz and seed 0 at 60 Hz. Their point estimates are -0.305 pp and -0.164 pp.
The other 13 intervals include zero. The three seed-specific intervals use the
same patients and are not independent replications. The intervals are
pointwise; no multiple-comparison adjustment was applied.

The per-seed macro-F1 and per-class AUROC results are in
[result CSV](../../results/lowpass_classifier/results.csv). The patient
bootstrap values are in
[JSON](../../analysis/lowpass_classifier_patient_ci.json), and the figure is
in [PNG](../../figures/ptbxl_lowpass_classifier.png) and
[PDF](../../figures/ptbxl_lowpass_classifier.pdf).

## Run environment and provenance

The NRP job `afe-lowpass-classifier` ran from 2026-12-11 08:17:51 UTC to
08:19:31 UTC on node `k8s-chase-ci-04.calit2.optiputer.net` with an NVIDIA
GeForce GTX 1080 Ti. It used commit `cfa55a965466b9dbb8797a29c273552ee2e862d0`,
the pinned PyTorch image recorded in
[environment metadata](../../results/lowpass_classifier/environment.json),
and the existing verified PTB-XL cache and clean checkpoints. The job exited
with code 0. The 22 output files, including all 18 per-record prediction NPZ
files, matched the SHA-256 values computed on the PVC. The predictions remain
in ignored transfer storage; hashes are preserved in
[the artifact manifest](../../results/lowpass_classifier/artifact-sha256s.txt).

## Reproduction

On the NRP project volume, run:

```bash
python -u run.py sweep_lowpass_classifier.yaml \
  --data-dir data/raw/ptbxl/ptb-xl-1.0.3 \
  --data-cache outputs/ptbxl_cache \
  --baseline-dir outputs/baseline_clean \
  --output-dir outputs/lowpass_classifier \
  --device cuda

python -m analysis.compare_lowpass_classifier_bootstrap \
  --sweep-root outputs/lowpass_classifier \
  --replicates 10000 --seed 20261211 \
  --output analysis/lowpass_classifier_patient_ci.json

python figures/gen_fig_lowpass_classifier.py
```

## Limits

This is a fixed-model simulation on one PTB-XL test fold and one lead. The
three model seeds share test patients. The filter is applied at the existing
500 Hz rate, so this does not test anti-alias performance during sample-rate
reduction. It also does not measure an analog component's frequency response,
noise, power, area, or cost.
