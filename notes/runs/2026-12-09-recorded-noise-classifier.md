# 2026-12-09 recorded-noise classifier stress test

The waveform comparison in PR #15 showed that recorded artifacts have very
different spectra from a 60 Hz tone or white noise. This experiment checks
whether those differences matter to the fixed 500 Hz PTB-XL lead II
classifier at a pooled 12 dB SNR.

## Method

Use the same labeled official fold-10 records for clean evaluation and every
noise condition. Evaluate the existing clean checkpoints for seeds 0, 1, and
2. Each model sees the exact same ECG and noise pairing.

For each MIT-BIH NSTDB source (`bw`, `em`, `ma`), keep both channels in ADC
counts because the amplitude is uncalibrated. Split the channels into
10-second windows, resample 360 to 500 Hz, and assign windows to ECGs in
shuffled passes over the window bank. All three sources use the same
assignment indices. The controls are additive white Gaussian noise and a
60 Hz sine with an independently drawn phase per ECG.

Remove the mean of each noise window. Then use one scale per condition so
the ratio of pooled mean-centered ECG power to pooled injected noise power
is 12 dB. This preserves the variation in RMS between windows and leaves
the original ECG mean unchanged. Individual ECGs can have different SNRs.
The run evaluates additive waveform stress after resampling onto the model's
input grid. Filter, clipping, and quantizer interactions remain untested.

## Results

The NRP CPU run scored 2,158 labeled ECGs from 1,877 patients. All five
corruptions reached pooled 12 dB SNR within 0.00001 dB. All three
checkpoint hashes matched the archived 500 Hz ADC inference run. The 18
prediction files had identical record IDs, patient IDs, and labels to the
archived fold. The largest clean probability difference from the archived
GPU run was 0.00028.

| Condition | Mean macro AUROC | Mean macro F1 | AUROC drop (pp) |
| --- | ---: | ---: | ---: |
| Clean | 0.8533 | 0.6308 | 0.00 |
| Baseline wander | 0.8530 | 0.6279 | 0.02 |
| Electrode motion | 0.8470 | 0.6167 | 0.62 |
| Muscle artifact | 0.8517 | 0.6267 | 0.15 |
| White Gaussian noise | 0.8447 | 0.6138 | 0.86 |
| 60 Hz mains | 0.8360 | 0.6063 | 1.73 |

Electrode motion produced the largest mean macro-AUROC drop among the
recorded artifacts. At the same pooled SNR, the 60 Hz control had the
largest drop overall. The spectral mismatch in PR #15 therefore does
not imply that the recorded sources are more damaging to this classifier.

Per-condition and per-seed metrics are in the
[results JSON](../../results/recorded_noise_classifier.json).

Each seed-specific 95% interval uses 2,000 paired patient-cluster bootstrap
draws with seed 20261209. The same patients and noise windows are held fixed
across model seeds. The intervals describe patient sampling variation
conditional on the recorded noise sources and window assignment.

The intervals were below zero for all three model seeds under electrode
motion, white noise, and mains. All baseline-wander intervals included zero,
and only one muscle-artifact interval was below zero.

## Reproduce

Use MIT-BIH NSTDB 1.0.0 and the existing 500 Hz clean baseline checkpoints.

```powershell
python -m analysis.evaluate_recorded_noise `
  --ptbxl data/raw/ptbxl/ptb-xl-1.0.3 --nstdb data/raw/nstdb `
  --baseline-dir outputs/baseline_clean --data-cache outputs/ptbxl_cache `
  --output outputs/recorded_noise/results.json `
  --predictions outputs/recorded_noise/predictions --snr-db 12 --device cuda
```

The command saves fold-10 labels, record IDs, patient IDs, and probabilities
for each condition and seed. The NSTDB windows are reused across ECGs. This
experiment measures each source under one assignment and one pooled SNR.
It cannot estimate variation across artifact recording sessions or establish
a threshold for performance under recording noise.

Use the published bootstrap CLI for each seed and condition. For example:

```powershell
python -m analysis.patient_bootstrap `
  --first outputs/recorded_noise/predictions/seed_0_clean.npz `
  --second outputs/recorded_noise/predictions/seed_0_em_12.0db.npz `
  --replicates 2000 --seed 20261209
```

The follow-up across five NSTDB window assignments and three pooled SNRs is
documented in the
[2026-12-10 robustness run note](2026-12-10-recorded-noise-robustness.md).
