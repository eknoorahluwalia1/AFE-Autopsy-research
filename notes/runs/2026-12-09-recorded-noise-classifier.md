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
