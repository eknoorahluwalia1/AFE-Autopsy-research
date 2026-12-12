# 2026-12-09 recorded-noise realism check

The simulator currently models additive amplifier white noise and differential
mains pickup. This run compares those two mechanisms separately with the
baseline wander (`bw`), electrode motion (`em`), and muscle artifact (`ma`)
recordings in [MIT-BIH NSTDB 1.0.0](https://physionet.org/content/nstdb/1.0.0/).
The recordings come from Moody, Muldrow, and Mark, *A noise stress test for
arrhythmia detectors*, Computers in Cardiology, 1984, pp. 381–384.

The analysis uses both recorded channels, splits them into nonoverlapping
10-second windows, drops the final partial window, and removes each window's
mean. A 2-second Hann Welch estimate gives 0.5 Hz bin spacing. Power fractions
come from the mean PSD across windows. The simulator runs on the same 360 Hz
grid with zero ECG input and measures the input-referred amplifier output
before filtering or quantization. The two illustrative settings are 100 mV
common-mode mains at 60 Hz with 80 dB CMRR and 99 kΩ electrode mismatch,
and 5 µV RMS amplifier white noise.

All three NSTDB headers specify zero ADC gain. Under the
[WFDB header specification](https://archive.physionet.org/physiotools/wag/header-5.htm)
that means the amplitude is uncalibrated. The output keeps native noise in ADC
counts and reports normalized PSD and window RMS ratios. It also gives the
scale needed to add each recording at a prescribed pooled 12 dB SNR relative to
lead II across PTB-XL fold 10. This is an injection setting selected for a
future stress test. Individual windows will vary around that pooled level.
The simulator's absolute SNR uses the same ECG reference.

## Results

| Noise source | PSD power below 5 Hz | PSD power from 59 to <61 Hz | Window RMS / pooled RMS (10th–90th percentile) |
| --- | ---: | ---: | ---: |
| Recorded baseline wander | 99.81% | 0.003% | 0.25–1.31 |
| Recorded electrode motion | 91.05% | 0.004% | 0.27–1.57 |
| Recorded muscle artifact | 85.69% | 0.050% | 0.44–1.47 |
| Simulated mains | <0.01% | 100.00% | 1.00–1.00 |
| Simulated white noise | 2.61% | 1.10% | 0.98–1.02 |

All three recordings had most of their power below 5 Hz and varied more across
windows than either simulated mechanism. The muscle artifact recording also
had the largest 5–40 Hz fraction (11.37%) among the three recordings. This
supports using the recorded waveforms in a matched-SNR classifier experiment.
The below-5 Hz fraction includes the Welch zero-frequency bin, which can retain
power from changes in local segment means after 10-second window centering.

Each NSTDB record contributed 360 channel-windows. The ECG reference was
0.16636 mV pooled RMS across 2,198 fold-10 lead II recordings. At their
configured amplitudes, simulated mains and white noise gave pooled SNRs of
21.45 and 30.45 dB, respectively. The [results JSON](../../analysis/recorded_noise_results.json)
contains the band fractions, the injection scales, and the six source file
hashes, which matched PhysioNet's SHA-256 manifest.

## Reproduce

Download `bw.hea`, `bw.dat`, `em.hea`, `em.dat`, `ma.hea`, and `ma.dat` from
NSTDB 1.0.0 into `data/raw/nstdb`. With the local PTB-XL 1.0.3 inputs in place:

```powershell
python -m analysis.compare_recorded_noise --nstdb data/raw/nstdb `
  --ptbxl data/raw/ptbxl/ptb-xl-1.0.3 --output analysis/recorded_noise_results.json
```

The two channels and successive windows summarize each recording. They do not
establish variability across recording sessions. This waveform-level check
informed the matched-SNR classifier test, now documented in the
[recorded-noise classifier run note](2026-12-09-recorded-noise-classifier.md).
That test uses one window assignment at one pooled SNR.
