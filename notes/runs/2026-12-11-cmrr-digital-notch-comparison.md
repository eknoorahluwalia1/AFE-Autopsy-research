# 2026-12-11 analog CMRR versus digital notch comparison

## Question

For one fixed simulated 60 Hz common-mode input, does a lower-CMRR analog
front end followed by digital filtering preserve classification as well as an
analog CMRR upgrade? This measures classification performance. It does not
measure which design is cheaper or uses less energy.

## Method

The comparison uses the fixed clean-trained lead-II ResNets (seeds 0, 1, and 2)
on all 2,158 labeled records in the official PTB-XL fold 10. The 1,877 patient
clusters are resampled in paired bootstrap intervals, with 10,000 draws per
seed. Every interval uses the same test patients; the model seeds are reported
separately and are not independent test sets.

The common-mode input is a 100 mV peak, 60 Hz sine. Both analog conditions use a
99 kΩ electrode mismatch (1 kΩ versus 100 kΩ electrodes), gain 1, no amplifier
noise or analog filters, and an 8-bit ADC with a ±5 mV input-referred range.
The four conditions are a clean 8-bit control, 60 dB CMRR, 80 dB CMRR, and
60 dB CMRR followed by a causal second-order 60 Hz IIR notch with Q=30. The
notch starts from zero state for each 10-second record, so startup behavior is
included. The predeclared primary contrast is digital notch minus 80 dB analog
CMRR in macro AUROC. Secondary contrasts are descriptive.

The run was executed locally on CPU with Python 3.11.9, NumPy 2.4.2, SciPy
1.17.1, and PyTorch 2.11.0+cpu using two CPU threads. The per-record predictions
were checked against saved outputs from the 100 mV CMRR × mismatch × ADC
experiment: record IDs and labels matched for both shared analog conditions,
and every prediction had maximum absolute difference 0.0. The metadata records
the code and configuration hashes, data identity hash, model checkpoint hashes,
and prediction hashes.

## Results

| Seed | Clean control AUROC | 60 dB analog AUROC | 80 dB analog AUROC | Digital notch AUROC | Notch minus 80 dB (95% CI, pp) |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.852094 | 0.802770 | 0.852375 | 0.852546 | +0.017 (-0.124, +0.156) |
| 1 | 0.851598 | 0.732135 | 0.851135 | 0.852422 | +0.129 (-0.014, +0.277) |
| 2 | 0.851595 | 0.791498 | 0.851286 | 0.852240 | +0.095 (-0.046, +0.234) |

All three primary intervals include zero and are within the project's 1%
relative AUROC margin (about ±0.85 percentage points at these reference
AUROCs). That is no detected difference within the project margin for this
comparison, not a formal equivalence test. It does not establish equivalence
across patient populations, noise levels, hardware, or other classifiers.

The 80 dB analog condition improved macro AUROC over 60 dB by 4.96, 11.90, and
5.98 points for seeds 0, 1, and 2. The paired 95% intervals were [4.12, 5.83],
[10.62, 13.21], and [5.09, 6.91] points. The digital notch improved over 60 dB
by 4.98, 12.03, and 6.07 points, with intervals [4.11, 5.86], [10.72, 13.36],
and [5.15, 7.05]. The 80 dB condition's contrast with the clean control included
zero for all three seeds.

The mean fitted 60 Hz residual relative to the clean 8-bit control was 109.9 µV
peak at 60 dB CMRR, 20.0 µV at 80 dB, and 1.87 µV after the digital notch. No
condition clipped. These are simulator outputs, not bench measurements.

![Paired patient-cluster AUROC comparisons for analog CMRR and digital notch](../../figures/cmrr_digital_notch_comparison.png)

## Limits

This is one synthetic mains amplitude and frequency, one electrode mismatch,
one lead, one official test fold, and three fixed checkpoints. The input
impedance-divider and common-mode models have not been validated against
measured electrodes. A notch filter can also change ECG content near its stop
band; this experiment checks classifier scores for this input and does not
characterize downstream diagnostic or clinical effects. The three seeds share
the test patients.

The comparison does not include component prices, a complete AFE bill of
materials, board area, measured analog power, or digital processing energy. It
therefore addresses only the accuracy part of the secondary question. The
project still cannot conclude which option is cheaper for a complete device.

## Reproduce

With PTB-XL cached at 500 Hz and checkpoints in
`outputs/cmrr_adc_baseline/seed_{0,1,2}/best.pt`, run:

```powershell
python -m analysis.run_cmrr_digital_notch_comparison `
  --device cpu --cpu-threads 2 --replicates 10000
```

The checked-in config is `sweep_cmrr_digital_notch.yaml`. Aggregate metrics,
run metadata, and per-record prediction hashes are in
`results/cmrr_digital_notch_comparison/`. The prediction NPZ files are ignored
by Git because they can be regenerated from the checkpoints and cached data.
