# 8-bit ADC gain and range under baseline wander

This experiment tests the 8-bit ADC at 500 Hz on PTB-XL fold 10. It reuses the three frozen lead-II ResNet checkpoints and assigns the same 10-second MIT-BIH NSTDB baseline-wander windows to each ECG across conditions. The windows are resampled from 360 to 500 Hz and centered before scaling to pooled 12 dB or 0 dB SNR. The sweep keeps the ECG mean and excludes analog high-pass filtering so the injected wander reaches the ADC. The same window assignment is used at both strengths.

The gain settings are 1, 2, 4, and 8 V/V. The ADC half-ranges are 0.5, 1, 2, 5, 10, 20, and 40 mV. In this ideal linear gain model, a gain of 2 and ADC half-range of 10 mV give the same input-referred quantizer as a gain of 1 and half-range of 5 mV. Run each distinct ratio once and record all equivalent gain and full-scale pairs. At 8 bits, the input-referred step is twice the input-referred half-range divided by 256. The ADC rails are asymmetric by one step, matching the existing quantizer.

The decision rule uses the clean unquantized inputs as the reference. For each seed, a setting stays within the margin if the whole paired 95% patient-bootstrap interval lies within ±1% of that seed's clean macro-AUROC. A setting is confirmed below the margin if the upper endpoint lies below the lower margin. An interval crossing a margin is inconclusive. Report all three seeds separately and require all three to pass for a setting to qualify. Each contrast uses 4,000 paired patient-cluster draws. Unquantized noisy controls show how much of the change is already present before quantization. The clipping statistics record the fractions of samples and records hitting the input-referred quantizer limits.

## Reproduce

Download `bw.hea` and `bw.dat` from [MIT-BIH NSTDB 1.0.0](https://physionet.org/content/nstdb/1.0.0/) alongside the local PTB-XL cache and checkpoint directories. Then run:

```bash
python -m analysis.sweep_adc_wander \
  --ptbxl data/raw/ptbxl/ptb-xl-1.0.3 --data-cache outputs/ptbxl_cache \
  --nstdb data/raw/nstdb --baseline-dir outputs/baseline_clean \
  --output outputs/adc-wander-range --device cuda
```

The NRP job mounts the checked-in source with `kubectl -n cms-ml create configmap afe-adc-wander --from-file=analysis/sweep_adc_wander.py` and runs the same evaluation on the research volume.
