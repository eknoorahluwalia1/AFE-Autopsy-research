# 8-bit ADC gain and range under baseline wander

This experiment tests the 8-bit ADC at 500 Hz on PTB-XL fold 10. It reuses the three frozen lead-II ResNet checkpoints and assigns the same 10-second MIT-BIH NSTDB baseline-wander windows to each ECG across conditions. The windows are resampled from 360 to 500 Hz and centered before scaling to pooled 12 dB or 0 dB SNR. The sweep keeps the ECG mean and excludes analog high-pass filtering so the injected wander reaches the ADC. The same window assignment is used at both strengths.

The gain settings are 1, 2, 4, and 8 V/V. The ADC half-ranges are 0.5, 1, 2, 5, 10, 20, and 40 mV. In this ideal linear gain model, a gain of 2 and ADC half-range of 10 mV give the same input-referred quantizer as a gain of 1 and half-range of 5 mV. Run each distinct ratio once and record all equivalent gain and full-scale pairs. At 8 bits, the input-referred step is twice the input-referred half-range divided by 256. The ADC rails are asymmetric by one step, matching the existing quantizer.

The decision rule uses the clean unquantized inputs as the reference. For each seed, a setting stays within the margin if the whole paired 95% patient-bootstrap interval lies within ±1% of that seed's clean macro-AUROC. A setting is confirmed below the margin if the upper endpoint lies below the lower margin. An interval crossing a margin is inconclusive. Report all three seeds separately and require all three to pass for a setting to qualify. Each contrast uses 4,000 paired patient-cluster draws. Unquantized noisy controls show how much of the change is already present before quantization. The clipping statistics record the fractions of samples and records hitting the input-referred quantizer limits.

## Results

The NRP job `afe-adc-wander-ravi` completed on a TITAN Xp from 18:53:51 to 19:01:09 UTC on December 10, 2026. It evaluated 26 conditions covering 13 input-referred half-ranges at each SNR on 2,158 ECGs from 1,877 patients. All checkpoint hashes match the archived clean models. Each interval had 4,000 valid resamples.

| Pooled wander SNR | Every seed within the margin | Settings without a unanimous pass or failure | Every seed below the margin |
| --- | --- | --- | --- |
| 12 dB | ±1, ±1.25, ±2, ±2.5, ±5 mV | ±0.5, ±0.625, ±10 mV | ±0.0625, ±0.125, ±0.25, ±20, ±40 mV |
| 0 dB | None | ±0.625, ±1, ±1.25, ±2, ±2.5, ±5, ±10 mV | ±0.0625, ±0.125, ±0.25, ±0.5, ±20, ±40 mV |

At 12 dB, the narrow-side transition is between the tested ±0.625 and ±1 mV settings. Clipping dropped from 1.33% to 0.36% of samples between those settings. On the wide side, ±5 mV passed, ±10 mV was inconclusive across seeds, and ±20 mV was below the margin across seeds. No samples clipped at those three settings. The input-referred step was 39.1, 78.1, and 156.3 µV, respectively. At ±20 mV, macro-AUROC fell by 3.58–4.67 percentage points across seeds at 12 dB.

At 0 dB, even the unquantized noisy reference lost 0.62–0.63 percentage points versus clean. Its paired interval crossed the lower margin for every seed. At ±2.5 mV, 8-bit lost 0.66–0.70 points versus clean, only 0.03–0.08 points more than the unquantized noisy control by point estimate. The stricter claim against clean performance therefore remains unresolved for those moderate ranges. The confidence intervals condition on one recorded artifact source and one assignment of windows, and the sweep establishes tested points on the 500 Hz fold.

[Full per-seed results and gain/full-scale mappings](../../results/adc-wander-range/summary.json)

## Reproduce

Download `bw.hea` and `bw.dat` from [MIT-BIH NSTDB 1.0.0](https://physionet.org/content/nstdb/1.0.0/) alongside the local PTB-XL cache and checkpoint directories. Then run:

```bash
python -m analysis.sweep_adc_wander \
  --ptbxl data/raw/ptbxl/ptb-xl-1.0.3 --data-cache outputs/ptbxl_cache \
  --nstdb data/raw/nstdb --baseline-dir outputs/baseline_clean \
  --output outputs/adc-wander-range --device cuda
```

The NRP job mounts the checked-in source with `kubectl -n cms-ml create configmap afe-adc-wander --from-file=analysis/sweep_adc_wander.py` and runs the same evaluation on the research volume.
