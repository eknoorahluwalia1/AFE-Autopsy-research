# Ningbo replication of the 8-bit ADC range sweep

This repeats the PTB-XL baseline-wander sweep on PhysioNet ECG Arrhythmia v1.0.0 records from Ningbo First Hospital. It uses the existing [Ningbo cohort loader](../../analysis/evaluate_ningbo.py) and the same mapped labels as the [first external evaluation](2026-12-10-ningbo-external-validation.md). The three clean-trained PTB-XL checkpoints stay frozen.

The [PTB-XL sweep protocol](2026-12-10-adc-wander-range.md) defines the gain and full-scale grid, the 12 and 0 dB pooled wander levels, and the margin rule. Reuse the same MIT-BIH NSTDB baseline-wander files and assignment seed. Scale noise power relative to the Ningbo cohort's ECG power, and pair every quantized result with clean unquantized inference on the same Ningbo records. Each seed uses 4,000 patient-bootstrap draws; its margin is ±1% of its clean Ningbo macro-AUROC.

## Results

The indexed NRP job finished both tasks on December 10, 2026, from 19:10:49 to 19:25:27 UTC. Both tasks verified all 69,810 source files and used the same 16,787 patients as the first Ningbo evaluation. The original clean Ningbo macro-AUROCs reproduced to within 0.00002. Checkpoint hashes, wander recording hashes, gain/full-scale settings, bootstrap count, and margin rule matched the PTB-XL sweep. Both Ningbo SNR tasks used identical window assignments.

| Pooled wander SNR | All three seeds within the margin | Other tested settings without a unanimous pass or failure | All three seeds below the margin |
| --- | --- | --- | --- |
| 12 dB | ±1, ±1.25, ±2, ±2.5, ±5 mV | ±0.5, ±0.625, ±10 mV | ±0.0625, ±0.125, ±0.25, ±20, ±40 mV |
| 0 dB | None | ±1, ±1.25, ±2, ±2.5, ±5 mV | ±0.0625, ±0.125, ±0.25, ±0.5, ±0.625, ±10, ±20, ±40 mV |

At 12 dB, the all-seed passing settings match PTB-XL exactly. Near the lower boundary, clipped samples fell from 1.68% at ±0.625 mV to 0.52% at ±1 mV. At ±5 mV, Ningbo lost 0.09–0.24 macro-AUROC percentage points. At ±10 mV, all three intervals crossed the lower margin. At ±20 mV, there was no clipping and AUROC fell by 4.32–5.53 points. The input-referred 8-bit steps at ±5, ±10, and ±20 mV were 39.1, 78.1, and 156.3 µV, respectively.

At 0 dB, no tested range passed on either dataset. The unquantized Ningbo control lost 0.79–1.18 points. Two intervals crossed the lower margin and one fell entirely below it. Ningbo also showed a confirmed loss beyond the margin for all seeds at ±10 mV, where the PTB-XL intervals were inconclusive.

These are tested settings on mapped 500 Hz lead II records using ideal clipping and quantization. The confidence intervals condition on one recorded baseline-wander source and one assignment of windows.

[Full Ningbo results](../../results/ningbo-wander-range/summary.json)

## Reproduce

After downloading the public Ningbo and NSTDB files and preparing the frozen checkpoints:

```bash
python -m analysis.sweep_adc_wander \
  --ningbo data/raw/ecg-arrhythmia-1.0.0-ningbo \
  --nstdb data/raw/nstdb --baseline-dir outputs/baseline_clean \
  --output outputs/ningbo-wander-range --device cuda
```

The NRP manifest verifies and extracts the same release to local storage and uses one indexed task per SNR.

```bash
kubectl -n cms-ml create configmap afe-ningbo-wander \
  --from-file=analysis/sweep_adc_wander.py \
  --from-file=analysis/evaluate_ningbo.py --from-file=data/download_ningbo.py
kubectl -n cms-ml apply -f infra/nrp/ningbo-wander-job.yaml
```
