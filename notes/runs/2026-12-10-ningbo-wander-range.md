# Ningbo replication of the 8-bit ADC range sweep

This repeats the PTB-XL baseline-wander sweep on PhysioNet ECG Arrhythmia v1.0.0 records from Ningbo First Hospital. It uses the existing [Ningbo cohort loader](../../analysis/evaluate_ningbo.py) and the same mapped labels as the [first external evaluation](2026-12-10-ningbo-external-validation.md). The three clean-trained PTB-XL checkpoints stay frozen.

The [PTB-XL sweep protocol](2026-12-10-adc-wander-range.md) defines the gain and full-scale grid, the 12 and 0 dB pooled wander levels, and the margin rule. Reuse the same MIT-BIH NSTDB baseline-wander files and assignment seed. Scale noise power relative to the Ningbo cohort's ECG power, and pair every quantized result with clean unquantized inference on the same Ningbo records. Each seed uses 4,000 patient-bootstrap draws; its margin is ±1% of its clean Ningbo macro-AUROC.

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
