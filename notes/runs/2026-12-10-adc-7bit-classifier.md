# 7-bit ADC classifier comparison

This run fills the gap between the existing 6-bit and 8-bit fold-10 ADC comparisons. It evaluates the three frozen clean-trained lead-II ResNet checkpoints at 7 bits and a 5 mV ADC half-range (unity gain) on matched 100 Hz and 500 Hz PTB-XL inputs.

The input-referred step is 78.125 µV. The run saves aligned clean and quantized predictions for each model seed. The analysis uses 10,000 paired patient-cluster bootstrap draws for 7-bit minus clean at each rate, plus a paired 500 Hz minus 100 Hz comparison. It reports the relative ±1% margin separately for each clean baseline, along with sample and record clipping rates. The three model seeds share the same patients and are not independent test sets.

## Results

The NRP job completed successfully on 2026-12-10. All six rate/seed comparisons used 2,158 aligned fold-10 records from 1,877 patients and had 10,000 valid patient-cluster bootstrap draws. Inference ran on CUDA. The node GPU model could not be read because cluster RBAC denied that query.

The 7-bit quantizer had a 78.125 µV input-referred step at both rates. No samples or records clipped. The table reports paired AUROC change from the matching clean checkpoint. The 1% margin is computed separately from each clean model AUROC (about 0.85 percentage points).

| Sample rate | Seed | Δ macro AUROC, pp | 95% patient-cluster CI, pp | Decision |
|---:|---:|---:|---:|:---|
| 100 Hz | 0 | -0.350 | [-0.631, -0.062] | Within margin |
| 100 Hz | 1 | -0.434 | [-0.679, -0.192] | Within margin |
| 100 Hz | 2 | -0.757 | [-1.140, -0.373] | Inconclusive |
| 500 Hz | 0 | -0.401 | [-0.710, -0.092] | Within margin |
| 500 Hz | 1 | -0.807 | [-1.145, -0.477] | Inconclusive |
| 500 Hz | 2 | -0.773 | [-1.149, -0.389] | Inconclusive |

The gate requires every seed-specific interval to fit inside the relative ±1% margin. That condition is not met at either rate, but no interval confirms a loss beyond the margin. So 7 bits is inconclusive, not a pass or a confirmed failure. The point estimates are inside the margin and the classifier effect does not clearly differ between rates: every paired 500 Hz minus 100 Hz interval includes zero. The three model seeds share the same patients, so they do not provide three independent test sets.

Aggregate results are in [analysis/patient_bootstrap_adc_7bit.json](analysis/patient_bootstrap_adc_7bit.json). Per-record predictions and IDs remain on the research PVC; the aggregate file contains no record or patient IDs.

## Reproduce

Create the source ConfigMap and submit the NRP job:

    kubectl -n cms-ml create configmap afe-adc-7bit --from-file=sweep_adc_7bit.yaml --from-file=sweep_adc_7bit_100hz.yaml --from-file=analysis/compare_adc_7bit.py
    kubectl -n cms-ml apply -f infra/nrp/adc-7bit-job.yaml

The job runs the 500 Hz and 100 Hz inference with their matching clean checkpoints, then writes the aggregate bootstrap JSON to outputs/adc_7bit/patient_bootstrap.json. Per-record predictions and IDs stay on the research PVC.
