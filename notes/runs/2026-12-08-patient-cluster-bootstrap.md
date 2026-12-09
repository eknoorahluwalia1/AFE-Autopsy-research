# 2026-12-08 paired patient-cluster bootstrap

## Scope

Regenerate per-record predictions for the existing 500 Hz ADC sweep without retraining the clean baselines. Compare 6-bit and 8-bit predictions with the matching clean predictions at both 100 Hz and 500 Hz, then compare the 8-bit predictions between sample rates. All comparisons use the same official fold-10 records and patient clusters.

## 500 Hz prediction run

- NRP context: `nautilus`; namespace: `cms-ml`; PVC: `afe-autopsy-data`.
- Job: `afe-adc-bit-predictions`; pod: pending run.
- Target GPU: NVIDIA GeForce RTX 3090. The initial A10 job stayed Pending for 14 minutes because A10 devices were fully allocated; an A40 replacement also stayed Pending because all three A40 devices were occupied; the L40 job remained Pending because its GPU pool was full. All were deleted before their containers started, so no inference ran on them. The RTX 3090 inventory listed 49 Ready/schedulable nodes. The scheduler also reported CPU shortages with a 4-CPU request, so the current manifest matches 2 CPU requests/limits with 2 OpenMP/BLAS threads. Image: `pytorch/pytorch@sha256:77f17f843507062875ce8be2a6f76aa6aa3df7f9ef1e31d9d7432f4b0f563dee`.
- Code commit: pending.
- Exact command: `python -u run.py sweep_adc_bits.yaml --data-dir data/raw/ptbxl/ptb-xl-1.0.3 --data-cache outputs/ptbxl_cache --baseline-dir outputs/baseline_clean --output-dir outputs/sweep_adc_bits_patient_ci --device cuda`.
- Output directory is separate from the existing 500 Hz archive. The current baseline checkpoints and PTB-XL cache remain in place.

## Analysis

`analysis/compare_sample_rate_bootstrap.py` computes 10,000 paired percentile-bootstrap replicates per contrast, resampling patients and retaining all records for each sampled patient. It reports separate seed-specific intervals for 6-bit and 8-bit versus clean at each rate, plus the paired 500 Hz minus 100 Hz 8-bit contrast. Seeds share the same patients, so their intervals are not independent replicates. A 1% equivalence margin is calculated relative to the matching clean AUROC.

## Results

Pending completion of the NRP run and bootstrap analysis.

## Next steps

Use the patient-cluster intervals to decide whether the 8-bit point estimate is supported within the predefined relative 1% margin. Then replace the conversion-energy proxy with component-specific ADC/AFE power, area, and price data.
