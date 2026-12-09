# 2026-12-08 paired patient-cluster bootstrap

## Scope

Regenerate per-record predictions for the existing 500 Hz ADC sweep without retraining the clean baselines. Compare 6-bit and 8-bit predictions with the matching clean predictions at both 100 Hz and 500 Hz, then compare the 8-bit predictions between sample rates. All comparisons use the same official fold-10 records and patient clusters.

## NRP inference run

- Context: `nautilus`; namespace: `cms-ml`; PVC: `afe-autopsy-data`.
- Final Job: `afe-adc-bit-predictions`; pod: `afe-adc-bit-predictions-9rktx`.
- Node: `ry-gpu-02.sdsc.optiputer.net`; GPU product: `NVIDIA-GeForce-RTX-3090`.
- Image: `pytorch/pytorch@sha256:77f17f843507062875ce8be2a6f76aa6aa3df7f9ef1e31d9d7432f4b0f563dee`.
- Run commit recorded by `environment.json`: `a55090114fc7cf50de5b0d97dce6f104e257dd37`.
- Job created at `2026-12-09T05:16:59Z` and completed at `2026-12-09T05:25:12Z` (8m13s). The pod was scheduled at `05:18:18Z`; its container started at `05:23:17Z`. The runner recorded `05:23:57Z` to `05:25:07Z`, exit code 0. The container had zero restarts.
- Final resources: 2 CPU, 16 GiB memory, 20 GiB ephemeral storage, 1 GPU, and 2 GiB `/dev/shm`; OpenMP/MKL/OpenBLAS/NumExpr thread counts were 2. The manifest used `activeDeadlineSeconds: 86400` and `backoffLimit: 0`.
- The first A10 job stayed Pending for about 14 minutes; an A40 and then an L40 job also stayed Pending. Those Jobs were removed before their containers started. The final job was pinned to the RTX 3090 pool after its inventory showed 49 Ready/schedulable nodes. Scheduler events showed CPU pressure at 4 CPUs, so the committed manifest was changed to 2 CPU requests/limits and 2 threads before the final submission. Each manifest change was committed and synced before applying its replacement Job; no live deadline patch was made.
- Exact command: `python -u run.py sweep_adc_bits.yaml --data-dir data/raw/ptbxl/ptb-xl-1.0.3 --data-cache outputs/ptbxl_cache --baseline-dir outputs/baseline_clean --output-dir outputs/sweep_adc_bits_patient_ci --device cuda`.
- `run.pid` records PID 493. The Job completed and was deleted after output retrieval, so no runner remains active. The transfer helper was also deleted. GPU utilization telemetry was not captured.

## Artifact verification

The output is stored in `results/adc_bit_depth_sweep_500hz_patient_ci/`, including the summary, progress file, config, CSV, 18 prediction NPZs, run log, environment metadata, PID, and per-file SHA256 manifest. The progress file says `complete: true`; the summary reports 2,158 fold-10 records at 500 Hz with seeds 0, 1, and 2. The transferred archive hash matched the PVC hash: `5d1d73634eedcee9ed061cace6da725ffbb299689c47070a5f5bf22c8a8bf510`.

The 500 Hz per-seed AUROCs for all five ADC settings matched the archived summary exactly (maximum absolute difference 0). Cache and checkpoint SHA256 hashes also matched before and after syncing code:

- `outputs/ptbxl_cache/signals_v.npy`: `8a572868c612119c1d62d30b25d4d94f01430e87a67a097b1029a979b05a4bb8`
- `outputs/ptbxl_cache_100hz/signals_v.npy`: `8edfd49434597dab4d211d90a1d01ce795622e275dbc344530dc2782b40c6ded`
- `outputs/baseline_clean/seed_0/best.pt`: `f178b24e0eb47577bff80b662fb1e4f2314189c5fec1fb1d5231d6ef2272f582`
- `outputs/baseline_clean/seed_1/best.pt`: `84dcb559348fe8491d8cfeb4145b46054e4ac6b380545e79e697bac16d2873ab`
- `outputs/baseline_clean/seed_2/best.pt`: `ea759ae28f4f4a08f1a974b3181e32ec338c27728af3ec4ce66c4ac5d64f0530`

## Analysis method

`analysis/compare_sample_rate_bootstrap.py` ran 10,000 paired percentile-bootstrap replicates for each of 15 contrasts. It resamples the 1,877 patients with replacement, retaining every record from each sampled patient. Integer cluster multiplicities are applied as record weights; `analysis/patient_bootstrap.py` precomputes score tie groups and evaluates weighted AUROC without sorting inside every replicate. This gives the same weighted ranking calculation as explicitly repeating records. All 10,000 replicates were valid for each contrast. The analysis code was at commit `134e8c2`.

The within-rate contrast is quantized minus clean. The cross-rate contrast is 500 Hz minus 100 Hz at 8 bits. The relative 1% margin is calculated from the matching clean AUROC, about ±0.85 percentage points here. Seed-specific intervals are shown separately because all three seeds use the same patients.

## Results

All values below are AUROC percentage-point differences with 95% CIs.

| Rate | Bits | Seed 0 | Seed 1 | Seed 2 | Within relative 1% margin? |
|---|---:|---:|---:|---:|:---:|
| 100 Hz | 6 | -2.352 (-2.967, -1.737) | -2.348 (-2.909, -1.804) | -4.265 (-5.011, -3.549) | No |
| 100 Hz | 8 | -0.070 (-0.206, 0.065) | -0.097 (-0.202, 0.011) | -0.366 (-0.561, -0.170) | Yes |
| 500 Hz | 6 | -4.535 (-5.349, -3.746) | -5.344 (-6.193, -4.502) | -4.383 (-5.174, -3.595) | No |
| 500 Hz | 8 | -0.019 (-0.161, 0.124) | -0.067 (-0.214, 0.080) | -0.219 (-0.420, -0.024) | Yes |

For the paired 500 Hz minus 100 Hz 8-bit contrast, seed 0 was +0.057 pp (-0.513, 0.620), seed 1 was +0.283 pp (-0.260, 0.822), and seed 2 was +0.322 pp (-0.250, 0.891). Every interval includes zero, so this test fold does not resolve a sample-rate difference. All 8-bit within-rate intervals are inside the predeclared margin; all 6-bit intervals are outside it. This supports the 8-bit margin on official fold 10, not on other datasets or clinical performance.

The complete result is in `analysis/patient_bootstrap_adc_sample_rates.json`. Reproduce it with:

```powershell
python analysis/compare_sample_rate_bootstrap.py `
  --root-100hz results/adc_bit_depth_sweep_100hz `
  --root-500hz results/adc_bit_depth_sweep_500hz_patient_ci `
  --replicates 10000 `
  --seed 20261208 `
  --output analysis/patient_bootstrap_adc_sample_rates.json
```

## Next steps

Generate per-record recovery predictions before calculating the remaining recovery-vs-fixed patient interval. Then replace the conversion-energy proxy with component-specific ADC/AFE power, area, and price data. The MIT-BIH recorded-noise benchmark also remains open.
