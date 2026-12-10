# 2026-12-10 CMRR and electrode-mismatch classifier experiment

## Scope

This run evaluates the fixed clean-trained ResNet on PTB-XL fold 10 after a
simulated 60 Hz common-mode mains signal passes through the CMRR and electrode
impedance-mismatch model. It compares the same predictions against clean input
and the existing 6-bit, 500 Hz ADC run.

The first 12-condition run used 1 mV common-mode mains. It produced almost no
AUROC change. The earlier signal-level CMRR check used 100 mV, so the 1 mV
setting was 100 times smaller. I kept that run as a pilot and reran the same
grid at 100 mV.

## Method

The classifier run uses one lead (II), 500 Hz, the three clean-model seeds
(0, 1, and 2), and all 2,158 labeled records in official fold 10. The paired
bootstrap groups those records into 1,877 patient clusters and uses 10,000
resamples for each seed. Each seed is reported separately because the seeds
share the same patients.

The grid combines CMRR values of 60, 80, 100, and 120 dB with `z_b` values of
1 kΩ, 10 kΩ, and 100 kΩ. `z_a` stays at 1 kΩ, so the largest setting is a 99 kΩ
electrode mismatch. Other settings are 100 mV common-mode mains at 60 Hz,
gain 1, 16-bit ADC, 5 mV input full scale, and no amplifier noise or analog
filtering. The models stay fixed; this is a robustness test, not retraining.

The NRP job ran on a GTX 1080 Ti with the pinned PyTorch image
`pytorch/pytorch@sha256:77f17f843507062875ce8be2a6f76aa6aa3df7f9ef1e31d9d7432f4b0f563dee`.
The 100 mV run used commit `050236bc05b1ecda79800c3c79fbadbb3c705ced` and
finished with exit code 0. The aggregate condition summaries and runtime
metadata are archived under
[`results/cmrr_mismatch_classifier_100mv/`](../../results/cmrr_mismatch_classifier_100mv/).
Per-record predictions remain in the local `outputs/` folder and are not part of
the PR.

## Results

At 100 mV, 60 dB CMRR and 99 kΩ mismatch reduced macro AUROC by 5.38, 6.05, and
5.42 percentage points for seeds 0, 1, and 2. At 80 dB or higher, the AUROC
drops were near zero for every mismatch setting. At 60 dB, changing `z_b` from
1 kΩ to 100 kΩ added 1.29, 0.97, and 0.97 percentage points of loss across the
three seeds. The paired 95% intervals for mismatched minus matched AUROC were
[-1.47, -1.12], [-1.09, -0.84], and [-1.10, -0.84] points.

The largest CMRR/mismatch condition also had a larger point-estimate drop than
the 6-bit ADC run for all three seeds. However, the paired difference between
the CMRR drop and ADC drop had 95% intervals of [-0.05, 1.76], [-0.33, 1.72],
and [0.05, 1.99] points. Only seed 2's interval excludes zero. The result
supports an added mismatch penalty at 60 dB, but it does not show consistently
across seeds that this condition hurts more than the 6-bit ADC. H1 is not
established by this run.

| Model seed | 60 dB / 99 kΩ drop | 6-bit ADC drop | CMRR minus ADC drop (95% CI) |
|---:|---:|---:|---:|
| 0 | 5.38 pp | 4.53 pp | +0.85 pp (-0.05, 1.76) |
| 1 | 6.05 pp | 5.34 pp | +0.70 pp (-0.33, 1.72) |
| 2 | 5.42 pp | 4.38 pp | +1.03 pp (0.05, 1.99) |

Macro-F1 also fell at 60 dB and 99 kΩ mismatch: 5.72, 12.52, and 7.33 points
for seeds 0, 1, and 2. Per-class AUROC and all condition metrics are in the
archived `summary.json` files.

| CMRR | `z_b` | Seed 0 drop | Seed 1 drop | Seed 2 drop |
|---:|---:|---:|---:|---:|
| 60 dB | 1 kΩ | +4.09 pp | +5.08 pp | +4.44 pp |
| 60 dB | 10 kΩ | +4.19 pp | +5.16 pp | +4.52 pp |
| 60 dB | 100 kΩ | +5.38 pp | +6.05 pp | +5.42 pp |
| 80 dB | 100 kΩ | -0.01 pp | +0.11 pp | +0.04 pp |
| 100 dB | 100 kΩ | -0.06 pp | -0.04 pp | -0.06 pp |
| 120 dB | 100 kΩ | -0.06 pp | -0.04 pp | -0.06 pp |

Positive drops mean lower AUROC than clean. The full 12-condition paired
intervals are in
[`analysis/cmrr_mismatch_patient_bootstrap_100mv.json`](../../analysis/cmrr_mismatch_patient_bootstrap_100mv.json).
The 1 mV pilot's intervals are in
[`analysis/cmrr_mismatch_patient_bootstrap_1mv.json`](../../analysis/cmrr_mismatch_patient_bootstrap_1mv.json).

![Seed-specific macro-AUROC changes under 100 mV common-mode mains](../../figures/ptbxl_cmrr_mismatch_100mv.png)

## Reproduce

With the PTB-XL cache and clean checkpoints available, run:

```powershell
python run.py sweep_cmrr_mismatch_100mv.yaml `
  --data-dir data/raw/ptbxl/ptb-xl-1.0.3 `
  --data-cache outputs/ptbxl_cache `
  --baseline-dir outputs/baseline_clean `
  --output-dir outputs/cmrr_mismatch_classifier_100mv `
  --device cuda

python -m analysis.compare_cmrr_mismatch_bootstrap `
  --sweep-root outputs/cmrr_mismatch_classifier_100mv `
  --adc-root results/adc_bit_depth_sweep_500hz_patient_ci `
  --output analysis/cmrr_mismatch_patient_bootstrap_100mv.json `
  --replicates 10000 --seed 20261210

python figures/gen_fig_cmrr_mismatch.py
```

## Limits

This is synthetic 60 Hz pickup through the repository's simplified electrode
divider and amplifier model. It uses one lead and one test fold with fixed
models. It does not validate the impedance model against real electrodes, and
it does not measure component power, area, or price. The separate classifier
test using recorded NSTDB noise is still open.
