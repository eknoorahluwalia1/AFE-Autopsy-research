# 2026-12-10 patient-cluster intervals for the high-pass cutoff sweep

## What ran

This follow-up regenerated fold-10 predictions for the fixed clean-trained models under the four high-pass settings. It did not retrain any model. The run checked the regenerated clean and filtered metrics against the completed sweep summary before bootstrapping.

- Data: PTB-XL 1.0.3, lead II, 500 Hz, official fold 10.
- Test set: 2,158 records from 1,877 patient clusters.
- Models: fixed clean-trained checkpoints, seeds 0, 1, and 2.
- Conditions: first-order high-pass cutoffs of 0.05, 0.5, 0.67, and 1.0 Hz.
- Interval: paired percentile bootstrap with 10,000 resamples per cutoff. Patients are sampled with replacement, and all of each sampled patient's records stay together.
- Summary effect: the mean of the three fixed-checkpoint effects. The patient interval does not estimate variation over model training; the three seeds share the same patients.
- NRP Job: afe-highpass-patient-ci-r5, run on CPU with two requested cores. The container image and job settings are in [the NRP manifest](../../infra/nrp/highpass-patient-ci-job.yaml).

The drop is clean AUROC minus filtered AUROC in percentage points (pp), so a positive value means filtering reduced AUROC. The MI/STTC contrast is that class's drop minus the mean drop of the other four classes. Positive contrast means the class was more affected than the other classes.

## Results

Each estimate is the mean across the fixed model seeds; brackets show the paired 95% patient-cluster interval.

| Cutoff | Macro loss | NORM loss | MI loss | STTC loss | CD loss | HYP loss |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.05 Hz | -0.05 [-0.12, +0.02] | +0.03 [-0.06, +0.12] | -0.09 [-0.22, +0.04] | -0.09 [-0.21, +0.02] | -0.09 [-0.19, +0.01] | +0.00 [-0.20, +0.20] |
| 0.5 Hz | +0.41 [+0.11, +0.71] | +0.70 [+0.29, +1.10] | -0.34 [-0.79, +0.11] | +0.39 [-0.16, +0.93] | -0.40 [-0.77, -0.03] | +1.68 [+0.77, +2.59] |
| 0.67 Hz | +0.76 [+0.39, +1.12] | +1.19 [+0.67, +1.72] | -0.17 [-0.72, +0.36] | +0.81 [+0.13, +1.47] | -0.37 [-0.83, +0.09] | +2.33 [+1.23, +3.42] |
| 1.0 Hz | +1.59 [+1.11, +2.08] | +2.50 [+1.75, +3.24] | +0.29 [-0.40, +0.98] | +1.85 [+0.92, +2.78] | -0.04 [-0.69, +0.60] | +3.38 [+2.04, +4.73] |

At 0.5, 0.67, and 1.0 Hz, the MI-versus-other-class contrasts were -0.93 pp [-1.47, -0.39], -1.16 pp [-1.82, -0.53], and -1.64 pp [-2.47, -0.80]. MI was less affected than the mean of the other classes in these comparisons. The corresponding STTC contrasts were -0.02 pp [-0.59, +0.54], +0.07 pp [-0.62, +0.75], and +0.32 pp [-0.61, +1.25]; all include zero. STTC's own estimated loss was above zero at 0.67 and 1.0 Hz, but its loss was not shown to be larger than the other classes' loss.

The macro loss increases with the cutoff from 0.5 to 1.0 Hz, while the class pattern does not match H2 as written. These results do not support the prediction that MI and STTC suffer the most. Class-specific intervals and contrasts are exploratory and not adjusted for multiple comparisons.

![Patient-cluster intervals for per-class AUROC loss by cutoff](../../figures/highpass_patient_ci.png)

The full aggregate output is [analysis/highpass_patient_bootstrap.json](../../analysis/highpass_patient_bootstrap.json). The figure is also available as [PDF](../../figures/highpass_patient_ci.pdf).

## Limits

The intervals are conditional on official fold 10 and these fixed checkpoints. They do not measure uncertainty across new patients, sites, leads, or training runs. The cutoff is a simulated first-order filter, so this result does not establish hardware or clinical performance. Per-record predictions, record IDs, and patient IDs remain on the NRP PVC and are not committed.

## Reproduce

The run uses the highpass-patient-ci phase in [infra/nrp/runner.sh](../../infra/nrp/runner.sh) and [the NRP Job manifest](../../infra/nrp/highpass-patient-ci-job.yaml). It requires the PTB-XL cache, baseline checkpoints, completed high-pass sweep outputs, and PVC afe-autopsy-data. The analysis writes the aggregate JSON and figures to the paths linked above.
