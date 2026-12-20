# Recorded-noise interaction across SNRs with the nominal AFE chain

## Question and protocol

Does the recorded-noise interaction with the simulated AFE chain change across
pooled SNRs? This follow-up uses the 0.05 Hz first-order high-pass, 150 Hz
second-order low-pass, and ideal 8-bit ADC over ±5 mV from the nominal chain
run. Filtering uses a zero-state causal Butterworth chain on a 1 kHz analog
grid, then samples back to 500 Hz. No additional analog noise is added.

The fixed models use lead II from PTB-XL v1.0.3 official fold 10 (2,158 records
from 1,877 patients). The recorded-noise conditions use baseline wander
(`bw`), electrode motion (`em`), and muscle artifact (`ma`), five assignments
of the same 360 NSTDB windows per source, and pooled SNRs of 6, 12, and 18 dB.
The three model seeds and all data and checkpoint hashes are recorded in the
aggregate JSON.

At each SNR, the primary contrast is the AFE-chain effect with recorded noise
minus the AFE-chain effect without noise, in macro-AUROC percentage points.
The 6 and 18 dB interactions are also compared with 12 dB using the same
patient-cluster bootstrap resamples. There are 5,000 draws for each source,
assignment, and model seed. Intervals are pointwise and unadjusted.

The runner checks the cohort, checkpoints, NSTDB files, window assignments,
record and patient IDs, labels, achieved SNR, and the saved nominal predictions
and intervals. The 12 dB aggregate reproduced the nominal chain run exactly;
the raw 12 dB predictions also matched the recorded-noise robustness aggregate.

## Run status

The NRP job `afe-recorded-noise-afe-snr-interaction` completed successfully on
2026-12-13. Its pod ran from 02:59:29 to 03:35:48 UTC (36 minutes 19 seconds)
on `k8s-chase-ci-04.calit2.optiputer.net`. The result was retrieved from the
PVC at `outputs/recorded_noise_afe_snr_interaction_20261212/results.json`.
Per-record predictions remain on the research PVC; only aggregate results are
committed here.

## Results

Each SNR has 45 source, assignment, and model-seed contrasts. The table reports
the mean and range of point estimates. The intervals use patient-cluster
resampling and are conditional on one window assignment and model seed.

| Pooled SNR (dB) | Mean AUROC interaction (pp) | Point range (pp) | Interaction intervals excluding zero | Mean paired change vs 12 dB (pp) | Paired-change intervals excluding zero |
|---:|---:|---:|---:|---:|---:|
| 6 | +0.092 | −0.183 to +0.250 | 3/45 | +0.036 | 3/45 |
| 12 | +0.056 | −0.048 to +0.193 | 1/45 | +0.000 | 0/45 |
| 18 | +0.037 | −0.067 to +0.164 | 1/45 | −0.019 | 3/45 |

Across all 135 interaction intervals, endpoints ranged from −0.440 to +0.522
pp. For the 90 nonnominal paired changes, endpoints ranged from −0.481 to
+0.478 pp. These endpoints stay inside the approximate ±0.853 pp relative 1%
margin, but this is not a formal equivalence test. Six nonnominal paired-change
intervals excluded zero without multiplicity adjustment.

Macro-F1 is secondary. Mean interactions were +0.228, +0.175, and +0.130 pp at
6, 12, and 18 dB. Five of 135 pointwise intervals excluded zero. Five of 90
nonnominal paired-change intervals excluded zero, all at 18 dB. These results
are also unadjusted.

The largest pooled-SNR deviation was 4.63 × 10⁻⁷ dB, and no samples clipped.
The five assignments reuse the same NSTDB recordings, so they do not measure
recording-session variation. This simulation covers one test fold, lead,
filter/ADC chain, and set of fixed classifiers. It does not establish hardware
or clinical performance, nor behavior at other ADC ranges, added analog noise,
cohorts, or classifier families.

The figure shows mean paired AUROC changes by source. Whiskers show the range
across five assignments, not confidence intervals; patient-bootstrap
intervals are in the aggregate JSON. See the [PNG](../../figures/recorded_noise_afe_snr_interaction.png)
and [PDF](../../figures/recorded_noise_afe_snr_interaction.pdf).
