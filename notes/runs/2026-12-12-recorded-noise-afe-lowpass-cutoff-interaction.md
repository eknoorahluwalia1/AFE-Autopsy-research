# Recorded-noise interaction across AFE low-pass cutoffs

## Question and protocol

Does the recorded-noise interaction change when the analog-model low-pass cutoff
changes? This follow-up uses the completed 0.05 Hz high-pass / 150 Hz low-pass
run in PR #36 as its paired reference. It evaluates 40, 100, and 200 Hz
low-pass cutoffs while keeping the high-pass at 0.05 Hz.

The simulated chain uses a zero-state causal second-order Butterworth low-pass
on a 1 kHz analog grid, followed by resampling to 500 Hz and an ideal 8-bit ADC
over ±5 mV. It adds no new analog noise. The input is lead II from PTB-XL v1.0.3
official fold 10 (2,158 records from 1,877 patients), evaluated with the same
three clean-trained checkpoints as PR #36. The recorded-noise conditions use
baseline wander (`bw`), electrode motion (`em`), and muscle artifact (`ma`),
five assignments of the same 360 NSTDB windows per source, and a pooled 12 dB
SNR.

For each low-pass setting, the primary interaction is the chain effect with
recorded noise minus the chain effect without noise, in macro-AUROC percentage
points. Each alternative-cutoff interaction is also compared with the 150 Hz
interaction using the same patient-cluster bootstrap resamples. There are
5,000 draws per source, assignment, and model seed. Intervals are pointwise and
unadjusted.

Before scoring the alternative cutoffs, the runner checks the PTB-XL cohort,
checkpoint hashes, NSTDB hashes, assignment hashes, record IDs, patient IDs,
labels, achieved SNR, and the stored 150 Hz predictions and intervals against
PR #36.

## Run status

The first NRP job, `afe-recorded-noise-afe-lowpass-cutoff-interaction`, stopped
at the nominal-reference check. Its bootstrap seed did not match PR #36, so it
produced no final aggregate. The runner derives condition-specific seeds from
the base seed; PR #36 used 20261212. The retry uses that same base seed so the
150 Hz bootstrap intervals can reproduce the reference. The first job and its
partial outputs are preserved.

The retry job `afe-recorded-noise-afe-lowpass-cutoff-interaction-retry1` was
submitted on 2026-12-12 and completed successfully. Its pod ran from
2026-12-13 01:18:35 to 01:52:09 UTC (33 minutes 34 seconds) on
`k8s-haosu-09.sdsc.optiputer.net`. The runner checked the PTB-XL cohort,
checkpoint and NSTDB hashes, noise assignments, record and patient IDs, labels,
SNRs, and the stored 150 Hz predictions and bootstrap intervals against the
reference from PR #36. The AUROC and macro-F1 point estimates and intervals for
all 45 nominal rows matched. Achieved SNR values differed only by floating-point
rounding, by at most 3.6e-15 dB for those rows.

The aggregate is at
`outputs/recorded_noise_afe_lowpass_cutoff_interaction_retry1_20261212/results.json`
on the research PVC and is committed as
[`analysis/recorded_noise_afe_lowpass_cutoff_interaction.json`](../../analysis/recorded_noise_afe_lowpass_cutoff_interaction.json).
The reference aggregate SHA-256 recorded in the output is
`95e39033a9e2a4cb231dde87a73a0f04ea7e6265e4ab3b5861ad51918d255391`.
Per-record predictions remain on the PVC. The failed first job and its partial
outputs remain there too.

## Results

Each cutoff has 45 source, assignment, and model-seed contrasts. The 150 Hz
condition is the paired reference. The table gives mean interaction and mean
paired change across those contrasts. Interval counts are pointwise and
unadjusted.

| Low-pass cutoff (Hz) | Mean AUROC interaction (pp) | Point range (pp) | Interaction intervals excluding zero | Mean change vs 150 Hz (pp) | Paired-change intervals excluding zero |
|---:|---:|---:|---:|---:|---:|
| 40 | −0.004 | −0.162 to +0.194 | 1/45 | −0.059 | 3/45 |
| 100 | +0.083 | −0.058 to +0.241 | 4/45 | +0.028 | 4/45 |
| 150 | +0.056 | −0.048 to +0.193 | 1/45 | +0.000 | 0/45 |
| 200 | +0.032 | −0.174 to +0.200 | 1/45 | −0.024 | 2/45 |

Across all 180 AUROC interactions, patient-bootstrap interval endpoints ranged
from −0.352 to +0.462 pp. For the 135 nonnominal paired changes, endpoints
ranged from −0.384 to +0.253 pp. Both ranges are inside the ±0.853 pp relative
1% margin, but this is not a formal equivalence test. Seven of 180 interaction
intervals and nine of 135 paired-change intervals excluded zero without a
multiplicity adjustment.

Macro-F1 is secondary. Mean interaction was +0.068, +0.238, +0.175, and +0.290
pp at 40, 100, 150, and 200 Hz, respectively. Twelve of 180 pointwise intervals
excluded zero. Mean paired macro-F1 change versus 150 Hz was −0.107, +0.063,
0.000, and +0.115 pp; four of the 135 nonnominal paired-change intervals
excluded zero. These comparisons are also unadjusted.

The maximum pooled-SNR deviation was 4.63 × 10⁻⁷ dB, and no samples clipped.
This is a simulated filter and ideal ADC result on one PTB-XL fold, lead, and
set of fixed checkpoints. It uses three NSTDB recordings and five assignments
of their windows, so it does not measure recording-session variation. No
additional analog noise was added. The result does not establish hardware or
clinical performance, nor behavior at other SNRs, ADC ranges, cohorts, or
classifier families.

The figure shows mean paired AUROC changes by source. Its whiskers show the
range of 15 point estimates, not confidence intervals; patient-bootstrap
intervals are in the aggregate JSON. See the [PNG](../../figures/recorded_noise_afe_lowpass_cutoff_interaction.png)
and [PDF](../../figures/recorded_noise_afe_lowpass_cutoff_interaction.pdf).
