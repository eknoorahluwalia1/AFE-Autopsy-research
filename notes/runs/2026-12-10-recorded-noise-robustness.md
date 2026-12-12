# 2026-12-10 Recorded-noise assignment and SNR robustness

This follow-up checks whether the recorded-noise classifier result changes with
the chosen NSTDB windows and pooled SNR. It uses the same clean-trained 500 Hz
lead II PTB-XL classifiers as the earlier one-assignment stress test.

## Method

The experiment evaluated the official fold-10 cohort: 2,158 ECG records from
1,877 patients. It used the fixed clean checkpoint for each of model seeds 0,
1, and 2.

For each of the three MIT-BIH NSTDB sources—baseline wander (bw), electrode
motion (em), and muscle artifact (ma)—the input is divided into 10-second
windows and resampled from 360 Hz to 500 Hz. There are 360 channel-windows per
source. Five random assignment seeds (20261209 through 20261213) assign those
windows to the ECG records. Each assignment is shared across noise sources,
model seeds, and SNR levels.

Each source is scaled to pooled SNR targets of 6, 12, and 18 dB. The same
assigned window is reused at all three SNRs, so the comparisons vary its
strength without changing its waveform. The experiment contains 5 assignments
× 3 sources × 3 SNRs × 3 model seeds, or 135 paired contrasts.

For each contrast, the analysis used 2,000 paired patient-cluster bootstrap
draws against clean predictions. The same patient resamples are reused across
conditions for each model seed. Each 95% interval is conditional on its one
window assignment. The assignment ranges below summarize five permutations of
the same NSTDB recordings; they are not estimates across independent recording
sessions. Model seeds share the same patients and are not independent test
sets.

The NRP GPU job completed on 2026-12-10 from 21:17:28 to 21:24:10 UTC. All
achieved pooled SNRs were within 0.000001 dB of target. The aggregate output
contains no record or patient IDs. Per-record predictions remain on the NRP
PVC under outputs/recorded_noise_robustness_20261210.

## Results

The table shows the observed AUROC changes across the 15 assignment/model-seed
combinations for each source and SNR. A negative value means the noisy input
scored below clean. The gate counts classify each of the 15 patient intervals
as within the relative 1% clean-AUROC margin, below its lower bound, or
inconclusive.

| Noise source | SNR (dB) | Observed Δ macro AUROC (pp) | Within / below margin / inconclusive |
|---|---:|---:|---:|
| Baseline wander | 6 | -0.38 to +0.13 | 15 / 0 / 0 |
| Baseline wander | 12 | -0.16 to +0.09 | 15 / 0 / 0 |
| Baseline wander | 18 | -0.08 to +0.04 | 15 / 0 / 0 |
| Electrode motion | 6 | -3.15 to -1.91 | 0 / 15 / 0 |
| Electrode motion | 12 | -0.97 to -0.47 | 2 / 0 / 13 |
| Electrode motion | 18 | -0.27 to -0.06 | 15 / 0 / 0 |
| Muscle artifact | 6 | -1.65 to -0.82 | 0 / 5 / 10 |
| Muscle artifact | 12 | -0.39 to -0.02 | 15 / 0 / 0 |
| Muscle artifact | 18 | -0.07 to +0.11 | 15 / 0 / 0 |

At 6 dB, all 15 electrode-motion intervals confirmed a loss beyond the 1%
margin. Muscle artifact also reduced AUROC at 6 dB: all 15 intervals were
below zero, but only five confirmed loss beyond the margin. At 12 dB, all 15
electrode-motion intervals were below zero, while 13 crossed the lower 1%
margin and remained inconclusive for that gate. At 18 dB, all 45 intervals
across the three noise sources were within the margin. Baseline wander stayed
within the margin at every tested SNR.

The figure shows the mean change across assignments for each model seed. Its
error bars show the observed min–max assignment range, not confidence
intervals. The shaded band is the relative 1% margin.

![Recorded-noise classifier AUROC changes across SNRs and window assignments](../../figures/recorded_noise_snr_assignment_robustness.png)

The full patient intervals, assignment hashes, and per-seed estimates are in
the [aggregate JSON](../../analysis/recorded_noise_robustness_patient_bootstrap.json).
The vector figure is available as
[PDF](../../figures/recorded_noise_snr_assignment_robustness.pdf).

## Limits

These are additive waveform stress tests after resampling onto the classifier
input grid. They do not test interactions with high-pass filtering, clipping,
or ADC quantization. The five assignments reuse the same three NSTDB source
records, so they do not measure variation between recording sessions. These
results also do not establish performance on hardware or on a new patient
cohort.

## Reproduce

The NRP job and mounted analysis scripts are in
infra/nrp/recorded-noise-robustness-job.yaml. To recreate the local figure from
the aggregate output, run:

~~~powershell
python figures/gen_fig_recorded_noise_robustness.py
~~~