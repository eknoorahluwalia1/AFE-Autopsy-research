# Recorded-noise interaction across AFE high-pass cutoffs

## Question and protocol

Does changing the analog-model high-pass cutoff change the interaction between
recorded NSTDB noise and a fixed filter/ADC chain? This follow-up reuses the
nominal 0.05 Hz run from PR #36 as the reference and evaluates 0.5, 0.67, and
1.0 Hz. The low-pass remains 150 Hz, the ADC remains ideal 8-bit over ±5 mV,
and no additional front-end noise is added.

The analysis uses PTB-XL v1.0.3 fold 10 (2,158 records from 1,877 patients),
lead II at 500 Hz, and the same three clean-trained ResNet checkpoints (seeds
0, 1, and 2). Each input is linearly interpolated to a 1 kHz analog grid,
filtered with a zero-state causal first-order Butterworth high-pass and a
zero-state causal second-order 150 Hz low-pass, resampled to 500 Hz, and
quantized. The three NSTDB sources are baseline wander (`bw`), electrode motion
(`em`), and muscle artifact (`ma`). Five assignments (seeds 20261209 through
20261213) reuse 360 windows per source at a pooled 12 dB SNR.

There are 45 source × assignment × model-seed conditions at each of four
cutoffs. The primary interaction is `(chain effect with recorded noise) −
(chain effect without noise)`, in macro-AUROC percentage points. A second
contrast subtracts the 0.05 Hz interaction from each alternate-cutoff
interaction. Each contrast uses 5,000 paired patient-cluster bootstrap draws;
the same patient resamples are used at all four cutoffs within a condition.
All intervals are pointwise and unadjusted.

Before running the alternatives, the script checks the checkpoint, NSTDB, and
assignment hashes; prediction record IDs, patient IDs, and labels; achieved
SNR; and every stored 0.05 Hz AUROC and macro-F1 point estimate and interval
against PR #36. All 45 nominal AUROC and macro-F1 checks passed. Every contrast
had 5,000 valid bootstrap draws.

## Results

The nominal 0.05 Hz mean interaction was +0.056 pp. Mean interactions at 0.5,
0.67, and 1.0 Hz were −0.002, +0.113, and −0.030 pp. Mean paired changes from
the nominal interaction were −0.058, +0.057, and −0.086 pp. The 45-condition
point-estimate ranges and per-condition interval counts are:

| Source | High-pass (Hz) | Mean interaction (pp) | Interaction point range (pp) | Interaction intervals excluding zero | Mean change vs 0.05 Hz (pp) | Paired-change point range (pp) | Paired-change intervals excluding zero |
|---|---:|---:|---:|---:|---:|---:|---:|
| `bw` | 0.05 | +0.061 | −0.048 to +0.193 | 1/15 | +0.000 | 0.000 to 0.000 | 0/15 |
| `bw` | 0.5 | −0.014 | −0.228 to +0.105 | 1/15 | −0.075 | −0.285 to +0.053 | 3/15 |
| `bw` | 0.67 | +0.129 | +0.012 to +0.238 | 3/15 | +0.068 | −0.060 to +0.221 | 0/15 |
| `bw` | 1.0 | +0.005 | −0.121 to +0.178 | 1/15 | −0.055 | −0.274 to +0.111 | 1/15 |
| `em` | 0.05 | +0.067 | −0.035 to +0.125 | 0/15 | +0.000 | 0.000 to 0.000 | 0/15 |
| `em` | 0.5 | −0.084 | −0.335 to +0.095 | 2/15 | −0.151 | −0.459 to +0.052 | 4/15 |
| `em` | 0.67 | +0.009 | −0.260 to +0.190 | 1/15 | −0.059 | −0.384 to +0.149 | 1/15 |
| `em` | 1.0 | −0.153 | −0.393 to +0.087 | 4/15 | −0.220 | −0.517 to +0.004 | 4/15 |
| `ma` | 0.05 | +0.039 | −0.030 to +0.178 | 0/15 | +0.000 | 0.000 to 0.000 | 0/15 |
| `ma` | 0.5 | +0.093 | −0.118 to +0.251 | 2/15 | +0.053 | −0.103 to +0.240 | 0/15 |
| `ma` | 0.67 | +0.202 | +0.054 to +0.442 | 5/15 | +0.163 | +0.049 to +0.264 | 1/15 |
| `ma` | 1.0 | +0.058 | −0.137 to +0.201 | 0/15 | +0.018 | −0.173 to +0.212 | 0/15 |

Across the 135 alternate-cutoff paired changes, 14 pointwise intervals excluded
zero (7 at 0.5 Hz, 2 at 0.67 Hz, and 5 at 1.0 Hz). The interval endpoint
envelopes for both the interaction and the paired change stayed within the
approximate ±0.853 pp relative 1% margin. This does not establish equivalence.
The source and assignment means vary, and the five assignments are permutations
of the same three recordings rather than independent noise sessions. The
largest pooled SNR deviation was 4.63 × 10⁻⁷ dB, and no ADC samples clipped.

The result does not show a consistent direction of cutoff effect. It is limited
to these three NSTDB recordings, five assignments, fold-10 cohort, fixed
checkpoints, 12 dB pooled SNR, 150 Hz low-pass, and 8-bit ±5 mV ADC. It does not
measure hardware filtering, input noise, power, area, or complete system cost.

An initial diagnostic job stopped when the bootstrap interval was converted to
percentage points twice. Those outputs were discarded. After correcting the
scaling, the nominal 0.05 Hz estimates and intervals reproduced PR #36 across
all 45 conditions, and the completed run produced the results above.

## Artifacts and rerun

- Aggregate results: [`analysis/recorded_noise_afe_filter_cutoff_interaction.json`](../../analysis/recorded_noise_afe_filter_cutoff_interaction.json)
- Figure: [`figures/recorded_noise_afe_filter_cutoff_interaction.png`](../../figures/recorded_noise_afe_filter_cutoff_interaction.png) and [vector PDF](../../figures/recorded_noise_afe_filter_cutoff_interaction.pdf)
- Figure generator: [`figures/gen_fig_recorded_noise_afe_filter_cutoff_interaction.py`](../../figures/gen_fig_recorded_noise_afe_filter_cutoff_interaction.py)
- Analysis: [`analysis/recorded_noise_afe_filter_cutoff_interaction.py`](../../analysis/recorded_noise_afe_filter_cutoff_interaction.py)
- NRP job: [`infra/nrp/recorded-noise-afe-filter-cutoff-interaction-job.yaml`](../../infra/nrp/recorded-noise-afe-filter-cutoff-interaction-job.yaml)

The completed GPU job was `afe-recorded-noise-afe-filter-cutoff-interaction`.
It read the PTB-XL cohort, NSTDB recordings, baseline checkpoints, and PR #36
prediction archives from the research PVC. The per-record predictions remain
on the PVC under
`outputs/recorded_noise_afe_filter_cutoff_interaction_20261212/`; only the
summary JSON is included in the repository.

To rerun the job, create or update the ConfigMap and apply its manifest:

```bash
kubectl -n cms-ml create configmap afe-recorded-noise-afe-filter-cutoff-interaction \
  --from-file=recorded_noise_afe_filter_cutoff_interaction.py=analysis/recorded_noise_afe_filter_cutoff_interaction.py \
  --from-file=recorded_noise_afe_adc_interaction.py=analysis/recorded_noise_afe_adc_interaction.py \
  --dry-run=client -o yaml | kubectl apply -f -
kubectl apply -f infra/nrp/recorded-noise-afe-filter-cutoff-interaction-job.yaml
```

The job runs the filter comparison with:

```bash
python -u /experiment/analysis/recorded_noise_afe_filter_cutoff_interaction.py \
  --ptbxl data/raw/ptbxl/ptb-xl-1.0.3 \
  --nstdb /data/recorded-noise-classifier/nstdb \
  --baseline-dir outputs/baseline_clean \
  --reference-results outputs/recorded_noise_afe_adc_interaction_20261212/results.json \
  --reference-predictions outputs/recorded_noise_afe_adc_interaction_20261212/predictions \
  --predictions-dir outputs/recorded_noise_afe_filter_cutoff_interaction_20261212/predictions \
  --output outputs/recorded_noise_afe_filter_cutoff_interaction_20261212/results.json \
  --assignment-seeds 20261209 20261210 20261211 20261212 20261213 \
  --sources bw em ma --hp-cutoffs 0.5 0.67 1.0 \
  --replicates 5000 --bootstrap-seed 20261212 \
  --device cuda --batch-size 64
```

The figure was generated with:

```bash
python figures/gen_fig_recorded_noise_afe_filter_cutoff_interaction.py \
  --results analysis/recorded_noise_afe_filter_cutoff_interaction.json
```
