# Recorded-noise interaction across ADC input ranges

## Question and protocol

Does the recorded-noise interaction with the simulated AFE change when the
input-referred range of the 8-bit ADC changes? This follow-up keeps the
0.05 Hz first-order high-pass, 150 Hz second-order low-pass, 1 kHz analog grid,
zero-state causal Butterworth filtering, 500 Hz output, and pooled 12 dB
recorded-noise SNR fixed. It adds no analog noise.

The tested ADC half-ranges are ±0.625, ±1, ±1.25, ±2, ±2.5, ±5, ±10, ±20,
and ±40 mV. At eight bits, these correspond to steps from 4.883 to 312.5 µV.
The ±5 mV setting is the reference. The experiment uses PTB-XL v1.0.3 official
fold 10 (2,158 records from 1,877 patients), lead II, three fixed model seeds,
the three NSTDB sources, and the same five recorded-window assignments used in
the preceding AFE runs.

For each range, the primary interaction is the AFE-chain effect with recorded
noise minus the AFE-chain effect without recorded noise. The range contrast is
the interaction at that half-range minus the interaction at ±5 mV. Each range
has 45 source × assignment × model-seed conditions. Patient-cluster bootstrap
intervals use 5,000 draws per condition. The paired range contrasts share each
patient resample across all nine ADC settings. Intervals are pointwise and
unadjusted; containment within the approximate ±0.853 percentage-point AUROC
margin is not a formal equivalence test.

## NRP execution

The initial job, `afe-recorded-noise-afe-adc-range`, loaded the cohort and
completed inference and bootstrap analysis for ±0.625 mV, but failed while
writing the per-range checkpoint because its nested output directory had not
been created. No result was accepted from that attempt. The corrected retry,
`afe-recorded-noise-afe-adc-range-retry1`, completed in namespace `cms-ml` on
the `nautilus` context. Its output is under
`outputs/recorded_noise_afe_adc_range_interaction_20261213_retry1/` on the
research PVC. The final aggregate was copied from the PVC after the job
completed; per-record predictions remain on the PVC.

To reproduce the job, create or update its ConfigMap and apply the manifest:

```bash
kubectl -n cms-ml create configmap afe-recorded-noise-afe-adc-range \
  --from-file=recorded_noise_afe_adc_range.py=analysis/recorded_noise_afe_adc_range.py \
  --from-file=recorded_noise_afe_adc_interaction.py=analysis/recorded_noise_afe_adc_interaction.py \
  --dry-run=client -o yaml | kubectl apply -f -
kubectl apply -f infra/nrp/recorded-noise-afe-adc-range-job.yaml
```

## Results

The completed aggregate contains 405 interaction rows and 405 paired-range
contrasts, with 5,000 valid patient-cluster bootstrap replicates in every row.
At ±5 mV, the maximum absolute difference from the preceding 12 dB AFE result
was 0.0, and the maximum raw-prediction repeat error across ranges was 0.0.
The largest pooled-SNR deviation from 12 dB was 4.63 × 10⁻⁷ dB.

| ADC half-range (mV) | LSB (µV) | Mean AUROC interaction (pp) | Mean change vs ±5 mV (pp) | Paired-change intervals excluding zero | Paired-change intervals not contained in ±0.853 pp | Maximum clipping fraction |
|---:|---:|---:|---:|---:|---:|---:|
| 0.625 | 4.883 | −0.002 | −0.058 | 5/45 | 0/45 | 1.273% |
| 1 | 7.813 | +0.004 | −0.052 | 1/45 | 0/45 | 0.351% |
| 1.25 | 9.766 | +0.007 | −0.049 | 1/45 | 0/45 | 0.137% |
| 2 | 15.625 | +0.015 | −0.041 | 1/45 | 0/45 | 0.009% |
| 2.5 | 19.531 | −0.010 | −0.065 | 1/45 | 0/45 | 0.002% |
| 5 | 39.063 | +0.056 | +0.000 | 0/45 | 0/45 | 0% |
| 10 | 78.125 | +0.138 | +0.082 | 0/45 | 0/45 | 0% |
| 20 | 156.25 | +0.782 | +0.726 | 36/45 | 43/45 | 0% |
| 40 | 312.5 | +1.021 | +0.966 | 39/45 | 43/45 | 0% |

All 270 paired-change intervals for ±0.625 through ±10 mV were
contained within the approximate ±0.853 pp margin. At ±20 and ±40 mV, 43 of 45
intervals at each setting were not contained within the margin. No samples
clipped at either of those wider ranges, so clipping does not explain the
larger shifts. Overall, 84 of 360 nonreference paired-change intervals
excluded zero without multiplicity adjustment. These pointwise intervals are
not a formal equivalence test.

The experiment is conditional on one PTB-XL fold, lead II, three fixed model
seeds, and five permutations of windows from the same three NSTDB recordings.
It does not estimate recording-session variation or hardware performance.
See the [aggregate results](../../analysis/recorded_noise_afe_adc_range_interaction.json)
and [figure](../../figures/recorded_noise_afe_adc_range_interaction.png)
([PDF](../../figures/recorded_noise_afe_adc_range_interaction.pdf)).
