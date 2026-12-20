# Independent ADC-input noise realizations

## Run

The NRP job `afe-noise-realizations-20261215` ran on `k8s-haosu-07.sdsc.optiputer.net` from
2026-12-16T05:46:45Z to 2026-12-16T08:00:03Z (UTC). It used commit
`aa6ffcea5561ca9cf9e93eef24c7d85a81b4c698` and the pinned image and resources in
the [job manifest](../../infra/nrp/recorded-noise-analog-noise-realizations-job.yaml).
The transferred aggregate SHA-256 was `83f0ad4938dfa73059e5fcdf036d42754736b0c8019546920e7915e9c3097b11`. Per-record predictions
remain on the research PVC and are not committed.

The [locked protocol](2026-12-15-recorded-noise-analog-noise-realizations-protocol.md)
used five independent Gaussian fields at 64 µV RMS. Each field was shared across
the three fixed ResNet seeds, three NSTDB sources and five assignments. The
primary contrast is the 64 µV minus zero-noise change in the recorded-noise-by-AFE
interaction. Each of 225 paired contrasts used 5,000 patient-cluster draws.
The 45 point estimates were equally weighted within each field.

## Results

| Gaussian seed | Empirical RMS (µV) | Mean AUROC change (pp) | Point range (pp) | Patient intervals excluding zero |
|---:|---:|---:|---:|---:|
| 20261215 | 64.0322 | +0.0433 | −0.244 to +0.480 | 7/45 |
| 20261216 | 63.9959 | −0.0022 | −0.230 to +0.338 | 5/45 |
| 20261217 | 63.9837 | +0.0223 | −0.252 to +0.472 | 8/45 |
| 20261218 | 64.0206 | +0.0694 | −0.187 to +0.451 | 6/45 |
| 20261219 | 64.0079 | +0.0202 | −0.258 to +0.393 | 6/45 |

Across fields the mean was +0.0306 pp (95% field t interval −0.0029 to +0.0641); the sample SD was
0.0270 pp (df=4). 32/225 conditional AUROC
intervals and 26/225 secondary macro-F1 intervals excluded zero. 0/225
AUROC intervals had endpoints outside the approximate ±0.853 pp margin.
These patient intervals are pointwise and unadjusted. The field interval
describes variation across five simulated fields, not patient uncertainty.

The maximum sampled field correlation magnitude was 0.00548. The maximum
raw-prediction repeat error was 3.58e-07,
the maximum pooled-SNR deviation was 4.63e-07 dB,
and maximum clean/recorded-noise ADC clipping fractions were
0 and
0. Assignment hashes matched
the reference. The three checkpoint and six NSTDB file hashes were checked
against the reference on the research volume.

The five assignments reuse the same three NSTDB recordings. The fields model
white Gaussian input noise, not measured component noise. Neither interval
establishes equivalence or clinical or hardware performance.

## Reproduce and inspect

The [aggregate](../../analysis/recorded_noise_afe_analog_noise_realizations.json) contains the field hashes, all paired results and
intervals. The [figure](../../figures/recorded_noise_analog_noise_realizations.pdf)
shows field means and the range of conditional patient intervals.
The cluster command and required input paths are in the job manifest. To check
the archived result without rerunning inference:

```powershell
python -m analysis.audit_recorded_noise_analog_noise_realizations `
  --results analysis/recorded_noise_afe_analog_noise_realizations.json `
  --reference analysis/recorded_noise_afe_adc_interaction.json
python -m analysis.plot_recorded_noise_analog_noise_realizations `
  --results analysis/recorded_noise_afe_analog_noise_realizations.json `
  --output-stem figures/recorded_noise_analog_noise_realizations
```
