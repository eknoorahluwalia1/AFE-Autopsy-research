# 2026-12-10 Ningbo recorded-noise by ADC interaction

This run repeats the PTB-XL recorded-noise and 8-bit ADC interaction on an
independent hospital cohort. The question was whether adding an 8-bit ADC
changes the classifier's response to recorded noise compared with the same
ADC applied to clean ECGs.

## Method

The cohort came from PhysioNet ECG Arrhythmia v1.0.0, Ningbo First Hospital.
The downloader verified all 69,810 source files against the published
SHA-256 manifest. The evaluator read 34,905 headers and included 16,787
10-second, 500 Hz lead-II records with at least one mapped diagnosis. Each
included patient contributed one record. It excluded 18,118 records without a
mapped label and no records for non-finite lead-II signals. The mapped positive
counts were NORM 4,542, MI 165, STTC 10,299, CD 3,271, and HYP 748. The
dataset-specific SNOMED codes and all cohort counts are in the results JSON.

The experiment used the existing clean-trained PTB-XL checkpoints for seeds 0,
1, and 2. Their SHA-256 hashes match the earlier
[Ningbo external evaluation](../../results/ningbo-external-validation/summary.json).
The models were not retrained or calibrated on Ningbo. The same three MIT-BIH
NSTDB recordings (`bw`, `em`, and `ma`) used for the PTB-XL comparison were
resampled to 500 Hz and matched to 12 dB pooled SNR. Each of the five assignment
seeds (20261209 through 20261213) reused the same window indices across the
three sources.

The ADC was an ideal 8-bit mid-tread quantizer with a ±5 mV input half-range
and a 39.0625 µV LSB. For each model, the four paired conditions were clean,
clean plus ADC, recorded noise, and recorded noise plus ADC. The primary
contrast was `(noise plus ADC - noise only) - (clean plus ADC - clean)`, in
macro-AUROC percentage points. Each source, assignment, and model combination
used 5,000 paired patient-cluster bootstrap draws, for 45 contrasts total. All
four conditions used the same patient resample within a contrast.

## Results

All 45 contrasts completed with 5,000 valid bootstrap replicates. The achieved
pooled SNRs ranged from 11.99999958 to 12.00000026 dB. The checkpoint and NSTDB
hashes, assignment hashes, per-contrast metrics, intervals, and evaluator hash
are in [the results JSON](../../results/ningbo-recorded-noise-adc-interaction/summary.json).
The maximum noisy-condition clipping fraction was 0.0019% of samples.

| NSTDB source | Clean macro-AUROC | Noise only | Noise + ADC | ADC effect with noise (pp) | ADC interaction (pp) | Patient intervals excluding zero |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline wander (`bw`) | 0.8515 | 0.8510 | 0.8501 | -0.090 | -0.070 | 8/15, all negative |
| Electrode motion (`em`) | 0.8515 | 0.8439 | 0.8434 | -0.049 | -0.030 | 2/15, all negative |
| Muscle artifact (`ma`) | 0.8515 | 0.8488 | 0.8477 | -0.107 | -0.088 | 7/15, all negative |

The ADC effect on clean inputs averaged -0.019 percentage points. Interaction
point estimates across the 15 assignment-by-seed rows for each source ranged
from -0.124 to +0.008 percentage points for baseline wander, -0.098 to +0.040
for electrode motion, and -0.216 to -0.022 for muscle artifact. Seventeen of the
45 patient-bootstrap intervals excluded zero, all in the negative direction.
The other 28 included zero. Every interval stayed inside the 0.852-point 1%
relative macro-AUROC margin based on the Ningbo clean score. Only one of 45 macro-F1
interaction intervals excluded zero.

The interaction estimates are more negative on Ningbo than in the
[PTB-XL run](https://github.com/eknoorahluwalia1/AFE-Autopsy-research/pull/27),
where 43 of 45 AUROC intervals included zero and the two remaining intervals
were positive. The size is small on both cohorts: the largest absolute Ningbo
point estimate was 0.216 percentage points, and the largest absolute interval
endpoint was 0.317 percentage points. This suggests that the interaction can shift by
cohort, while remaining below the project's 1% relative macro-AUROC margin in this
tested setup. The largest Ningbo noise-only drop was for electrode motion
(0.763 percentage points); its mean additional ADC effect under that noise was
0.049 percentage points.

The 15 rows per source are not 15 independent replications. Patient intervals
are conditional on one assignment and one frozen model seed, and the five
assignments reuse the same NSTDB recordings. The result also uses a conservative
diagnosis mapping and fixed PTB-XL models on one external hospital cohort. It
does not establish a universal noise-ADC interaction or performance for models
trained on other hospitals.

## Reproduce

The NRP run used
[`infra/nrp/ningbo-recorded-noise-adc-interaction-job.yaml`](../../infra/nrp/ningbo-recorded-noise-adc-interaction-job.yaml)
and the committed evaluator. Job `afe-ningbo-recorded-noise-adc-interaction`
completed in 89 minutes. It kept per-record predictions on the PVC and
copied only the aggregate results JSON into the repository. To rerun in the NRP
project checkout after installing `infra/nrp/requirements.txt`:

```bash
python -u data/download_ningbo.py /tmp/ningbo/records
python -u analysis/evaluate_ningbo_recorded_noise_adc_interaction.py \
  --ningbo /tmp/ningbo/records \
  --nstdb /data/recorded-noise-classifier/nstdb \
  --baseline-dir outputs/baseline_clean \
  --predictions-dir outputs/ningbo_recorded_noise_adc_interaction/predictions \
  --output outputs/ningbo_recorded_noise_adc_interaction/results.json \
  --assignment-seeds 20261209 20261210 20261211 20261212 20261213 \
  --sources bw em ma --replicates 5000 --bootstrap-seed 20261217 \
  --device cuda --batch-size 64
```
