# Recorded-noise × 8-bit ADC interaction

## Question and protocol

Does ideal 8-bit quantization change the effect of recorded NSTDB noise on the
fixed PTB-XL classifier? This follow-up uses the 500 Hz lead-II ResNet models
and official fold 10 (2,158 records from 1,877 patients). It tests baseline
wander (`bw`), electrode motion (`em`), and muscle artifact (`ma`) at a pooled
12 dB SNR.

The quantizer is the repository's ideal 8-bit mid-tread ADC over ±5 mV. Its
input-referred step is 39.0625 µV. No test samples clipped. Four paired
conditions are compared for each record: clean, clean plus ADC, noise only, and
noise plus ADC. The primary contrast is
`(noise + ADC − noise only) − (clean + ADC − clean)`, reported in macro-AUROC
percentage points. Macro-F1 is secondary.

The analysis reuses the completed recorded-noise run's five saved window
assignments and per-record clean/noise predictions. It checks the NSTDB file
hashes, assignment hashes, achieved SNR, record IDs, patient IDs, and labels
before comparing the newly generated ADC predictions. There are five
assignments × three sources × three model seeds = 45 contrasts, each with 5,000
paired patient-cluster bootstrap draws.
The three-source 6/12/18 dB baseline run that supplies these predictions is
tracked in [PR #24](https://github.com/eknoorahluwalia1/AFE-Autopsy-research/pull/24).

The first aggregate serialization repeated fractional CI endpoints because a
Python list was multiplied by 100. The point estimates and predictions were
unchanged. The final aggregate below comes from a CPU-only bootstrap rerun over
the saved predictions with the percentage-point conversion fixed. The
bootstrap seed policy and draws were unchanged.

## Results

Across all 45 point estimates, the interaction ranged from −0.071 to +0.199
macro-AUROC points. Forty-three of 45 patient-cluster 95% intervals included
zero. The two that excluded zero were both for muscle artifact and model seed
2, across two of the five window assignments. No multiplicity adjustment was
made, so these two nominal intervals are exploratory. All 45 macro-F1
intervals included zero. The largest achieved-SNR deviation from 12 dB was
less than 0.000001 dB.

| Noise | Model seed | Mean point estimate across assignments (range), pp | Patient intervals excluding zero |
|---|---:|---:|---:|
| `bw` | 0 | −0.004 (−0.038 to +0.039) | 0/5 |
| `bw` | 1 | −0.026 (−0.050 to −0.002) | 0/5 |
| `bw` | 2 | +0.023 (−0.071 to +0.176) | 0/5 |
| `em` | 0 | +0.056 (+0.025 to +0.091) | 0/5 |
| `em` | 1 | +0.053 (+0.007 to +0.113) | 0/5 |
| `em` | 2 | +0.032 (−0.007 to +0.179) | 0/5 |
| `ma` | 0 | +0.013 (−0.025 to +0.088) | 0/5 |
| `ma` | 1 | +0.039 (+0.003 to +0.121) | 0/5 |
| `ma` | 2 | +0.120 (+0.003 to +0.199) | 2/5 |

The interaction estimates are small at this operating point, and their
directions vary by noise source and model seed. This run does not show a large,
consistent ADC interaction at 12 dB. It does not test other SNRs, ADC ranges,
filters, classifier families, or patient cohorts.

Patient intervals are conditional on a particular assignment and model seed.
The five assignments permute the same NSTDB windows, and the three model seeds
share the same patients. They are not independent recording sessions or test
cohorts. Assignment ranges in the table are descriptive, not inferential.

## Artifacts

- Aggregate JSON: [`analysis/recorded_noise_adc_interaction.json`](../../analysis/recorded_noise_adc_interaction.json)
- Figure: [`figures/recorded_noise_adc_interaction.png`](../../figures/recorded_noise_adc_interaction.png)
- Analysis: [`analysis/recorded_noise_adc_interaction.py`](../../analysis/recorded_noise_adc_interaction.py)
- NRP jobs: [`infra/nrp/recorded-noise-adc-interaction-job.yaml`](../../infra/nrp/recorded-noise-adc-interaction-job.yaml) and [`infra/nrp/recorded-noise-adc-interaction-bootstrap-job.yaml`](../../infra/nrp/recorded-noise-adc-interaction-bootstrap-job.yaml)

Per-record predictions remain on the research PVC. The main NRP job requires
the five completed recorded-noise runs at
`outputs/recorded_noise_robustness_20261210/assignment_<seed>` and writes its
ADC predictions under `outputs/recorded_noise_adc_interaction_20261210/`.
The bootstrap-only job uses `--reuse-predictions` to recompute intervals
without rerunning classifier inference.

## Reproduce locally

With PTB-XL, NSTDB, the clean checkpoints, and the five recorded-noise run
directories in place:

```powershell
python -m analysis.recorded_noise_adc_interaction `
  --ptbxl data/raw/ptbxl/ptb-xl-1.0.3 `
  --nstdb data/raw/nstdb `
  --baseline-dir outputs/baseline_clean `
  --data-cache outputs/ptbxl_cache `
  --noise-results-root outputs/recorded_noise_robustness_20261210 `
  --predictions-dir outputs/recorded_noise_adc_interaction_20261210/predictions `
  --output analysis/recorded_noise_adc_interaction.json `
  --assignment-seeds 20261209 20261210 20261211 20261212 20261213 `
  --sources bw em ma --replicates 5000 --bootstrap-seed 20261216 --device cuda
```

To recompute only the intervals from those saved ADC prediction archives, add
`--reuse-predictions` and keep the same `--predictions-dir`.
