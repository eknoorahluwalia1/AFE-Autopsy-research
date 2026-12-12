# CMRR × electrode mismatch × ADC interaction

- Run date: 2026-12-11
- Status: complete
- Data: PTB-XL 1.0.3, official fold 10
- Scope: simulated AFE effects on one test fold; no physical circuit or clinical validation

## Question and protocol

The question was whether changing from a 16-bit to an 8-bit ADC has a different
effect under a severe simulated CMRR and electrode-mismatch condition than under
a reference condition. The primary contrast was predeclared as:

`(AUROC_8 - AUROC_16) at 60 dB CMRR and Zb = 100 kΩ`

`minus (AUROC_8 - AUROC_16) at 120 dB CMRR and Zb = 1 kΩ`.

Za was fixed at 1 kΩ. The grid used CMRR values of 60, 80, 100, and 120 dB;
Zb values of 1, 10, and 100 kΩ; and ADC resolutions of 6, 8, and 16 bits. The
common-mode input was 100 mV at 60 Hz. The simulated ADC full-scale range was
±5 mV, with a 500 Hz sampling rate. The sweep evaluated 2,158 labeled fold-10
records, containing 1,877 distinct patient clusters.

I trained a new clean 500 Hz 1D ResNet for each model seed, using the existing
fold separation: train on folds 1–8, select on fold 9, and report metrics on
fold 10. Training was limited to 20 epochs with batch size 32 and patience 5.
The selected epochs were 18, 14, and 14 for seeds 0, 1, and 2. Model-seed
results are shown separately because all seeds use the same fold-10 records.

The patient-cluster percentile bootstrap paired each condition on the same
patients, kept every record belonging to each sampled patient, and used 4,000
replicates per model seed. The 8-vs-16-bit contrast was primary. The 6-vs-16-bit
contrast and the 36-cell grid were exploratory, with no multiplicity adjustment.

## Baseline results

| Seed | Selected epoch | Best validation macro AUROC | Fold-10 macro AUROC | Fold-10 macro F1 |
|---:|---:|---:|---:|---:|
| 0 | 18 | 0.86601 | 0.85375 | 0.63327 |
| 1 | 14 | 0.86857 | 0.85364 | 0.62893 |
| 2 | 14 | 0.86301 | 0.85267 | 0.62963 |

The mean fold-10 macro AUROC was 0.85336 (SD 0.00049 across model seeds), and
the mean macro F1 was 0.63061 (SD 0.00190 across model seeds). These standard
deviations describe variation across the three training seeds, not uncertainty
across independent patient samples.

## Results

| Seed | Primary 8-vs-16 difference-in-differences, pp (95% CI) | Exploratory 6-vs-16 difference-in-differences, pp (95% CI) |
|---:|---:|---:|
| 0 | +0.052 (-0.114, +0.215) | +4.133 (+3.248, +5.007) |
| 1 | +0.099 (-0.062, +0.261) | +4.473 (+3.621, +5.361) |
| 2 | -0.050 (-0.204, +0.103) | +2.711 (+1.915, +3.503) |

All three primary confidence intervals include zero. This run does not show that
the 8-bit versus 16-bit AUROC gap changes under the severe simulated condition.
It does not establish that 8-bit conversion has no effect; it says the
predeclared interaction was not detected in this one fold and these three
trained models.

All three exploratory 6-vs-16-bit difference-in-differences are positive and
their intervals exclude zero. The 6-bit penalty was larger at the reference
condition than at the severe condition. This is secondary evidence only, with
no multiplicity correction, and may reflect a floor effect after the larger
analog impairment at the severe condition.

At 16 bits, the severe condition's macro AUROC was 4.98, 12.05, and 5.96
percentage points below the reference condition for seeds 0, 1, and 2. These
raw differences are descriptive here; this analysis did not calculate separate
confidence intervals for them. The primary interaction asks a narrower
question and remains near zero across the three seeds.

The three seeds share the same test patients and are not independent
replications. The results apply to simulated corruption of PTB-XL fold 10. They
do not validate a physical AFE, board power or area, a complete bill of
materials, another site, or clinical performance.

## Reproduction

Environment: Python 3.11.9, PyTorch 2.11.0+cpu, NumPy 2.4.2, four PyTorch CPU
threads. The run used `--device cpu`. The code branch was at commit
`2ee0342cd41555950759b2e47c5dbaec645a9602` before the result documentation and
figure were added.

```powershell
python -u train_baseline.py baseline_clean.yaml `
  --data-dir data/raw/ptbxl/ptb-xl-1.0.3 `
  --data-cache outputs/ptbxl-cache-500hz `
  --output-dir outputs/cmrr_adc_baseline

python -u run.py sweep_cmrr_adc_interaction_100mv.yaml `
  --baseline-dir outputs/cmrr_adc_baseline `
  --data-dir data/raw/ptbxl/ptb-xl-1.0.3 `
  --output-dir outputs/cmrr_adc_interaction_100mv `
  --device cpu `
  --data-cache outputs/ptbxl-cache-500hz

python -u -m analysis.compare_cmrr_adc_interaction `
  --sweep-root outputs/cmrr_adc_interaction_100mv `
  --output results/cmrr_adc_interaction_100mv/summary.json `
  --replicates 4000

python figures/gen_fig_cmrr_adc_interaction.py `
  --summary results/cmrr_adc_interaction_100mv/summary.json `
  --output-prefix figures/ptbxl_cmrr_adc_interaction_100mv
```

The sweep saved 36 conditions and 111 per-seed prediction files. The large
training checkpoints and prediction cache remain in the local ignored
`outputs/` directory; they are not included in the repository.

SHA-256 provenance:

| Artifact | SHA-256 |
|---|---|
| `baseline_clean.yaml` | `A7F5FEB810D1FD1E40F6AE29AE09F82E1D09EA5F9B6D8FF56BB1F9BD96292DA6` |
| `sweep_cmrr_adc_interaction_100mv.yaml` | `7F308B64E5991C97D050E8D55A0F3C1D3F76F911A9BA2408C12722C43BA819A3` |
| seed 0 `best.pt` | `FE8F134DC9109B856865E22B0B21320AB3E46292F12E76E3C8478F1E5D9E4207` |
| seed 1 `best.pt` | `16147A68E9CCBEFE00C12496E0E72A47813A147D9F1C36E28BEF843B29C740D1` |
| seed 2 `best.pt` | `1B21F72CE0093B842A494FC7D3A5BFC936597540B4BB91D1D3E6E8702FA00BF2` |

## Artifacts

- Full grid: `outputs/cmrr_adc_interaction_100mv/summary.json` (local, ignored).
- Bootstrap summary: `results/cmrr_adc_interaction_100mv/summary.json`.
- Figure: `figures/ptbxl_cmrr_adc_interaction_100mv.png` and `.pdf`.
- Configuration: `sweep_cmrr_adc_interaction_100mv.yaml`.
