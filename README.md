# AFE Autopsy

AFE Autopsy is a simulation study of how wearable ECG hardware imperfections affect
ECG diagnostic classification. We pass public PTB-XL recordings through a modeled
analog front end (AFE), then compare classifier performance against a clean-signal
baseline. The main goal is to find which hardware limitations matter most and how
little hardware is needed to stay close to clean-signal performance.

The project has a reproducible clean-data baseline, fixed-model AFE sweeps, and a
training-recovery runner. They use lead II, the 500 Hz PTB-XL records, and PTB-XL's
official patient-level folds. The target is multi-label classification into the five
diagnostic superclasses NORM, MI, STTC, CD, and HYP. These are diagnostic categories,
not an arrhythmia-only label set. The fold assignments are from the
[PTB-XL dataset paper](https://doi.org/10.1038/s41597-020-0495-6) and keep a patient's
records together across splits.

## Get the data

Install the Python dependencies and a PyTorch build that matches your machine. For
the AMD MI300X, install the ROCm build of PyTorch as described by the official
PyTorch instructions.

```powershell
pip install -r requirements.txt
python data/download.py ptbxl
```

This downloads PTB-XL to `data/raw/ptbxl`. Cite PTB-XL and PhysioNet as their pages
instruct. Data files are ignored by Git.

## Train the clean baseline

```powershell
python train_baseline.py
```

The command reads `baseline_clean.yaml`, trains one small 1D ResNet per configured
seed, uses folds 1-8 for training and fold 9 for validation, then evaluates the
selected checkpoint on fold 10. It reports macro AUROC, macro F1, and per-class
AUROC. Checkpoints, per-seed histories, and a seed summary go under
`outputs/baseline_clean/` and are not committed.

The defaults are a starting point for the first baseline. The initial clean baseline
and high-pass recovery results are recorded in
[`notes/runs/2026-12-06-training-recovery.md`](notes/runs/2026-12-06-training-recovery.md).

## Evaluate the fixed model on corrupted signals

After training the clean baseline, the runner applies each AFE condition to the
official fold-10 test records and evaluates the matching clean-trained checkpoint.
It does not retrain the model. The existing sweep configs cover high-pass cutoff,
CMRR with electrode mismatch, and ADC resolution:

~~~powershell
python run.py sweep_highpass.yaml
python run.py sweep_cmrr_mismatch_100mv.yaml
python run.py sweep_adc_bits.yaml
~~~

Results go to a folder named for the sweep under outputs. The summary.json and
results.csv files include clean and corrupted metrics for each model seed, per-class
AUROC, and the drop from clean performance in percentage points. A positive drop
means the corrupted signal scored worse. The runner uses a repeatable, different AFE
noise seed for each record, then evaluates the same corrupted records for every model
seed. It also refers the ADC output back to the ECG input scale used during training.

The sweep must keep analog_fs and fs_out at the clean model's sampling rate.
PTB-XL provides matched 100 Hz and 500 Hz records, so each rate needs its own
clean-trained baseline. The loader selects `filename_lr` for 100 Hz and
`filename_hr` for 500 Hz. Use `--baseline-dir`, `--data-dir`, or `--output-dir`
to override the default paths. `run.py` can read the prepared signal cache with
`--data-cache`.
It writes completed conditions to `progress.json`, so rerunning the same command
with the same output directory resumes between conditions.

The 1 mV CMRR and mismatch config is preserved as a pilot. The classifier result
uses 100 mV common-mode mains to match the signal-level CMRR check. See the
[H1 run note](notes/runs/2026-12-10-cmrr-mismatch-classifier.md) for the method,
paired intervals, and limits.

## Train on corrupted signals and measure recovery

This experiment trains a fresh model for each AFE condition. For each condition,
it applies a deterministic corruption to folds 1-8, 9, and 10, trains on folds 1-8,
selects the checkpoint using validation macro AUROC on fold 9, and evaluates on fold
10. The clean-trained model and the retrained model see the exact same corrupted
fold-10 signals, so the comparison shows how much training on that AFE condition
recovers.

```powershell
python train_recovery.py sweep_highpass.yaml
```

Any existing sweep config can be used. The runner needs the clean-baseline
checkpoints for the configured seeds and uses the same lead, sample rate, model,
training settings, and official folds as the clean baseline. AFE output is referred
to the input signal scale, matching the fixed-model evaluation. Results, per-seed
checkpoints and histories go under `outputs/<sweep>_retrained/`; use --baseline-dir,
--data-dir, --output-dir, or --device to override defaults. This is a separate
training workload for every sweep condition and can take much longer than `run.py`.

The 1 Hz high-pass condition also has a paired patient-cluster interval for the
retrained model versus the fixed clean-trained model. That follow-up regenerated
predictions from the saved checkpoints and cached signals without retraining. On
official fold 10, the retrained model had a higher macro AUROC for all three seeds;
the 95% intervals were entirely above zero. The intervals share the same patients,
so the seeds are not independent test sets. See the
[`patient-cluster run note`](notes/runs/2026-12-10-recovery-patient-bootstrap.md)
and [aggregate JSON](analysis/patient_bootstrap_recovery.json).

## Train the DSP-only baseline

The Pan-Tompkins-style baseline uses QRS detections to build beat-aligned morphology,
RR-interval, approximate QRS-width, and ST/T amplitude features. A one-vs-rest logistic classifier
is selected by validation-fold macro AUROC. Feature extraction and model fitting use
only folds 1-8 for training, fold 9 for model selection, and fold 10 for the final
metrics. The detector is an offline research implementation, not a clinical device.

```powershell
python train_dsp_baseline.py dsp_baseline.yaml
```

The feature cache is checkpointed every 128 records so an interrupted CPU run can
resume. The output directory contains the selected model, fold-10 metrics, and
record-level probabilities. For NRP, `infra/nrp/dsp-baseline-job.yaml` runs the same
command on CPU and reads the existing PTB-XL signal cache; it does not request a GPU.

The detector follows the band-pass, derivative, squaring, and moving-window
integration stages in Pan and Tompkins' original QRS algorithm, with an offline
zero-phase filter and adaptive thresholds. Thresholding and peak localization are
simplified for this offline baseline, so this is not a full real-time implementation.
See the [original paper](https://doi.org/10.1109/TBME.1985.325532).

## Train a digital denoiser

The first H4 pilot uses the 1 Hz high-pass condition, which had the largest fixed-model
drop in the existing high-pass sweep. A small residual 1D convolutional model learns
to map paired filtered signals back to clean waveforms. It uses folds 1-8 for training
and selects its checkpoint by reconstruction MSE on fold 9. The denoiser never uses
diagnostic labels. On fold 10, each denoiser is evaluated through the clean-trained
ResNet with the matching seed, using clean, raw corrupted, and denoised signals.

```powershell
python train_denoiser.py digital_denoiser.yaml `
  --data-dir data/raw/ptbxl/ptb-xl-1.0.3 `
  --data-cache outputs/ptbxl_cache `
  --baseline-dir outputs/baseline_clean `
  --corrupted-cache-dir outputs/sweep_highpass_retrained/condition_004 `
  --output-dir outputs/digital_denoiser_hp1
```

The command reuses the resumable 1 Hz AFE cache generated by the recovery experiment.
If it is missing, prepare it on CPU first:

```powershell
python train_recovery.py sweep_highpass.yaml `
  --data-dir data/raw/ptbxl/ptb-xl-1.0.3 `
  --output-dir outputs/sweep_highpass_retrained `
  --device cpu --prepare-data-only
```

The NRP Job requires that prepared cache, pins an A10, and writes checkpoints under
`outputs/digital_denoiser_hp1/`. Its summary reports reconstruction error, macro
AUROC/F1, per-class AUROC, and the fraction of a positive clean-to-corrupted
macro-AUROC gap recovered. Recovering at least half is the pilot's predeclared signal
for H4.

### Patient-level uncertainty for H4

A paired follow-up bootstraps the 1,877 patients in fold 10 using the archived
clean, raw high-pass, and denoised predictions for each of the three fixed model
seeds. The mean seed-specific recovery fraction is 56.0%, but its 95% patient
interval is 32.8–74.7%, which includes the 50% pilot threshold. H4 remains
inconclusive under patient-level uncertainty.

| Mean across fixed seeds | Δ (95% patient-bootstrap CI), pp |
|---|---:|
| Clean − raw 1 Hz high-pass macro AUROC | +1.595 [1.111, 2.076] |
| Denoised − raw high-pass macro AUROC | +0.882 [0.438, 1.335] |
| Denoised − clean macro AUROC | −0.713 [−1.012, −0.410] |
| Denoised − halfway point macro AUROC | +0.084 [−0.209, +0.381] |
| Denoised − raw high-pass macro F1 | −0.382 [−1.061, +0.303] |
| Denoised − clean macro F1 | −2.345 [−2.959, −1.743] |

The denoiser improves macro AUROC over the raw high-pass signal for each seed.
However, the interval for recovery beyond half the clean-to-corrupted gap crosses
zero, and macro F1 stays below clean. The three seeds share the same patients;
these intervals are conditional on fold 10 and the trained models, not on new
test splits or training variation.

![Paired patient-bootstrap contrasts for the denoiser pilot](figures/denoiser_patient_ci.png)

Reproduce the follow-up after running the denoiser inference command above:

```powershell
python -m analysis.denoiser_patient_bootstrap `
  --predictions-csv outputs/digital_denoiser_hp1/test_predictions.csv `
  --metadata-csv data/raw/ptbxl/ptb-xl-1.0.3/ptbxl_database.csv `
  --replicates 10000 --seed 20261210 `
  --output analysis/denoiser_patient_bootstrap.json
python figures/gen_fig_denoiser_patient_ci.py
```

The run details and the full per-seed intervals are in the
[H4 patient-bootstrap note](notes/runs/2026-12-10-denoiser-patient-bootstrap.md)
and [aggregate JSON](analysis/denoiser_patient_bootstrap.json).

## Compare the fold-10 baselines

The first comparison figure uses the recorded PTB-XL fold-10 results for the clean
ResNet, DSP logistic baseline, 1 Hz high-pass input, and high-pass input after the
digital denoiser. It plots macro AUROC and macro F1, plus per-class AUROC. For the
three-seed ResNet conditions, error bars show seed standard deviation. DSP has one
deterministic run, so it has no error bar.

```powershell
python analysis/plot_baseline_comparison.py
```

The metrics are stored in `analysis/baseline_comparison_metrics.json`, with source
run notes listed in that file. The figure is descriptive: all neural conditions
use the same official test fold and lead, so seed spread is not patient- or
split-level uncertainty. The denoiser's macro AUROC recovers part of the high-pass
drop, but its macro F1 is slightly below the raw high-pass result. The final
sample-rate-wide hardware-cost figure still needs matching models at other sample
rates and component-specific cost data.

## High-pass cutoff sensitivity (H2)

The fixed clean-trained models show increasing mean macro-AUROC loss from 0.5 to 1.0 Hz on official fold 10, but the class pattern does not support H2 as written. MI was less affected than the other classes at those cutoffs. STTC's own loss was above zero at 0.67 and 1.0 Hz, but its loss was not shown to be larger than the other classes' loss.

| Cutoff | Macro loss [95% patient CI] | MI minus other-class mean | STTC minus other-class mean |
| ---: | ---: | ---: | ---: |
| 0.05 Hz | -0.05 [-0.12, +0.02] pp | -0.05 [-0.19, +0.09] pp | -0.06 [-0.19, +0.08] pp |
| 0.5 Hz | +0.41 [+0.11, +0.71] pp | -0.93 [-1.47, -0.39] pp | -0.02 [-0.59, +0.54] pp |
| 0.67 Hz | +0.76 [+0.39, +1.12] pp | -1.16 [-1.82, -0.53] pp | +0.07 [-0.62, +0.75] pp |
| 1.0 Hz | +1.59 [+1.11, +2.08] pp | -1.64 [-2.47, -0.80] pp | +0.32 [-0.61, +1.25] pp |

Drops are clean minus filtered AUROC; positive values mean a loss. Class contrasts are that class's drop minus the mean drop of the other four classes, so a positive contrast means greater loss for that class. Intervals use 10,000 paired patient-cluster bootstrap resamples of the 2,158 official fold-10 records from 1,877 patients. Estimates average three fixed model seeds. The seeds share the same patients, and class contrasts are exploratory without multiplicity adjustment.

![Per-class fold-10 AUROC loss by high-pass cutoff](figures/highpass_patient_ci.png)

See the [run note](notes/runs/2026-12-10-highpass-patient-bootstrap.md), [aggregate JSON](analysis/highpass_patient_bootstrap.json), and [PDF figure](figures/highpass_patient_ci.pdf). The result is conditional on this fold, lead, cohort, and these fixed checkpoints. It evaluates a simulated filter and does not establish hardware or clinical performance.

## ADC bit-depth and cost sensitivity

The ADC sweep evaluates the fixed clean-trained model with 6, 8, 10, 12, and 16-bit
quantizers. This does not retrain the classifier for each setting. The NRP run uses
the cached PTB-XL signals and an NVIDIA A10. The AFE simulation runs on CPU, then the
fixed model evaluates the corrupted signals on CUDA:

```powershell
python run.py sweep_adc_bits.yaml `
  --data-dir data/raw/ptbxl/ptb-xl-1.0.3 `
  --data-cache outputs/ptbxl_cache `
  --baseline-dir outputs/baseline_clean `
  --output-dir outputs/sweep_adc_bits `
  --device cuda
```

The completed 500 Hz run is archived in `results/adc_bit_depth_sweep/`. Generate
its metrics and figure from a clean checkout with:

```powershell
python analysis/plot_adc_bit_depth_cost.py
```

For a new run, pass its summary path with `--summary outputs/sweep_adc_bits/summary.json`.
The analysis checks that the per-seed metrics reproduce the saved summary and that
all settings use the same fold-10 record IDs. It reports two single-channel cost
proxies: exact ADC bit rate (`bits × sample rate`) and a relative conversion-energy
index normalized to 16 bits at 500 Hz. The energy index assumes energy per conversion
doubles with each added bit and scales linearly with sample rate. It is not measured
power and excludes the analog front end, digital processing, area, and component
prices. The plot marks a relative 1% AUROC margin as 99% of the matching clean
baseline.

The matched 100 Hz sweep uses a separately trained three-seed baseline and the
same ADC bit depths:

```powershell
python train_baseline.py baseline_clean_100hz.yaml `
  --data-dir data/raw/ptbxl/ptb-xl-1.0.3 `
  --data-cache outputs/ptbxl_cache_100hz `
  --output-dir outputs/baseline_clean_100hz

python run.py sweep_adc_bits_100hz.yaml `
  --data-dir data/raw/ptbxl/ptb-xl-1.0.3 `
  --data-cache outputs/ptbxl_cache_100hz `
  --baseline-dir outputs/baseline_clean_100hz `
  --output-dir outputs/sweep_adc_bits_100hz `
  --device cuda
```

Once both summaries are present, combine them for the cross-rate cost frontier:

```powershell
python analysis/plot_adc_bit_depth_cost.py `
  --summary results/adc_bit_depth_sweep/summary.json `
  --summary results/adc_bit_depth_sweep_100hz/summary.json
```

The analysis checks that both rates use the same fold-10 record IDs and model
seeds before combining them. The combined metrics and figure are saved in
`analysis/adc_bit_depth_cost_metrics_sample_rates.json` and
`figures/sample_rate_adc_cost/`.

Both runs use PTB-XL 1.0.3, lead II, official fold 10 (2,158 matching records), and
model seeds 0, 1, and 2. The clean model is trained separately at each sample rate.
Its mean macro AUROC is 0.851817 ± 0.001028 at 100 Hz and 0.853260 ± 0.000741 at
500 Hz. Mean macro F1 is 0.623630 ± 0.002374 and 0.630852 ± 0.005139, respectively.
The 100 Hz jobs ran on an NVIDIA L40; the 500 Hz run used an NVIDIA A10.

In the original 6/8/10/12/16-bit sweep, eight bits was the lowest tested
resolution within 1% of the clean mean macro AUROC at both sample rates. Six bits
fell below that gate. A follow-up 7-bit comparison is reported below.
The 100 Hz 6-bit scores also varied more across model seeds than the other
settings (macro AUROC SD 0.008559; macro F1 SD 0.047402).

| Sample rate | ADC bits | Macro AUROC (mean ± SD) | Macro F1 (mean ± SD) | Relative bit rate | Relative energy proxy | 99% AUROC gate |
|---:|---:|---:|---:|---:|---:|:---:|
| 100 Hz | 6 | 0.821933 ± 0.008559 | 0.496030 ± 0.047402 | 0.075 | 0.00019531 | No |
| 100 Hz | 8 | 0.850038 ± 0.001291 | 0.618971 ± 0.005074 | 0.100 | 0.00078125 | Yes |
| 100 Hz | 10 | 0.851679 ± 0.001030 | 0.622963 ± 0.003031 | 0.125 | 0.00312500 | Yes |
| 100 Hz | 12 | 0.851841 ± 0.001055 | 0.623457 ± 0.001752 | 0.150 | 0.01250000 | Yes |
| 100 Hz | 16 | 0.851817 ± 0.001032 | 0.623695 ± 0.002339 | 0.200 | 0.20000000 | Yes |
| 500 Hz | 6 | 0.805719 ± 0.004625 | 0.417916 ± 0.013748 | 0.375 | 0.00097656 | No |
| 500 Hz | 8 | 0.852245 ± 0.000128 | 0.627614 ± 0.006546 | 0.500 | 0.00390625 | Yes |
| 500 Hz | 10 | 0.853031 ± 0.000599 | 0.630439 ± 0.004327 | 0.625 | 0.01562500 | Yes |
| 500 Hz | 12 | 0.853260 ± 0.000766 | 0.630352 ± 0.004826 | 0.750 | 0.06250000 | Yes |
| 500 Hz | 16 | 0.853257 ± 0.000739 | 0.630759 ± 0.005156 | 1.000 | 1.00000000 | Yes |

At 8 bits, the 100 Hz operating point has one fifth the bit rate and one fifth the
energy proxy of the 500 Hz point. Its macro AUROC is 0.850038 versus 0.852245, and
its macro F1 is 0.618971 versus 0.627614. These are point estimates from one test
fold; the table's error bars are population SD across model seeds. Paired
patient-cluster confidence intervals are reported below. The energy curve is a
sensitivity proxy, not a measurement of ADC or system power.

### Patient-cluster uncertainty

The archived 500 Hz sweep contained aggregate metrics but no per-record
predictions. A separate NRP inference run regenerated those predictions using the
same fixed clean checkpoints. It reproduced all 15 archived per-seed 500 Hz
AUROCs exactly. The paired percentile bootstrap resampled the 1,877 patients in
fold 10 with 10,000 replicates per comparison, retaining all records for each
sampled patient. Each model seed is reported separately because all seeds use the
same patients.

| Contrast | Seed 0 Δ (95% CI), pp | Seed 1 Δ (95% CI), pp | Seed 2 Δ (95% CI), pp | Within the relative 1% margin? |
|---|---:|---:|---:|:---:|
| 100 Hz, 6-bit minus clean | -2.352 (-2.967, -1.737) | -2.348 (-2.909, -1.804) | -4.265 (-5.011, -3.549) | No |
| 100 Hz, 8-bit minus clean | -0.070 (-0.206, 0.065) | -0.097 (-0.202, 0.011) | -0.366 (-0.561, -0.170) | Yes |
| 500 Hz, 6-bit minus clean | -4.535 (-5.349, -3.746) | -5.344 (-6.193, -4.502) | -4.383 (-5.174, -3.595) | No |
| 500 Hz, 8-bit minus clean | -0.019 (-0.161, 0.124) | -0.067 (-0.214, 0.080) | -0.219 (-0.420, -0.024) | Yes |

The relative 1% margin is about ±0.85 AUROC percentage points for these clean
models. All six 8-bit intervals are inside that margin; all six 6-bit intervals
are outside it.

At 8 bits, the paired 500 Hz minus 100 Hz differences were +0.057 pp (-0.513,
0.620) for seed 0, +0.283 pp (-0.260, 0.822) for seed 1, and +0.322 pp (-0.250,
0.891) for seed 2. All three intervals include zero, so this fold does not resolve
a sample-rate difference. The full output is in
[`analysis/patient_bootstrap_adc_sample_rates.json`](analysis/patient_bootstrap_adc_sample_rates.json),
and the run details are in
[`notes/runs/2026-12-08-patient-cluster-bootstrap.md`](notes/runs/2026-12-08-patient-cluster-bootstrap.md).

### 7-bit follow-up

A follow-up evaluated a 7-bit quantizer with a 5 mV input-referred half-range
(unity gain, 78.125 µV step) on the same 2,158 fold-10 records at 100 Hz and
500 Hz. It used 10,000 paired patient-cluster bootstrap draws per seed and rate.
No samples or records clipped.

| Sample rate | Seed 0 Δ (95% CI), pp | Seed 1 Δ (95% CI), pp | Seed 2 Δ (95% CI), pp | All seeds within margin? |
|---:|---:|---:|---:|:---:|
| 100 Hz | -0.350 (-0.631, -0.062) | -0.434 (-0.679, -0.192) | -0.757 (-1.140, -0.373) | No |
| 500 Hz | -0.401 (-0.710, -0.092) | -0.807 (-1.145, -0.477) | -0.773 (-1.149, -0.389) | No |

The relative 1% margin is about ±0.85 pp. The 7-bit point estimates are inside
it, but one 100 Hz interval and two 500 Hz intervals cross its lower bound. None
confirms a loss beyond the margin. The result is inconclusive, so 8 bits remains
the lowest tested resolution with unanimous intervals inside the margin at both
rates. All paired cross-rate intervals include zero, so this run does not resolve
a rate effect. The three seeds share the same patients. The
[aggregate output](analysis/patient_bootstrap_adc_7bit.json)
and [run note](notes/runs/2026-12-10-adc-7bit-classifier.md) include the full
method and results. The job ran inference on CUDA; cluster access did not expose
the GPU model.

![ADC bit-depth performance and relative cost at 100 Hz and 500 Hz](figures/sample_rate_adc_cost/ptbxl_adc_bit_depth_cost_frontier.png)

### Component-level cost reference

The ADC cost curve above used a bit-depth energy proxy. This section adds a dated
component snapshot for one ECG front end, one separate instrumentation amplifier,
and three ADCs whose nominal resolutions match the existing 8-, 12-, and 16-bit
simulation settings. Prices are DigiKey US one-piece listings checked on
2026-12-10. They exclude shipping, tax, duties, and reel fees. The source data and
reproduction script are in
[analysis/component_cost_reference_points.json](analysis/component_cost_reference_points.json)
and [analysis/plot_component_cost_frontier.py](analysis/plot_component_cost_frontier.py).

| Function | Part | Datasheet reference | Typical power reference | Package body area | One-piece price |
|---|---|---|---:|---:|---:|
| ECG front end | [AD8232ACPZ-R7](https://www.analog.com/media/en/technical-documentation/data-sheets/ad8232.pdf) | 80 dB CMRR from DC to 60 Hz | 170 µA at 3 V, or 0.51 mW estimated | 16.0 mm² | [$5.49](https://www.digikey.com/en/products/detail/analog-devices-inc/AD8232ACPZ-R7/3758432) |
| Instrumentation amplifier | [INA333AIDGKT](https://www.ti.com/product/INA333) | At least 100 dB CMRR at gain ≥ 10 | 50 µA at 3 V, or 0.15 mW estimated | 14.7 mm² | [$6.82*](https://www.digikey.com/en/products/detail/texas-instruments/INA333AIDGKT/1888785) |
| 8-bit ADC | [ADS7830IPWR](https://www.ti.com/lit/ds/symlink/ads7830.pdf) | Up to 70 kSPS; up to 2.5 kSPS in standard I²C mode | 0.18 mW in standard I²C mode | 32.0 mm² | [$4.57](https://www.digikey.com/en/products/detail/texas-instruments/ADS7830IPWR/2254775) |
| 12-bit ADC | [ADS1015IDGST](https://www.ti.com/lit/ds/symlink/ads1015.pdf) | Up to 3.3 kSPS | 150 µA continuous mode, or 0.45 mW estimated at 3 V | 14.7 mm² | [$4.10](https://www.digikey.com/en/products/detail/texas-instruments/ADS1015IDGST/2174980) |
| 16-bit ADC | [ADS1115IDGST](https://www.ti.com/lit/ds/symlink/ads1115.pdf) | Up to 860 SPS | 150 µA continuous mode, or 0.45 mW estimated at 3 V | 14.7 mm² | [$7.06](https://www.digikey.com/en/products/detail/texas-instruments/ADS1115IDGST/2123284) |

The amplifier power estimates multiply the listed typical supply current by 3.0 V.
The ADS1015 and ADS1115 estimates use their continuous-conversion current times
3.0 V; single-shot operation can draw less average power. The ADS7830 value is a
datasheet figure for a different I²C operating mode. These power figures are
therefore not a like-for-like system comparison. Package area is the package body
only. It excludes PCB pads, spacing, filters, gain-setting resistors, references,
protection, electrodes, the processor, memory, and the battery. The AD8232 is an
ECG front end with integrated support circuitry; the INA333 is only an
instrumentation amplifier, so their chip prices do not represent equivalent
complete circuits. *DigiKey showed no INA333 stock at the time of lookup and listed
expected receipts on December 14 and 16, 2026.

The plot pairs the three ADC parts with the existing ideal-quantizer results at
100 Hz and 500 Hz. On this one-piece price snapshot, the 12-bit ADC is $0.47
cheaper than the 8-bit ADC and has a smaller package. The 16-bit ADC costs $2.96
more than the 12-bit part. The simulated mean macro-AUROC for all three tested
resolutions is within 1% of the matching clean mean at both rates. The 12-bit and
16-bit means are almost identical on this fold. This does not show that a real
ADC part reproduces those model results: the simulation does not include each
part's input noise, nonlinearity, reference error, actual output-rate settings, or
digital filter. The ADS1015 and ADS1115 data rates also do not exactly match both
model input rates, so a real build would need a part-specific acquisition and
filtering plan.

The plotted error bars show standard deviation across the three model seeds, not
patient-level confidence intervals. The earlier 8-bit patient-cluster intervals
are reported in the ADC bootstrap table above. The 12-bit and 16-bit cost overlay
uses mean results only. The model-to-source audit is in
[datasheets.md](datasheets.md). A complete AFE bill of materials and measured
board power are still open, so this shortlist does not identify the cheapest
complete design.

![Simulated fold-10 classifier results with representative ADC single-unit prices](figures/component_cost_frontier/ptbxl_adc_component_cost.png)

## CMRR and electrode mismatch (H1)

The fixed clean-trained classifiers were evaluated on the same 2,158 fold-10
records for a 4 by 3 CMRR and electrode-impedance grid. The main run used 100 mV
common-mode mains at 60 Hz. At 60 dB CMRR and 99 kΩ mismatch, macro AUROC fell
5.38, 6.05, and 5.42 percentage points for the three model seeds. The mismatch
added about 0.97 to 1.29 points of loss compared with matched electrodes at the
same CMRR. At 80 dB CMRR or higher, the measured AUROC change was near zero.

The most severe condition had a larger point-estimate loss than the 6-bit ADC
condition for each seed, but only one of the three paired 95% intervals showed
a clear difference. H1 is therefore not established across seeds. The earlier
1 mV pilot, its limits, and the full 100 mV analysis are documented in the
[run note](notes/runs/2026-12-10-cmrr-mismatch-classifier.md) and the
[paired bootstrap output](analysis/cmrr_mismatch_patient_bootstrap_100mv.json).

![Seed-specific macro-AUROC drops under common-mode mains](figures/ptbxl_cmrr_mismatch_100mv.png)

## Analog CMRR versus a digital 60 Hz notch

This follow-up addresses the accuracy part of the secondary question about
analog versus digital mains-noise handling. It holds a simulated 100 mV peak,
60 Hz common-mode input, a 99 kΩ electrode mismatch, and an 8-bit, ±5 mV ADC
fixed. It compares 60 dB CMRR plus a causal post-ADC notch against 80 dB analog
CMRR, with a clean 8-bit control. The same fixed clean-trained lead-II models
and fold-10 records are used for every condition.

| Seed | Clean control | 60 dB analog | 80 dB analog | 60 dB + digital notch | Notch minus 80 dB (95% CI, pp) |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.852094 | 0.802770 | 0.852375 | 0.852546 | +0.017 (-0.124, +0.156) |
| 1 | 0.851598 | 0.732135 | 0.851135 | 0.852422 | +0.129 (-0.014, +0.277) |
| 2 | 0.851595 | 0.791498 | 0.851286 | 0.852240 | +0.095 (-0.046, +0.234) |

Each interval uses 10,000 paired patient-cluster bootstrap draws across 1,877
fold-10 patients. All three intervals include zero and fit within the project's
1% relative AUROC margin (about ±0.85 percentage points here). This means the
run did not detect a difference within that margin for this simulated input;
it is not a formal equivalence test. The 80 dB condition improved AUROC over
60 dB in all three seeds. The digital notch removed most of the simulated
60 Hz residual, and no condition clipped.

This only compares classification for one simulated mains input. It does not
measure a complete AFE's price, board area, analog power, or digital processing
energy, so it cannot say which option is cheaper overall. The simplified
electrode-divider model is not validated against measured electrodes. All
seeds share the same patients. See the [run note](notes/runs/2026-12-11-cmrr-digital-notch-comparison.md),
[aggregate results](results/cmrr_digital_notch_comparison/summary.json),
[paired comparisons](results/cmrr_digital_notch_comparison/comparisons.csv), and
[figure](figures/cmrr_digital_notch_comparison.pdf).

![Paired patient-cluster AUROC comparisons for analog CMRR and digital notch](figures/cmrr_digital_notch_comparison.png)

## CMRR notch frequency sensitivity

The prior comparison used a 60 Hz tone and a notch set to exactly 60 Hz. This
follow-up tests both 50 and 60 Hz notches at their nominal tone and at ±1 Hz,
with the same simulated 99 kΩ electrode mismatch, 100 mV peak common-mode
input, 8-bit ±5 mV ADC, three fixed models, and fold-10 records. The exact-tone
results reproduce the prior 60 Hz comparison exactly for all three model seeds.

At the nominal 50 and 60 Hz tones, all three notch-minus-80 dB analog AUROC
intervals fit within the approximate ±0.85 percentage-point project margin.
With a 1 Hz offset, every interval was below zero and outside that margin. The
drop across seeds ranged from 2.25 to 3.64 points at 49/51 Hz with a 50 Hz
notch, and from 2.69 to 5.01 points at 59/61 Hz with a 60 Hz notch. So the
classification result is sensitive to a small frequency mismatch in this
simulation. This does not test frequency tracking or real recorded mains.

The frequency-specific intervals are exploratory and unadjusted, and the three
seeds share the same patients. They are not a formal equivalence test. The
experiment still does not measure complete AFE cost, area, or power. See the
[run note](notes/runs/2026-12-12-cmrr-notch-frequency-sensitivity.md),
[aggregate results](results/cmrr_notch_frequency_sensitivity_99k/summary.json),
[paired comparisons](results/cmrr_notch_frequency_sensitivity_99k/comparisons.csv),
and [figure](figures/cmrr_notch_frequency_sensitivity.pdf).

![Notch versus analog CMRR across line-frequency offsets](figures/cmrr_notch_frequency_sensitivity.png)

## Standalone notch effects on recorded references

This follow-up applies causal 50 and 60 Hz, Q=30 notches after 8-bit
quantization to PTB-XL fold-10 references without adding a synthetic mains
tone. The AUROC changes were small and varied by seed. All three 50 Hz
pointwise patient-cluster 95% intervals included zero. Two of three 60 Hz
intervals included zero; the remaining one was a small positive result for
seed 2 (+0.058 pp, 95% CI +0.007 to +0.108 pp). Macro-F1 changes were also
small and varied by seed. These intervals are exploratory and unadjusted, and
the fixed model seeds share the same patients.

The mean per-record RMS waveform difference from the same-quantized control
was 4.14 µV with the 50 Hz notch and 3.26 µV with the 60 Hz notch. PTB-XL
references are not certified mains-free, so this run cannot tell whether the
notch removed recorded interference, attenuated ECG content, or both. The
result does not establish diagnostic effects or hardware performance. See the
[run note](notes/runs/2026-12-12-cmrr-notch-reference-filter-effect.md),
[aggregate results](results/cmrr_notch_reference_filter_effect/summary.json),
[paired comparisons](results/cmrr_notch_reference_filter_effect/comparisons.csv),
and [figure](figures/cmrr_notch_reference_filter_effect.pdf).

![Standalone notch effects on recorded PTB-XL references](figures/cmrr_notch_reference_filter_effect.png)

## Recorded noise × ADC interaction

The fixed 500 Hz classifiers were evaluated on PTB-XL fold 10 with 8-bit
quantization over ±5 mV and three recorded NSTDB noise sources at a pooled
12 dB SNR. The analysis pairs clean, clean-plus-ADC, noise-only, and
noise-plus-ADC predictions, then estimates the change in the ADC effect under
noise. The quantizer step is 39.0625 µV, and none of the samples clipped.

Across the five window assignments and three model seeds, the macro-AUROC
interaction estimates were small (−0.071 to +0.199 percentage points). Of 45
patient-cluster 95% intervals, 43 included zero. The other two were for muscle
artifact and model seed 2 across two assignments. All 45 macro-F1 intervals
included zero. There was no multiplicity adjustment, so the two exclusions are
exploratory rather than confirmation of an interaction.

| Noise source | Point-estimate range (pp) | Patient intervals excluding zero |
|---|---:|---:|
| Baseline wander (`bw`) | −0.071 to +0.176 | 0/15 |
| Electrode motion (`em`) | −0.007 to +0.179 | 0/15 |
| Muscle artifact (`ma`) | −0.025 to +0.199 | 2/15 |

Each interval is conditional on one noise-window assignment and one model seed.
The five assignments permute the same NSTDB recordings, and the three seeds
share the same test patients. The interaction appears small at this specific
12 dB setting; this does not establish behavior at other SNRs, ADC ranges,
filters, cohorts, or classifier families. See the [run note](notes/runs/2026-12-10-recorded-noise-adc-interaction.md),
[aggregate JSON](analysis/recorded_noise_adc_interaction.json), and
[patient-interval figure](figures/recorded_noise_adc_interaction.png).

## Low-pass classifier sensitivity

I evaluated the signal chain's second-order Butterworth low-pass stage using the
fixed clean-trained 500 Hz classifiers. The cutoffs were 40, 60, 80, 100, and
150 Hz. Each condition used the same 2,158 PTB-XL fold-10 records (1,877
patients) and changed only the low-pass cutoff.

The table shows paired macro-AUROC change from the clean prediction, in
percentage points. Intervals are 95% patient-cluster bootstrap intervals with
10,000 draws for each model seed and cutoff.

| Cutoff | Seed 0 delta (95% CI), pp | Seed 1 delta (95% CI), pp | Seed 2 delta (95% CI), pp |
|---:|---:|---:|---:|
| 40 Hz | -0.305 (-0.493, -0.112) | -0.085 (-0.264, 0.083) | -0.067 (-0.299, 0.167) |
| 60 Hz | -0.164 (-0.302, -0.028) | -0.007 (-0.129, 0.109) | 0.088 (-0.079, 0.253) |
| 80 Hz | -0.094 (-0.203, 0.012) | 0.023 (-0.066, 0.112) | 0.110 (-0.015, 0.240) |
| 100 Hz | -0.063 (-0.147, 0.023) | 0.022 (-0.051, 0.094) | 0.099 (-0.001, 0.199) |
| 150 Hz | -0.028 (-0.081, 0.026) | 0.011 (-0.037, 0.058) | 0.058 (-0.003, 0.122) |

All 15 pointwise intervals stayed inside each seed's 1% relative clean-AUROC
margin (about 0.853 to 0.854 percentage points). Two intervals excluded zero:
the 40 and 60 Hz settings for seed 0. These are separate intervals over the
same patients, not independent seed replications, and no multiple-comparison
adjustment was applied.

This run applies a low-pass filter to 500 Hz signals and keeps the output at
500 Hz. It measures classifier sensitivity to the tested filter settings. It
does not measure alias rejection during downsampling or a physical filter's
response. Per-class AUROC and macro-F1 are in
[the saved run results](results/lowpass_classifier/results.csv).

![PTB-XL fold-10 low-pass cutoff results with patient-cluster intervals](figures/ptbxl_lowpass_classifier.png)

The runner, bootstrap output, GPU environment, and full command are in the
[run note](notes/runs/2026-12-11-lowpass-classifier.md).

## Recorded noise × nominal AFE chain interaction

The follow-up adds a nominal filter chain before the 8-bit ±5 mV ADC. It uses
lead II at 500 Hz, PTB-XL fold 10 (2,158 records from 1,877 patients), three
fixed clean-trained models, three NSTDB noise sources, five window assignments,
and a pooled 12 dB SNR. The chain uses a 0.05 Hz first-order high-pass and a
150 Hz second-order low-pass on a 1 kHz analog grid, then samples back to 500 Hz.
The ADC step is 39.0625 µV, and no samples clipped.

Across the 45 source × assignment × model-seed comparisons, the paired
macro-AUROC interaction averaged +0.056 pp and ranged from −0.048 to +0.193 pp.
One patient-cluster 95% interval excluded zero. All 45 intervals stayed inside
the ±0.853 pp band, equal to 1% of mean clean AUROC. Two macro-F1 intervals
excluded zero; the pointwise intervals have no multiplicity adjustment.

| Noise source | Mean interaction (pp) | Point range (pp) | AUROC intervals excluding zero |
|---|---:|---:|---:|
| Baseline wander | +0.061 | −0.048 to +0.193 | 1/15 |
| Electrode motion | +0.067 | −0.035 to +0.125 | 0/15 |
| Muscle artifact | +0.039 | −0.030 to +0.178 | 0/15 |

This result is conditional on one filter pair, ADC range, SNR, cohort, and lead.
The five assignments reuse the same NSTDB recordings. It does not measure
recording-session variation or hardware power, area, and full-system cost. See
the [run note](notes/runs/2026-12-12-recorded-noise-afe-adc-interaction.md),
[aggregate JSON](analysis/recorded_noise_afe_adc_interaction.json), and
[patient-interval figure](figures/recorded_noise_afe_adc_interaction.png) ([PDF](figures/recorded_noise_afe_adc_interaction.pdf)).

![Recorded-noise interaction with the nominal AFE filter and ADC chain](figures/recorded_noise_afe_adc_interaction.png)

## Recorded noise × AFE high-pass cutoff sensitivity

The follow-up compares high-pass cutoffs of 0.5, 0.67, and 1.0 Hz with the
0.05 Hz nominal run as a paired reference. It keeps the same PTB-XL fold-10
patients, three NSTDB sources, five window assignments, three clean-trained
model seeds, 12 dB pooled SNR, 150 Hz low-pass, and 8-bit ±5 mV ADC. The
nominal estimates and patient-bootstrap intervals reproduced the earlier
filter/ADC run across all 45 conditions.

| High-pass cutoff (Hz) | Mean interaction (pp) | Range across 45 conditions (pp) | Interaction intervals excluding zero | Mean change vs 0.05 Hz (pp) | Paired-change intervals excluding zero |
|---:|---:|---:|---:|---:|---:|
| 0.05 | +0.056 | −0.048 to +0.193 | 1/45 | +0.000 | 0/45 |
| 0.5 | −0.002 | −0.335 to +0.251 | 5/45 | −0.058 | 7/45 |
| 0.67 | +0.113 | −0.260 to +0.442 | 9/45 | +0.057 | 2/45 |
| 1.0 | −0.030 | −0.393 to +0.201 | 5/45 | −0.086 | 5/45 |

All interaction and paired-change interval endpoints remained inside the
approximate ±0.853 pp relative 1% margin. Fourteen of 135 paired-change
intervals excluded zero without multiplicity adjustment, so this is not a
formal equivalence result. The assignments reuse the same NSTDB recordings,
and the findings do not cover other low-pass corners, SNRs, ADC ranges, or
added analog noise. The largest pooled SNR deviation was 4.63 × 10⁻⁷ dB, and
no samples clipped. See the [run note](notes/runs/2026-12-12-recorded-noise-afe-filter-cutoff-interaction.md),
[aggregate JSON](analysis/recorded_noise_afe_filter_cutoff_interaction.json),
and [figure](figures/recorded_noise_afe_filter_cutoff_interaction.png) ([PDF](figures/recorded_noise_afe_filter_cutoff_interaction.pdf)).

![Paired recorded-noise AFE interaction across high-pass cutoffs](figures/recorded_noise_afe_filter_cutoff_interaction.png)

## Recorded noise × AFE low-pass cutoff sensitivity

This follow-up compares 40, 100, and 200 Hz second-order low-pass cutoffs with
the 150 Hz condition as a paired reference. It keeps the high-pass at 0.05 Hz,
the 8-bit ±5 mV ADC, the pooled 12 dB SNR, and the same PTB-XL fold-10 patients,
NSTDB sources, window assignments, and clean-trained model seeds. The nominal
150 Hz AUROC and macro-F1 estimates and patient-bootstrap intervals matched the
previous filter/ADC run across all 45 conditions.

| Low-pass cutoff (Hz) | Mean interaction (pp) | Range across 45 conditions (pp) | Interaction intervals excluding zero | Mean change vs 150 Hz (pp) | Paired-change intervals excluding zero |
|---:|---:|---:|---:|---:|---:|
| 40 | −0.004 | −0.162 to +0.194 | 1/45 | −0.059 | 3/45 |
| 100 | +0.083 | −0.058 to +0.241 | 4/45 | +0.028 | 4/45 |
| 150 | +0.056 | −0.048 to +0.193 | 1/45 | +0.000 | 0/45 |
| 200 | +0.032 | −0.174 to +0.200 | 1/45 | −0.024 | 2/45 |

All AUROC interaction and paired-change interval endpoints stayed within the
±0.853 pp relative 1% margin. This is not a formal equivalence test. Seven of
180 interaction intervals and nine of 135 nonnominal paired-change intervals
excluded zero without multiplicity adjustment. The assignments reuse the same
NSTDB recordings. The maximum pooled-SNR deviation was 4.63 × 10⁻⁷ dB, and no
samples clipped. This run added no analog noise. It does not cover other SNRs,
ADC ranges, cohorts, or classifier families. See the [run note](notes/runs/2026-12-12-recorded-noise-afe-lowpass-cutoff-interaction.md),
[aggregate JSON](analysis/recorded_noise_afe_lowpass_cutoff_interaction.json),
and [figure](figures/recorded_noise_afe_lowpass_cutoff_interaction.png) ([PDF](figures/recorded_noise_afe_lowpass_cutoff_interaction.pdf)).

![Paired recorded-noise AFE interaction across low-pass cutoffs](figures/recorded_noise_afe_lowpass_cutoff_interaction.png)

## Recorded noise × AFE-chain SNR sensitivity

This follow-up compares pooled SNRs of 6, 12, and 18 dB with the nominal
0.05 Hz high-pass, 150 Hz low-pass, and 8-bit ±5 mV ADC fixed. It uses the same
PTB-XL fold-10 records, three NSTDB sources, five window assignments, and three
clean-trained model seeds. The 12 dB point estimates and patient-bootstrap
intervals reproduced the nominal chain run exactly, and the raw predictions
matched the recorded-noise robustness run.

| Pooled SNR (dB) | Mean AUROC interaction (pp) | Range across 45 conditions (pp) | Interaction intervals excluding zero | Mean change vs 12 dB (pp) | Paired-change intervals excluding zero |
|---:|---:|---:|---:|---:|---:|
| 6 | +0.092 | −0.183 to +0.250 | 3/45 | +0.036 | 3/45 |
| 12 | +0.056 | −0.048 to +0.193 | 1/45 | +0.000 | 0/45 |
| 18 | +0.037 | −0.067 to +0.164 | 1/45 | −0.019 | 3/45 |

All 135 AUROC interaction and 90 nonnominal paired-change interval endpoints
stayed inside the approximate ±0.853 pp relative 1% margin. This is not a
formal equivalence test. Six paired-change intervals excluded zero without
multiplicity adjustment. The assignments reuse the same NSTDB recordings. The
maximum pooled-SNR deviation was 4.63 × 10⁻⁷ dB, and no samples clipped. This
run adds no analog noise; ADC-range and added-input-noise follow-ups are
described below. See the [run note](notes/runs/2026-12-12-recorded-noise-afe-snr-interaction.md),
[aggregate JSON](analysis/recorded_noise_afe_snr_interaction.json), and
[figure](figures/recorded_noise_afe_snr_interaction.png) ([PDF](figures/recorded_noise_afe_snr_interaction.pdf)).

![Recorded-noise AFE interaction across pooled SNRs](figures/recorded_noise_afe_snr_interaction.png)

## Recorded noise × ADC input-range sensitivity

The nominal filter chain and pooled 12 dB recorded-noise SNR were held fixed
while the 8-bit ADC half-range varied from ±0.625 to ±40 mV. The ±5 mV
reference reproduced the preceding interaction exactly. At settings from
±0.625 through ±10 mV, all paired AUROC-change intervals stayed within the
approximate ±0.853 pp margin. The mean interaction increased to +0.782 pp at
±20 mV and +1.021 pp at ±40 mV; 43 of 45 paired intervals at each range were
not contained within the margin. Neither setting clipped, so the result does
not appear to come from ADC saturation. Containment is not a formal equivalence
test, and the intervals are pointwise without multiplicity adjustment.

| ADC half-range (mV) | Mean AUROC interaction (pp) | Mean change vs ±5 mV (pp) | Paired-change intervals excluding zero | Paired-change intervals not contained in ±0.853 pp |
|---:|---:|---:|---:|---:|
| 0.625 | −0.002 | −0.058 | 5/45 | 0/45 |
| 1 | +0.004 | −0.052 | 1/45 | 0/45 |
| 1.25 | +0.007 | −0.049 | 1/45 | 0/45 |
| 2 | +0.015 | −0.041 | 1/45 | 0/45 |
| 2.5 | −0.010 | −0.065 | 1/45 | 0/45 |
| 5 | +0.056 | +0.000 | 0/45 | 0/45 |
| 10 | +0.138 | +0.082 | 0/45 | 0/45 |
| 20 | +0.782 | +0.726 | 36/45 | 43/45 |
| 40 | +1.021 | +0.966 | 39/45 | 43/45 |

This simulation used PTB-XL fold 10, lead II, three fixed model seeds, and five
window assignments drawn from the same three NSTDB recordings. It does not
measure recording-session or hardware variation. See the [run note](notes/runs/2026-12-13-recorded-noise-afe-adc-range-interaction.md),
[aggregate JSON](analysis/recorded_noise_afe_adc_range_interaction.json), and
[figure](figures/recorded_noise_afe_adc_range_interaction.png) ([PDF](figures/recorded_noise_afe_adc_range_interaction.pdf)).

![Recorded-noise AFE interaction across 8-bit ADC input ranges](figures/recorded_noise_afe_adc_range_interaction.png)

## Recorded noise × added ADC-input noise stress test

This follow-up adds zero-mean Gaussian noise immediately before ideal
quantization at the nominal 8-bit ±5 mV ADC. The tested added-noise levels were
0, 1, 4, 16, and 64 µV RMS. The 12 dB recorded-noise target is matched before
this added noise, so total input noise increases at nonzero levels. All paired
AUROC-change intervals stayed inside the approximate ±0.853 pp margin, though
18 intervals excluded zero without multiplicity adjustment. This is not a
formal equivalence test.

| Added input-noise RMS (µV) | Mean AUROC interaction (pp) | Mean change vs 0 µV (pp) | Paired-change intervals excluding zero | Paired-change intervals outside ±0.853 pp |
|---:|---:|---:|---:|---:|
| 0 | +0.056 | +0.000 | 0/45 | 0/45 |
| 1 | +0.052 | −0.004 | 2/45 | 0/45 |
| 4 | +0.019 | −0.037 | 5/45 | 0/45 |
| 16 | −0.016 | −0.072 | 3/45 | 0/45 |
| 64 | +0.128 | +0.072 | 8/45 | 0/45 |

The stress model uses one generated Gaussian-noise realization shared across
conditions. It does not model component spectra, electrode impedance, current
noise, thermal noise, amplifier gain, aliasing, or a measured AFE noise floor.
See the [run note](notes/runs/2026-12-13-recorded-noise-afe-analog-noise-stress.md),
[aggregate JSON](analysis/recorded_noise_afe_analog_noise.json), and
[figure](figures/recorded_noise_afe_analog_noise.png) ([PDF](figures/recorded_noise_afe_analog_noise.pdf)).

![Recorded-noise AFE interaction under added ADC-input noise](figures/recorded_noise_afe_analog_noise.png)

## Low-pass classifier sensitivity

I evaluated the signal chain's second-order Butterworth low-pass stage using the
fixed clean-trained 500 Hz classifiers. The cutoffs were 40, 60, 80, 100, and
150 Hz. Each condition used the same 2,158 PTB-XL fold-10 records (1,877
patients) and changed only the low-pass cutoff.

The table shows paired macro-AUROC change from the clean prediction, in
percentage points. Intervals are 95% patient-cluster bootstrap intervals with
10,000 draws for each model seed and cutoff.

| Cutoff | Seed 0 delta (95% CI), pp | Seed 1 delta (95% CI), pp | Seed 2 delta (95% CI), pp |
|---:|---:|---:|---:|
| 40 Hz | -0.305 (-0.493, -0.112) | -0.085 (-0.264, 0.083) | -0.067 (-0.299, 0.167) |
| 60 Hz | -0.164 (-0.302, -0.028) | -0.007 (-0.129, 0.109) | 0.088 (-0.079, 0.253) |
| 80 Hz | -0.094 (-0.203, 0.012) | 0.023 (-0.066, 0.112) | 0.110 (-0.015, 0.240) |
| 100 Hz | -0.063 (-0.147, 0.023) | 0.022 (-0.051, 0.094) | 0.099 (-0.001, 0.199) |
| 150 Hz | -0.028 (-0.081, 0.026) | 0.011 (-0.037, 0.058) | 0.058 (-0.003, 0.122) |

All 15 pointwise intervals stayed inside each seed's 1% relative clean-AUROC
margin (about 0.853 to 0.854 percentage points). Two intervals excluded zero:
the 40 and 60 Hz settings for seed 0. These are separate intervals over the
same patients, not independent seed replications, and no multiple-comparison
adjustment was applied.

This run applies a low-pass filter to 500 Hz signals and keeps the output at
500 Hz. It measures classifier sensitivity to the tested filter settings. It
does not measure alias rejection during downsampling or a physical filter's
response. Per-class AUROC and macro-F1 are in
[the saved run results](results/lowpass_classifier/results.csv).

![PTB-XL fold-10 low-pass cutoff results with patient-cluster intervals](figures/ptbxl_lowpass_classifier.png)

The runner, bootstrap output, GPU environment, and full command are in the
[run note](notes/runs/2026-12-11-lowpass-classifier.md).

## Ningbo recorded-noise and ADC replication

The fixed 500 Hz classifiers were evaluated on three MIT-BIH NSTDB sources at
12 dB pooled SNR. The PTB-XL fold-10 stress test and its limits are described
in the [run note](notes/runs/2026-12-09-recorded-noise-classifier.md). The
follow-up 8-bit ADC interaction analysis was run on PTB-XL and then repeated on
16,787 Ningbo patients using the same checkpoints and noise files. On Ningbo,
the mean macro-AUROC interaction was -0.070 percentage points for baseline
wander, -0.030 for
electrode motion, and -0.088 for muscle artifact. Seventeen of 45 paired
patient intervals excluded zero, all in the negative direction, but every
interval remained inside the 0.852-point 1% relative AUROC margin. The largest
noise-only drop was 0.763 percentage points for electrode motion, while the
additional ADC effect under electrode motion averaged 0.049 percentage points.

These results use the same frozen PTB-XL models on one external hospital
cohort; they do not establish performance for models trained on other
institutions or variation across noise recording sessions. The protocol and
full per-contrast intervals are in the
[Ningbo run note](notes/runs/2026-12-10-ningbo-recorded-noise-adc-interaction.md)
and [results JSON](results/ningbo-recorded-noise-adc-interaction/summary.json).
The [PTB-XL interaction analysis](https://github.com/eknoorahluwalia1/AFE-Autopsy-research/pull/27)
is the matching cohort comparison.

## Project plan

See [PLAN.md](PLAN.md) for the research questions, hypotheses, planned sweeps, and
validation limits. The paper is a simulation study. Simulated-noise realism and
hardware cost estimates will need to be reported with their assumptions, and no
result from this repository alone establishes device or clinical performance.

## Recorded-noise assignment and SNR robustness

The recorded-noise classifier follow-up covers five NSTDB window assignments,
three pooled SNRs, and three fixed model seeds on the same 2,158 PTB-XL fold-10
records. This tests sensitivity to the assigned windows and noise strength. It
does not add independent NSTDB recording sessions.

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

At 12 dB, electrode motion lowered AUROC in all 15 assignment/model-seed
comparisons, though 13 patient intervals were inconclusive against the relative
1% margin. At 6 dB, all 15 electrode-motion intervals confirmed a loss beyond
that margin. All 45 intervals at 18 dB stayed within it.

![Recorded-noise AUROC changes across SNRs and window assignments](figures/recorded_noise_snr_assignment_robustness.png)

The plotted bars show the min–max across five window assignments, not
confidence intervals. The [aggregate patient-bootstrap results](analysis/recorded_noise_robustness_patient_bootstrap.json),
[run note](notes/runs/2026-12-10-recorded-noise-robustness.md), and
[vector figure](figures/recorded_noise_snr_assignment_robustness.pdf) include
the method and limits.

## Independent ADC-input noise fields

At 64 µV RMS, the mean change was +0.0306 pp (95% field t interval −0.0029 to
+0.0641). Each field used the same 45 conditions. The interval describes variation
over simulated fields. See the
[run note](notes/runs/2026-12-16-recorded-noise-analog-noise-realizations-results.md)
and [aggregate](analysis/recorded_noise_afe_analog_noise_realizations.json).

## Recorded noise across classifier families

The DSP-minus-ResNet interaction averaged +0.059 pp, with a 95% patient
interval of −0.316 to +0.415 pp. All 90 interaction point estimates matched
the earlier comparison to numerical precision. The models and noise recordings
were fixed, so this does not establish equivalence across families or sessions.
See the [shared-bootstrap run note](notes/runs/2026-12-16-recorded-noise-classifier-family-results.md),
[aggregate](analysis/recorded_noise_classifier_family_shared_bootstrap.json),
and [figure](figures/recorded_noise_classifier_family_shared.pdf).
