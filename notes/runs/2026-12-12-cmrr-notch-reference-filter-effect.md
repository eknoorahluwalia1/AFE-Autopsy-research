# 2026-12-12 standalone notch effect on recorded references

## Question

What changes when a 50 or 60 Hz notch is applied to recorded ECG references
without adding a synthetic mains tone? This checks how the filter changes the
waveform and the fixed classifier in the current simulation. PTB-XL recordings
are not certified mains-free, so this cannot separate removal of recorded
interference from attenuation of ECG content.

## Method

The run uses lead II at 500 Hz from 2,158 labeled PTB-XL fold-10 records across
1,877 patient clusters. It compares the same-quantized 8-bit, ±5 mV reference
with a causal second-order IIR notch at 50 or 60 Hz (Q=30). No synthetic mains
tone or additional amplifier noise is added. The notch is applied after
quantization and starts from zero state for each record, including its startup
transient. No condition clipped.

The fixed clean-trained models use seeds 0, 1, and 2. Each notch-versus-control
contrast uses 10,000 paired patient-cluster bootstrap draws per seed. The
intervals are pointwise 95% percentile intervals and are not adjusted for the
two notch comparisons. The seeds use the same patients and are reported
separately.

The run used CPU with two threads, Python 3.11.9, NumPy 2.4.2, SciPy 1.17.1,
and PyTorch 2.11.0+cpu. The metadata records the config and runner hashes, data
identity, checkpoint hashes, and prediction hashes. All nine saved prediction
files match the SHA-256 manifest.

## Results

The primary contrast is notch minus same-quantized reference macro AUROC, in
percentage points. Macro-F1 changes are point estimates; confidence intervals
were not calculated for F1.

| Notch | Seed 0: AUROC delta (95% CI, pp) | Seed 1: AUROC delta (95% CI, pp) | Seed 2: AUROC delta (95% CI, pp) | Macro-F1 delta range (pp) |
|---:|---:|---:|---:|---:|
| 50 Hz | +0.006 [-0.044, +0.056] | -0.001 [-0.058, +0.055] | +0.051 [-0.007, +0.107] | -0.144 to -0.067 |
| 60 Hz | +0.001 [-0.039, +0.042] | -0.038 [-0.084, +0.008] | +0.058 [+0.007, +0.108] | -0.375 to +0.086 |

All three 50 Hz intervals include zero. Two of the three 60 Hz intervals include
zero; the remaining interval is a small positive estimate for seed 2. Since
that is one unadjusted interval among six exploratory comparisons, it does not
show a consistent classifier benefit. The AUROC point estimates are small and
vary by seed. Macro-F1 point estimates also vary, with a maximum absolute
change below 0.4 percentage points.

Across records, the mean per-record RMS waveform difference from the
same-quantized control was 4.14 µV for the 50 Hz notch and 3.26 µV for the 60
Hz notch. The mean 60 Hz sinusoidal projection of the difference was 0.061 µV
and 0.680 µV, respectively. These are descriptive simulator summaries, not
bench measurements or estimates of a clean ECG signal's preserved content.

![Standalone notch classifier comparison](../../figures/cmrr_notch_reference_filter_effect.png)

## Limits

The recorded waveforms can contain unknown mains interference. A notch may
remove that interference, attenuate ECG content, or do both. The experiment
does not identify which effect explains the waveform changes. It uses one
lead, one test fold, three fixed model seeds, a fixed-frequency notch, and
zero-state filtering. The intervals are exploratory and unadjusted. No
diagnostic or clinical conclusion follows from these classifier metrics.

This result also does not measure notch hardware, full AFE cost, board area,
analog power, or digital processing energy.

## Reproduce

With the cached PTB-XL data and fixed checkpoints in
`outputs/cmrr_adc_baseline/seed_{0,1,2}/best.pt`, run:

```powershell
python -u -m analysis.run_cmrr_digital_notch_comparison `
  --config sweep_cmrr_notch_reference_filter_effect.yaml `
  --device cpu --batch-size 64 --cpu-threads 2 `
  --replicates 10000 --seed 20261213
```

The config, summary, paired comparisons, run metadata, and prediction hash
manifest are in `results/cmrr_notch_reference_filter_effect/`. Prediction
NPZs are ignored by Git and can be regenerated from the data and checkpoints.
Generate the figure with
`python figures/gen_fig_cmrr_notch_reference_filter_effect.py`.
