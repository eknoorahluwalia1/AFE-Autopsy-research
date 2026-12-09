# 2026-12-08 confidence interval and AFE realism follow-up

## Later status update

The ADC-specific gap recorded below was closed in the later
[paired patient-cluster bootstrap run](2026-12-08-patient-cluster-bootstrap.md).
That run regenerated the 500 Hz per-record predictions and calculated
10,000-resample patient-cluster intervals for the 6-bit and 8-bit comparisons at
100 Hz and 500 Hz. The recovery comparison interval and the MIT-BIH recorded-noise
benchmark remain open.

## Scope and status at the time of this follow-up

This follow-up adds a patient-cluster paired bootstrap path, saves predictions
needed by that path in future experiments, and runs a small simulator-level
CMRR/mismatch and ADC range check. The three requested classification confidence
intervals and the recorded-noise benchmark remain incomplete because this
checkout has aggregate-only model results, no model checkpoints or prediction
arrays, no MIT-BIH Noise Stress Test files, and no current A10 access.

## Paired confidence intervals

The archived 500 Hz ADC summary has three model-seed AUROC values for each
condition. It does not have predictions or per-patient AUROCs. A seed spread on
this fold cannot be converted into a paired patient confidence interval. The
recovery result archive likewise contains metrics, histories, and summaries,
but no fold-10 probabilities. A trial of the planned 100 Hz job was not possible:
the local kubectl OIDC helper reported access denied while locking its token
cache. The local PyTorch build is CPU-only and the trained checkpoints are not
present in `outputs/`.

No patient-level confidence interval is reported here, and the existing 8-bit
versus clean claim cannot be checked for whether its CI stays inside the 1%
margin. The observed 8-bit mean is 0.852245 versus clean mean 0.853260, a
difference of -0.001015 (0.102 percentage points). This point estimate is inside
the margin but does not establish equivalence.

`analysis/patient_bootstrap.py` implements paired percentile bootstrapping by
resampling patient clusters and retaining every record for each sampled patient.
`analysis/compare_adc_summaries.py` joins the 1 Hz recovery and 8-bit comparison
when prediction outputs are present. The baseline, robustness, ADC, and recovery
runners now write fold-10 labels, probabilities, record IDs, and patient IDs.
The saved predictions can be passed to the bootstrap runner after the result
archives have been regenerated.

## ADC range check

`analysis/afe_sensitivity.py` includes 7-bit and 8-bit input range/gain sweeps.
It reports input-referred LSB and clipping. A local run on the first 50 available
fold-10 PTB-XL waveforms completed. At 7 bits and 5 mV input full scale, the
input-referred LSB is 78.125 uV at every gain from 100 to 10,000, as expected
when ADC range scales with gain. At 1 mV full scale, the 7-bit LSB is 15.625 uV
and 0.405% of samples clipped across 36% of records. At 10 mV full scale, the
LSB is 156.25 uV and no samples clipped. At 5 mV, no samples clipped in this
subset. This is a signal-level diagnostic, not classifier evidence; the
50-record run is not the complete fold-10 result.

## CMRR and mismatch signal check

The same local command evaluated 40-120 dB CMRR and 0-100 kOhm electrode
impedance mismatch with 100 mV, 60 Hz common-mode pickup. At 120 dB CMRR, the
50-record simulated input-referred error was about 0.083 uV RMS with matched
electrodes and 7.14 uV RMS at 100 kOhm mismatch. The corresponding error ratios
to centered ECG RMS were 66.7 dB and 28.0 dB. Neither case clipped at the 5 mV
input full scale. The large mismatch effect follows from the current simulator's
impedance-divider model and must not be generalized to real electrodes without
validation. No classifier performance was run for this sweep.

## Real recordings and hardware cost

No MIT-BIH NST waveform or annotation files were present in the local project
transfer, so simulated-vs-recorded PSD/SNR could not be computed. No converter
part was selected and no measured current/power data was collected. The
bit-depth/sample-rate energy curve remains a relative proxy, not a component
comparison. The configured matched 100 Hz baseline and ADC job remain to be run
on an accessible GPU cluster.

## Reproduce

```powershell
python analysis/afe_sensitivity.py `
  --data-dir data/raw/ptbxl/ptb-xl-1.0.3 `
  --limit-records 50 `
  --output analysis/afe_sensitivity_results.json
```

For classification confidence intervals, regenerate the clean baseline,
1 Hz recovery, and ADC sweep after updating to this branch so the prediction
archives are present, then run:

```powershell
python analysis/compare_adc_summaries.py `
  --recovery-root outputs/sweep_highpass_retrained `
  --adc-root outputs/sweep_adc_bits `
  --output analysis/patient_bootstrap_ci.json
```

The paired contrasts are computed separately for each model seed. Summarize the
three seed-specific intervals without treating them as three independent test
sets; all seeds share the same patients. A bootstrap CI wholly inside +/-1%
macro-AUROC is the required evidence for the ADC equivalence margin.
