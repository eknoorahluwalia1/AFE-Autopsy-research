# Protocol: recorded noise across classifier families

## Question

Does the recorded-noise and nominal AFE interaction change when the fixed
classifier is a DSP feature model instead of a 1D ResNet? The DSP model uses
the saved Pan-Tompkins-style feature extractor and one-vs-rest logistic
regression. The three ResNets and the DSP model were trained on folds 1–8 and
selected on fold 9. No model is retrained or tuned on fold 10.

## Locked comparison

- Use PTB-XL 1.0.3 lead II, 500 Hz, 10-second records: 2,158 labeled fold-10
  records from 1,877 patients. Require exact record, patient, and label alignment
  with the saved ResNet predictions.
- Use the same three NSTDB sources (baseline wander, electrode motion, muscle
  artifact), five window assignment seeds 20261209–20261213, and pooled 12 dB
  SNR as the nominal AFE interaction run. Verify source and assignment hashes.
- Evaluate raw clean, chain clean, raw recorded noise, and chain recorded noise.
  The chain uses a 0.05 Hz high-pass, 150 Hz low-pass, and ideal 8-bit ±5 mV
  ADC. No additional ADC-input noise is included in this comparison.
- Reuse the saved ResNet predictions for seeds 0, 1, and 2. Apply the saved DSP
  model to the same inputs. Check its clean predictions against its archived
  fold-10 output and record its model hash.

## Analysis

Report macro AUROC and macro F1 at threshold 0.5. The primary contrast is the
DSP interaction minus the mean ResNet interaction across its three seeds, where
interaction is `(chain noisy − raw noisy) − (chain clean − raw clean)`. Also
report each model's metrics and changes from raw clean for each input, and the
direct DSP minus mean ResNet metric differences. Average assignments equally
within each source. Use 5,000 shared paired patient-cluster resamples for all
models and conditions, retaining every record for a sampled patient. Compute
percentile 95% intervals for the contrasts and source means using the same
draws. The single DSP model is not three independent replicates.

These intervals are conditional on the fixed models, one held-out fold, and the
three NSTDB recordings. The five assignments reuse the same recordings. This
is an exploratory comparison; intervals are pointwise and unadjusted. The
simulation does not establish clinical or physical hardware performance.
