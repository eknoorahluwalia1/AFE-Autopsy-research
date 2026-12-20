# Recorded-noise AFE interaction across classifier families

## Question

Does the recorded-noise-by-AFE interaction on the fixed PTB-XL fold-10 test set
change when the classifier family changes from the three-seed 1D ResNet to the
existing deterministic DSP feature and logistic-regression baseline?

## Planned comparison

Use lead II at 500 Hz and the same 2,158 labeled records from 1,877 patients.
Evaluate raw clean, AFE-chain clean, raw 12 dB NSTDB noise, and AFE-chain noisy
signals. The AFE chain uses a 0.05 Hz high-pass, 150 Hz low-pass, and ideal
8-bit ADC with a ±5 mV input range. The three NSTDB sources are baseline wander,
electrode motion, and muscle artifact. Five window assignments are shared with
the recorded-noise AFE reference run.

The ResNet predictions are loaded from the nominal AFE interaction output. The
DSP model is the existing one-vs-rest logistic baseline selected on fold 9 and
frozen before fold-10 evaluation (`C=0.1`, 139 handcrafted features, threshold
0.5). Re-extracted DSP predictions on raw clean fold 10 must reproduce the
saved DSP baseline probabilities to numerical precision. ResNet interaction
point estimates must also reproduce the existing aggregate before family
comparisons are reported.

For each assignment and source, calculate the AFE interaction for each ResNet
seed and the single DSP model. Patient bootstrap samples are shared across
conditions and model families. The ResNet family summary averages the three
fixed seed interactions. The primary comparison is that mean ResNet interaction
minus the DSP interaction, with a paired patient-bootstrap interval.

## Results

The run completed successfully on NRP. It evaluated 2,158 records from 1,877
patients across three NSTDB sources and five window assignments. Each of the 15
source-by-assignment comparisons has 5,000 valid paired patient-bootstrap draws.
The DSP clean probabilities reproduced the saved baseline with a maximum error
of 1.67 × 10⁻¹⁶. The ResNet interaction reference reproduced exactly. No samples
clipped, and the largest pooled SNR error from 12 dB was 4.63 × 10⁻⁷ dB.

Mean AUROC interactions across the five assignments were +0.061 pp (baseline
wander), +0.067 pp (electrode motion), and +0.039 pp (muscle artifact) for the
three-seed ResNet family. The single DSP model gave +0.059, +0.174, and +0.111
pp for the same sources. The average ResNet-minus-DSP point estimate across all
15 comparisons was −0.059 pp, with a range of −0.321 to +0.289 pp.

All 15 paired ResNet-minus-DSP AUROC intervals included zero. One interval,
for assignment 20261212 and muscle artifact, extended slightly past the
approximate margin on its lower end (−0.869 pp versus −0.853 pp). The intervals
are pointwise and unadjusted, so this comparison does not establish equivalence
between the two classifier families. No paired macro-F1 interval excluded zero.

The aggregate table is in
[`analysis/recorded_noise_afe_classifier_families.json`](../../analysis/recorded_noise_afe_classifier_families.json).
The paired interaction figure is available as
[`PNG`](../../figures/recorded_noise_afe_classifier_families.png) and
[`PDF`](../../figures/recorded_noise_afe_classifier_families.pdf). Per-record
predictions remain on the research PVC.

## Limits

The DSP comparison has one deterministic model and the ResNet family has three
fixed seeds. Patient intervals condition on these models and do not measure
training-seed uncertainty. The five assignments permute windows from the same
three NSTDB recordings, so they do not estimate independent recording-session
variation. Intervals are pointwise and unadjusted. The approximate ±0.853 pp
margin is not a formal equivalence test. This is one ECG lead and one test fold,
not a clinical performance claim.
