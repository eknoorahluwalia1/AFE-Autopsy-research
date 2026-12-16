# Protocol: independent ADC-input noise realizations

**Status:** Locked before the follow-up run. This is an exploratory, reviewer-driven sensitivity analysis prompted by the single Gaussian realization in the 64 µV condition of PR #42.

## Question and prediction

Does the estimated effect of 64 µV RMS ADC-input Gaussian noise depend strongly on the particular Gaussian field used in the earlier run? The prediction is that the average 64 µV-versus-zero change in the recorded-noise-by-AFE interaction will be similar across independently generated fields, while individual assignment/source/model contrasts can vary.

## Fixed protocol

- Use the same PTB-XL fold-10 lead-II records, frozen model checkpoints, three NSTDB sources, five NSTDB window-assignment seeds, 0.05 Hz high-pass, 150 Hz low-pass, and ideal 8-bit ±5 mV ADC as PR #42.
- Reuse PR #42's zero-added-noise predictions and verify record, patient, label, assignment, and checkpoint alignment before computing paired contrasts.
- Generate five independent standard-normal arrays with seeds 20261215 through 20261219. Each array has one sample per record and 5000 time samples. Scale it to 64 µV RMS and add it after the analog filters/resampling but immediately before ideal quantization. Reuse each field across clean/recorded-noise conditions, all assignments, all three NSTDB sources, and all model seeds to keep each contrast paired.
- For every noise field, evaluate all 3 model seeds × 3 sources × 5 assignment seeds. For each of those 45 conditions, estimate the difference between the recorded-noise-by-AFE interaction at 64 µV and the same interaction at zero added noise. Use 5000 patient-cluster bootstrap draws, paired across the two noise levels. Report macro-AUROC and macro-F1 changes; macro-AUROC is primary.
- Average the 45 AUROC point contrasts within each Gaussian field with equal weights. Report the mean and two-sided Student-t 95% interval across the five field-level means (df = 4). This interval describes variation across these simulated Gaussian fields. It is separate from the patient-cluster intervals.
- Record generated-field hashes, empirical RMS, pairwise sampled correlations, assignment hashes, pooled SNR deviations, prediction reproduction error, and ADC clipping fractions.

## Interpretation limits

This tests sensitivity to simulated, independent Gaussian input-noise realizations. It does not measure an AFE's physical noise spectrum or validate a hardware noise model. The five NSTDB assignments reuse the same three recordings. The five-field t interval has low degrees of freedom, and neither it nor the pointwise patient intervals is a formal equivalence test. Patient intervals are pointwise and unadjusted for multiple contrasts.
