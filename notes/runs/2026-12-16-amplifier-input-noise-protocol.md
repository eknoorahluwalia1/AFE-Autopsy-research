# Protocol for amplifier input noise

Locked before the follow-up run. The simulator exposes an input-referred amplifier noise parameter. This experiment asks whether a 1–20 µV RMS stress changes the recorded-noise-by-AFE interaction when the noise enters before the filters.

## Fixed design

- Use PTB-XL fold 10 lead II, the three frozen 500 Hz models, three NSTDB sources and five window assignments from the previous recorded-noise analysis. Reuse its zero-noise predictions and verify record, patient, label, checkpoint, source and assignment alignment.
- Use the 0.05 Hz first-order high-pass, 150 Hz second-order low-pass, 500 Hz output sampling and ideal 8-bit ±5 mV ADC. Match recorded noise to 12 dB pooled SNR before adding amplifier noise.
- Generate one standard-normal field at 1 kHz with seed 20261221. Add input-referred noise at 0, 1, 4, 16 and 20 µV RMS on that grid before causal filtering. Share the field across levels, clean and recorded-noise conditions, sources, assignments and models.
- For each of the 45 source, assignment and model combinations, estimate the change in the recorded-noise-by-AFE interaction relative to zero added noise. Use 5,000 paired patient-cluster bootstrap draws, with macro AUROC primary and macro F1 secondary. Record clipping, field and input hashes, and prediction agreement.
- Report all levels and conditions. Pointwise intervals are unadjusted and conditional on the field and fixed models. The assignments reuse the same three recordings.

## Limits

The input noise is white on the simulator's 1 kHz grid. Its RMS is defined on that grid, and the filters change its output bandwidth and RMS. This stress does not represent a measured amplifier spectrum or validate a physical design. The selected levels are illustrative, and the single field does not estimate variation across independent fields.