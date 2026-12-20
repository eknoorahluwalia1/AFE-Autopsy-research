# Recorded-noise AFE interaction with added ADC-input noise

## Question

Does a simple additive analog-noise stress at the ADC input change the recorded-noise-by-AFE interaction for the fixed PTB-XL classifiers?

## Protocol

The nominal chain uses a 0.05 Hz high-pass, 150 Hz low-pass, 8-bit quantizer over ±5 mV, and a 12 dB pooled NSTDB noise mixture. The analysis uses lead II from PTB-XL v1.0.3 fold 10 (2,158 records from 1,877 patients), three frozen ResNet seeds, three NSTDB sources, and five assignments of their windows.

Added zero-mean Gaussian noise is applied after the analog filters and 500 Hz resampling, immediately before ideal quantization. Its tested RMS levels are 0, 1, 4, 16, and 64 µV at the ADC input. For the nominal 8-bit ±5 mV ADC, one LSB is 39.06 µV and ideal quantization noise has 11.28 µV RMS. The recorded-noise target is matched before this extra noise is added, so the total noise at the ADC input increases at nonzero settings.

The same independently generated standard-normal sample array per ECG record is scaled across all five noise levels and reused for clean and recorded-noise chain conditions, NSTDB sources, assignments, and model seeds. This paired design reduces variation between levels, but the inference is conditional on one Gaussian noise realization. The simulation does not model component spectra, electrode impedance, current noise, thermal noise, amplifier gain, aliasing, or a measured AFE noise floor. TI's INA217 and INA163 datasheets report output-stage noise density at 1 kHz, but those single-frequency values are context only and are not treated as a complete integrated noise model ([INA217 datasheet](https://www.ti.com/lit/ds/symlink/ina217.pdf), [INA163 datasheet](https://www.ti.com/lit/ds/symlink/ina163.pdf)).

The primary contrast is the recorded-noise-by-AFE interaction at each added-noise level minus the same interaction at zero added noise. Five thousand patient-cluster bootstrap draws use the same patient resamples across levels for each NSTDB assignment, source, and model seed. Pointwise intervals are unadjusted; this is not a formal equivalence test.

## Run record

The NRP job `afe-recorded-noise-afe-analog-noise` completed successfully in
about 115 minutes. Its output root was
`outputs/recorded_noise_afe_adc_input_analog_noise_20261213` on the research
PVC. The zero-added-noise run reproduced the nominal AFE aggregate exactly,
and raw predictions were identical across the five added-noise levels (maximum
absolute error 0). No samples clipped. Each of the 225 source × assignment ×
model-seed × noise-level rows has 5,000 valid paired patient-bootstrap draws.

| Added input-noise RMS (µV) | Mean AUROC interaction (pp) | Mean interaction change vs 0 µV (pp) | Paired-change intervals excluding zero | Paired-change intervals outside ±0.853 pp |
|---:|---:|---:|---:|---:|
| 0 | +0.056 | +0.000 | 0/45 | 0/45 |
| 1 | +0.052 | −0.004 | 2/45 | 0/45 |
| 4 | +0.019 | −0.037 | 5/45 | 0/45 |
| 16 | −0.016 | −0.072 | 3/45 | 0/45 |
| 64 | +0.128 | +0.072 | 8/45 | 0/45 |

Across all five levels, all 225 pointwise paired-change interval endpoints
stayed inside the approximate ±0.853 pp margin. Eighteen intervals excluded
zero without multiplicity adjustment; this is not a formal equivalence test.
Five secondary macro-F1 paired-change intervals also excluded zero, without
adjustment. The 12 dB recorded-noise target was matched before the added noise,
so the total noise at the ADC input rose at nonzero levels. The result is
conditional on one generated Gaussian noise realization and does not model
component spectra or hardware noise.

The compact aggregate is in
[`analysis/recorded_noise_afe_analog_noise.json`](../../analysis/recorded_noise_afe_analog_noise.json).
The interaction figure is available as
[`PNG`](../../figures/recorded_noise_afe_analog_noise.png) and
[`PDF`](../../figures/recorded_noise_afe_analog_noise.pdf). Per-record
predictions remain on the research PVC.
