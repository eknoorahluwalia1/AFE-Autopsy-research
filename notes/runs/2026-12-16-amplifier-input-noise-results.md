# Amplifier-input noise results

The archived aggregate contains 225 contrasts (45 at each of five noise levels), 5,000 valid patient-bootstrap draws per contrast and shared input-noise field seed 20261221. The nonzero-level mean AUROC changes were +0.023, −0.035, −0.007, −0.028 pp. Twelve of 180 nonzero-level pointwise intervals excluded zero and all were contained in the approximate margin. No samples clipped. Maximum repeated-raw prediction error was 3.58e-7 and maximum pooled SNR error was 4.63e-7 dB.

Aggregate: [recorded_noise_afe_amplifier_input_noise.json](../../analysis/recorded_noise_afe_amplifier_input_noise.json)

Normalized SHA-256: `4a7c03d03decebd04dcac55be69a907bdbad92bcbf4b71a01e59f3980b3ea53f`

See the [locked protocol](2026-12-16-amplifier-input-noise-protocol.md).

The field was generated at 1 kHz and scaled before the causal filters. Its
empirical RMS at the 20 µV setting was 20.0046 µV. The five assignments reuse the
same three NSTDB recordings. The result uses a single field and does not validate
a physical amplifier spectrum. The [job manifest](../../infra/nrp/amplifier-input-noise-job.yaml)
records the pinned runner and input paths.
