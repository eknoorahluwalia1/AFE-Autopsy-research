# AFE Autopsy: Governing Plan

A simulation study using public data only. Budget $0. About 10 weeks. 9 students, 5 work areas.
Compute: AMD MI300X (ROCm, PyTorch).

## Question
- **Primary:** Which AFE non-idealities degrade ECG classification most, and what is the cheapest AFE design that stays within 1% of clean-signal accuracy?
- **Secondary:** For a fixed noise budget, is it better to spend on analog hardware or to fix the signal digitally afterward?

## Hypotheses
- **H1** Electrode impedance mismatch plus finite CMRR (mains pickup) hurts more than ADC bit depth.
- **H2 (not supported as stated on official fold 10)** A high-pass cutoff at or above 0.5 Hz distorts the ST segment, so MI and STTC suffer most.
- **H3** Below some sampling rate and bit depth accuracy collapses; above it, extra hardware buys almost nothing.
- **H4** A small digital denoiser recovers most of the loss from a low-cost analog chain.
  The initial pilot uses the 1 Hz high-pass condition, trains on paired waveforms from
  folds 1-8, selects by reconstruction error on fold 9, and evaluates classification
  recovery on fold 10. Treat recovering at least half of a positive macro-AUROC gap as
  an initial signal, not confirmation across patients or test splits. The point
  estimate recovered 56.0% of the gap, but a 10,000-draw paired patient bootstrap
  gave a 95% interval of 32.8–74.7%; the half-recovery threshold is not established.
  The denoiser raises macro AUROC over raw high-pass input, while macro F1 remains
  below clean. These intervals are conditional on fold 10 and the trained models.

## Signal chain
Clean ECG -> electrode/skin -> mains + common-mode -> instrumentation amp -> analog high-pass -> anti-alias low-pass -> sampling -> ADC quantizer -> (optional digital denoiser) -> classifier.
Each block: own module, own unit test, can be switched off.

## Sweeps
One-at-a-time first, then a fractional factorial or random-search grid for interactions. 3-5 seeds per config. Parameter table in [README](README.md#what-we-sweep).

## Experiments
1. 1D ResNet on clean data (baseline)
2. Same clean-trained model on corrupted data (robustness; report the drop from clean
   performance on official test fold 10)
3. Model retrained per AFE config (training recovery; runner: `train_recovery.py`;
   high-pass recovery results recorded in
   `notes/runs/2026-12-06-training-recovery.md`; train on corrupted folds 1-8, select
   on corrupted fold 9, and compare with the fixed clean model on the same corrupted
   fold-10 records). The 1 Hz condition now also has paired patient-cluster intervals
   from regenerated per-record predictions, using the saved checkpoints and AFE cache
   without retraining. All three seed-specific fold-10 intervals are positive; they
   share the same patients and are not independent test sets. See the
   [bootstrap run note](notes/runs/2026-12-10-recovery-patient-bootstrap.md) and
   [aggregate output](analysis/patient_bootstrap_recovery.json).
4. DSP-only Pan-Tompkins-style baseline (runner: `train_dsp_baseline.py`; extract
   beat-level features on CPU and select logistic-regression regularization on fold
   9; completed on 2026-12-07. Fold-10 metrics and comparison with the clean model
   are in `notes/runs/2026-12-07-dsp-baseline.md`.)
5. Digital denoiser (H4 pilot completed; runner: `train_denoiser.py`;
   initial condition: 1 Hz high-pass; compare clean, corrupted, and denoised signals
   through the same clean-trained classifier on official fold 10; results in
   [the run note](notes/runs/2026-12-07-digital-denoiser.md)). The macro-AUROC
   point criterion passed, while macro F1 decreased vs the corrupted signal. A
   paired patient-cluster follow-up found the mean recovery fraction's 95% interval
   crossed the 0.5 threshold, so H4 is not established beyond this pilot. See the
   [bootstrap run note](notes/runs/2026-12-10-denoiser-patient-bootstrap.md) and
   [aggregate output](analysis/denoiser_patient_bootstrap.json).
6. ADC resolution and cost sensitivity (H3): evaluate the fixed clean-trained
   classifier at 6, 8, 10, 12, and 16 bits on fold 10. Use the documented bit-rate
   and relative conversion-energy proxies. The 100 Hz and 500 Hz runs are complete;
   the combined analysis verified matching fold-10 record IDs and model seeds. At
   both rates, 8 bits was the lowest tested setting within 1% of clean mean macro
   AUROC, while 6 bits fell below the gate. A paired patient-cluster bootstrap
   with 10,000 replicates per contrast now shows that every 8-bit interval is
   inside the relative 1% margin and every 6-bit interval is outside it. The
   three seed-specific intervals share the same patients, so they are not
   independent replicates. The 8-bit 500 Hz minus 100 Hz intervals all include
   zero. The original 100 Hz jobs used an L40 and the original 500 Hz sweep used
   an A10; a new 500 Hz prediction run on an RTX 3090 reproduced the archived
   per-seed AUROCs exactly. The energy curve remains a proxy, not measured power.
   A 7-bit follow-up at a 5 mV input-referred half-range had no clipping, but its
   patient-cluster intervals were inconclusive for 1/3 seeds at 100 Hz and 2/3 at
   500 Hz. Thus 8 bits remains the lowest tested setting with unanimous
   within-margin intervals. The seeds share patients and are not independent
   test sets. See the [7-bit run note](notes/runs/2026-12-10-adc-7bit-classifier.md),
   [7-bit output](analysis/patient_bootstrap_adc_7bit.json),
   [bootstrap run note](notes/runs/2026-12-08-patient-cluster-bootstrap.md),
   [bootstrap output](analysis/patient_bootstrap_adc_sample_rates.json), and
   [README results](README.md#adc-bit-depth-and-cost-sensitivity). Representative
   component prices, typical power, and package areas are recorded in
   [the component cost note](notes/runs/2026-12-10-component-cost-reference.md).
   The parameter-to-source audit is in [datasheets.md](datasheets.md). The cost
   note is a reference snapshot, not a complete bill of materials or measured
   board power. The fixed-model recorded-noise comparison is in
   [its run note](notes/runs/2026-12-09-recorded-noise-classifier.md), with
   assignment/SNR sensitivity in [PR #24](https://github.com/eknoorahluwalia1/AFE-Autopsy-research/pull/24), which is merged into main.
7. CMRR and electrode-impedance mismatch (H1): the fixed clean-trained models
   completed a 4 by 3 fold-10 sweep with 100 mV common-mode mains, plus 10,000
   paired patient-cluster bootstrap draws per model seed. A 99 kΩ mismatch added
   about 1 pp of AUROC loss at 60 dB CMRR, while the other CMRR settings were
   near clean performance. The most severe condition's loss exceeded the 6-bit
   ADC point estimate, but only one of three seed-specific intervals excluded
   zero. H1 is not established across seeds. The initial 1 mV run is retained as
   a pilot. See the [run note](notes/runs/2026-12-10-cmrr-mismatch-classifier.md),
   [bootstrap results](analysis/cmrr_mismatch_patient_bootstrap_100mv.json), and
   [figure](figures/ptbxl_cmrr_mismatch_100mv.png).

   A follow-up tested 6-, 8-, and 16-bit ADCs across the same CMRR and mismatch
   grid using three fresh clean 500 Hz baselines. The primary 8-vs-16-bit
   difference-in-differences intervals included zero for all three seeds, so
   this run did not detect an interaction. The positive 6-vs-16-bit result is
   exploratory and unadjusted. The run note, results, and figure are in
   [draft PR #32](https://github.com/eknoorahluwalia1/AFE-Autopsy-research/pull/32).

8. High-pass cutoff sensitivity (H2): the fixed clean-trained models were
   evaluated at 0.05, 0.5, 0.67, and 1.0 Hz on official fold 10, then compared
   using 10,000 paired patient-cluster bootstrap resamples. Mean macro-AUROC
   loss increased from 0.41 pp at 0.5 Hz to 1.59 pp at 1.0 Hz. MI was less
   affected than the other classes at those cutoffs; STTC's relative-loss
   contrasts included zero. H2 is not supported as written. The class analysis
   is exploratory, conditional on the fold and fixed checkpoints, and does not
   generalize to other sites or establish hardware or clinical performance.
   See the [run note](notes/runs/2026-12-10-highpass-patient-bootstrap.md),
   [aggregate output](analysis/highpass_patient_bootstrap.json), and
   [figure](figures/highpass_patient_ci.png).

9. Recorded-noise classifier and ADC interaction: the fixed 500 Hz models were
   evaluated on PTB-XL fold 10 with three NSTDB sources, five window assignments,
   a pooled 12 dB SNR, and an 8-bit ±5 mV quantizer. The paired noise-by-ADC
   interaction estimates were small (−0.071 to +0.199 AUROC percentage points).
   Of 45 pointwise patient-cluster AUROC intervals, 43 included zero; the two
   exceptions were for one seed and muscle artifact. All 45 macro-F1 intervals
   included zero. The exceptions are exploratory and unadjusted. The five
   assignments reuse the same NSTDB recordings. See the
   [interaction run note](notes/runs/2026-12-10-recorded-noise-adc-interaction.md),
   [aggregate results](analysis/recorded_noise_adc_interaction.json), and
   [figure](figures/recorded_noise_adc_interaction.png).

   The nominal filter-plus-ADC run uses a 0.05 Hz high-pass, 150 Hz low-pass,
   8-bit ±5 mV quantizer, and 12 dB recorded noise. The follow-up sweeps high-pass
   cutoffs from 0.05 to 1.0 Hz, and another follow-up compares low-pass corners
   of 40, 100, 150, and 200 Hz with the high-pass held at 0.05 Hz. All pointwise
   AUROC interaction and paired-change interval endpoints stayed within the
   relative 1% margin; the low-pass sweep had nine of 135 nonnominal paired-change
   intervals excluding zero without multiplicity adjustment. These simulated
   results do not establish hardware or clinical performance. The nominal chain
   was tested at pooled SNRs of 6, 12, and 18 dB. All interaction and paired-
   change AUROC interval endpoints stayed inside the approximate ±0.853 pp
   relative 1% margin; six nonnominal paired-change intervals excluded zero
   without multiplicity adjustment. The ADC input-range sweep is complete:
   ranges through ±10 mV had paired-change intervals inside the approximate
   ±0.853 pp margin, while 43/45 intervals at each of ±20 and ±40 mV were not
   contained in it. The added ADC-input-noise stress test is also complete:
   all paired-change intervals stayed inside the margin, though 18 excluded
   zero without multiplicity adjustment. It used one simulated Gaussian-noise
   realization, not a physical component-noise model. The classifier-family
   comparison was repeated with shared patient draws: 90 interaction estimates
   matched the earlier run within 2.97 × 10⁻¹⁴ pp. The mean DSP-minus-ResNet
   interaction was +0.059 pp [−0.316, +0.415]. See the
   [shared-bootstrap run note](notes/runs/2026-12-16-recorded-noise-classifier-family-results.md).
   See also the
   [nominal run note](notes/runs/2026-12-12-recorded-noise-afe-adc-interaction.md),
   [high-pass run note](notes/runs/2026-12-12-recorded-noise-afe-filter-cutoff-interaction.md),
   [low-pass run note](notes/runs/2026-12-12-recorded-noise-afe-lowpass-cutoff-interaction.md),
   [SNR run note](notes/runs/2026-12-12-recorded-noise-afe-snr-interaction.md),
   [ADC-range run note](notes/runs/2026-12-13-recorded-noise-afe-adc-range-interaction.md),
   [added-noise run note](notes/runs/2026-12-13-recorded-noise-afe-analog-noise-stress.md),
   and their linked aggregate results and figures.

10. Digital low-pass classifier sensitivity: completed a fixed-model 500 Hz
   sweep using second-order Butterworth cutoffs of 40, 60, 80, 100, and 150 Hz.
   The same 2,158 fold-10 records (1,877 patients) and three clean model seeds
   were used, with 10,000 paired patient-cluster draws per cutoff and seed. All
   15 pointwise intervals stayed within the relative 1% AUROC margin; only the
   40 and 60 Hz intervals for seed 0 excluded zero. This tests classifier
   sensitivity to filtering at 500 Hz. It does not test alias rejection during
   downsampling or physical filter response. See the
   [run note](notes/runs/2026-12-11-lowpass-classifier.md),
   [bootstrap output](analysis/lowpass_classifier_patient_ci.json), and
   [figure](figures/ptbxl_lowpass_classifier.png).

11. Analog versus digital mains-noise handling (accuracy portion of the
    secondary question): at fixed 100 mV, 60 Hz common-mode input, 99 kΩ
    electrode mismatch, and 8-bit conversion, compare 60 dB CMRR plus a causal
    post-ADC 60 Hz notch against 80 dB analog CMRR. The three paired fold-10
    patient-bootstrap intervals include zero and stay inside the project's 1%
    relative AUROC margin. This only compares classification on one simulated
    input; complete circuit cost, board area, power, and digital compute energy
    were not measured. See the [run note](notes/runs/2026-12-11-cmrr-digital-notch-comparison.md),
    [aggregate results](results/cmrr_digital_notch_comparison/summary.json), and
    [figure](figures/cmrr_digital_notch_comparison.pdf).
    A frequency-sensitivity follow-up tested nominal 50 and 60 Hz notches at
    the exact tone and at ±1 Hz. The exact-frequency contrasts again stayed
    within the 1% relative AUROC margin, while all ±1 Hz contrasts fell outside
    the margin on the negative side. This is a synthetic single-tone stress
    test with exploratory, unadjusted intervals. It does not show how a real
    adaptive or tracking filter performs. See the
    [run note](notes/runs/2026-12-12-cmrr-notch-frequency-sensitivity.md),
    [aggregate results](results/cmrr_notch_frequency_sensitivity_99k/summary.json),
    and [figure](figures/cmrr_notch_frequency_sensitivity.pdf).
    A standalone-filter follow-up applies each notch to the same-quantized
    recorded references without adding a synthetic mains tone. Most
    seed-specific AUROC intervals include zero, but the PTB-XL references are
    not certified mains-free, so the run cannot distinguish artifact removal
    from attenuation of ECG content. See the [run note](notes/runs/2026-12-12-cmrr-notch-reference-filter-effect.md),
    [aggregate results](results/cmrr_notch_reference_filter_effect/summary.json),
    and [figure](figures/cmrr_notch_reference_filter_effect.pdf).

## Metrics
Macro AUROC (primary), macro F1, per-class AUROC, drop vs clean (pp). The
descriptive fold-10 comparison figure is generated by
`analysis/plot_baseline_comparison.py`; it does not estimate patient- or
split-level uncertainty. The paired bootstrap path is documented in
`analysis/compare_sample_rate_bootstrap.py` and the results are documented in
`notes/runs/2026-12-08-patient-cluster-bootstrap.md` and
`notes/runs/2026-12-10-recovery-patient-bootstrap.md`. Cost uses ADC bit rate
(`bits × sample rate`) and a
relative conversion-energy proxy normalized to 16 bits at 500 Hz, with energy per
conversion assumed proportional to `2 ** bits`. This is not measured power. The
matched 100 Hz and 500 Hz frontier is available in the README. The component
note gives representative price, typical power, and package-area references;
a complete bill of materials and measured board-level power remain open.

## Validation of the simulator
- Zero noise + 16 bits + high rate reproduces clean accuracy
- Mains tone at exactly 50/60 Hz in the PSD
- SQNR about 6.02 N + 1.76 dB
- Filter frequency responses match design (unit tests)
- Simulated vs recorded noise: the waveform-level PSD comparison is complete on
  all three MIT-BIH NSTDB noise records. The matched-SNR robustness sweep and
  12 dB noise-by-ADC analysis are complete. The filter-plus-ADC interaction
  was measured at 0.05, 0.5, 0.67, and 1.0 Hz high-pass cutoffs with a fixed
  150 Hz low-pass, and at 40, 100, 150, and 200 Hz low-pass cutoffs with a fixed
  0.05 Hz high-pass. The SNR sweep compared 6, 12, and 18 dB on the nominal
  chain. In those filter-cutoff and SNR sweeps, AUROC interaction and
  paired-change patient-interval endpoints stayed inside the approximate
  ±0.853 pp relative 1% margin. Fourteen of 135
  high-pass, nine of 135 nonnominal low-pass, and six of 90 nonnominal SNR
  paired-change intervals excluded zero without multiplicity adjustment. See
  the
  [recorded-noise run note](notes/runs/2026-12-09-recorded-noise.md) for SNR
  calibration limits, the [robustness note](notes/runs/2026-12-10-recorded-noise-robustness.md),
  the [ADC interaction note](notes/runs/2026-12-10-recorded-noise-adc-interaction.md),
  the [nominal filter-plus-ADC note](notes/runs/2026-12-12-recorded-noise-afe-adc-interaction.md),
  [high-pass cutoff note](notes/runs/2026-12-12-recorded-noise-afe-filter-cutoff-interaction.md),
  [low-pass cutoff note](notes/runs/2026-12-12-recorded-noise-afe-lowpass-cutoff-interaction.md),
  and [SNR note](notes/runs/2026-12-12-recorded-noise-afe-snr-interaction.md).
  A separate ADC half-range sweep found that 43/45 paired-change intervals at
  each of ±20 and ±40 mV were not contained in the margin. An added ADC-input-
  noise stress test used 0 to 64 µV RMS of simulated Gaussian noise; all paired-
  change intervals stayed within the margin, with 18 excluding zero without
  adjustment. This does not model measured component noise. See the
  [ADC-range note](notes/runs/2026-12-13-recorded-noise-afe-adc-range-interaction.md)
  and [added-noise note](notes/runs/2026-12-13-recorded-noise-afe-analog-noise-stress.md).
  The interaction was also evaluated on 16,787 mapped Ningbo patients with
  frozen PTB-XL models. Mean AUROC interactions
  ranged from −0.030 to −0.088 pp; 17 of 45 seed-by-assignment intervals excluded
  zero, all in the negative direction, but all 45 stayed inside the 0.852 pp
  margin. These intervals reuse the same three NSTDB recordings and do not
  measure recording-session variation. See the
  [waveform note](notes/runs/2026-12-09-recorded-noise.md),
  [PTB-XL interaction note](notes/runs/2026-12-10-recorded-noise-adc-interaction.md),
  and the [Ningbo interaction note](notes/runs/2026-12-10-ningbo-recorded-noise-adc-interaction.md).
  The simulated CMRR and electrode-mismatch classifier stress test is complete.

The planned experiments and simulator checks above, including follow-ups
in PRs #30, #32–#39, #41–#44, #46 and #47, have been run. Results from PRs #20 and
#24–#29 are on main. Draft integration PR #48 collects the open experiment
PRs, including #46 and #47, and the CI workflow from #45. Review the integrated
results and manuscript before merging. The integration's hosted CI passed
lint, the unit suite, and the publication artifact audit. The manuscript
remains simulation-only. Author names and affiliations, funding and
contribution statements, venue, and a versioned archive are still needed
before submission.

## Follow-up experiments

The following analyses were completed after the numbered experiments above:

- Anti-alias filtering before 500-to-100 Hz decimation with a synthetic 60 Hz
  residual tone (PR #30).
- CMRR × electrode-mismatch × ADC-resolution interaction (PR #32).
- Analog CMRR versus digital notch, notch-frequency sensitivity, and standalone
  notches on recorded ECG references (PRs #33–#35).
- Recorded-noise AFE-chain interaction and high-pass, low-pass, SNR, ADC-range,
  added ADC-input noise, and classifier-family follow-ups (PRs #36–#39 and
  #41–#43).
- Age-at-recording and recorded-sex sensitivity of the CMRR/mismatch contrast
  (PR #44). The shared classifier bootstrap and independent Gaussian field
  follow-ups are complete (PRs #47 and #46). See the
  [field results](notes/runs/2026-12-16-recorded-noise-analog-noise-realizations-results.md).

Results and study-specific limits are summarized in
[the manuscript draft](paper/manuscript.md).

## Roles
See [CONTRIBUTORS.md](CONTRIBUTORS.md).

## Timeline
| Weeks | Milestone |
|---|---|
| 1-2 | Literature check, environment, data |
| 3-4 | Build and validate the AFE simulator |
| 5-6 | Clean baseline and DSP baseline |
| 7-8 | Sweeps and denoiser experiment |
| 9-10 | Analysis, figures, writing, mentor review |

## Honesty rules and risks
Simulated noise may not match real noise (compare to NST, report weak spots). Official PTB-XL folds only. Disproved hypotheses are findings; report all four verdicts. Check literature before claiming novelty. Check Exea Labs terms before heavy MI300X runs. No hardware purchases.

## Recorded-noise assignment/SNR follow-up

The follow-up to the one-assignment, 12 dB classifier run is complete. It used
five random NSTDB window assignments, three pooled SNRs (6, 12, and 18 dB), and
the fixed clean classifiers at 500 Hz. At 6 dB, all 15 electrode-motion
patient intervals were below the relative 1% AUROC margin. At 18 dB, all 45
intervals across the three noise sources stayed within the margin. The full
table and limitations are in the
[run note](notes/runs/2026-12-10-recorded-noise-robustness.md), with the
[aggregate intervals](analysis/recorded_noise_robustness_patient_bootstrap.json)
and [figure](figures/recorded_noise_snr_assignment_robustness.pdf).

The assignment spread comes from five permutations of the same three NSTDB
recordings. It does not measure session-to-session variation. The filter-plus-
ADC interaction now includes high-pass settings from 0.05 to 1.0 Hz, low-pass
corners from 40 to 200 Hz, and pooled SNRs from 6 to 18 dB under the stated
simulated conditions. ADC-range and added-input-noise sweeps are also complete.
The classifier-family shared bootstrap and independent-field follow-ups are
complete. The component cost comparison
remains a dated parts shortlist rather than measured
power, area, or complete system cost.
