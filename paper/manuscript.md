# Simulation-Based Robustness of an ECG Acquisition Front End for Fixed Classifiers

**Authors and affiliations:** To be confirmed by the project team

**Manuscript status:** Internal submission draft. No journal or conference format has been selected.

## Abstract

**Objective:** We tested how selected modeled acquisition effects and digital alternatives change fixed ECG classifier performance.

**Approach:** Three ResNet seeds were evaluated on PTB-XL v1.0.3 lead-II fold-10 records (2,158 records; 1,877 patients) using paired patient-cluster bootstrap intervals and an approximate relative 1% AUROC margin. A mapped Ningbo subset reproduced the 8-vs-6-bit margin pattern.

**Main results:** At ±5 mV, 8-bit conversion stayed within the margin at 100 and 500 Hz; 6-bit fell outside it, and 7-bit remained inconclusive. A simulated 60 Hz common-mode input at 60 dB CMRR and 99 kΩ mismatch reduced AUROC by 5.38–6.05 points, but was not consistently worse than 6-bit conversion. Unfiltered 500-to-100 Hz decimation of a synthetic 100 µV, 60 Hz residual reduced AUROC by 3.35–4.73 points; tested causal anti-alias filters improved scores. At 6 dB, electrode-motion noise exceeded the margin across all assignments and seeds; at 18 dB, intervals for all sources stayed within it. A fixed 50 or 60 Hz notch with 1 Hz tone detuning scored 2.25–5.01 points below 80 dB analog CMRR. At ±20 and ±40 mV, 43/45 intervals at each ADC range were not contained in the margin; neither range clipped. The original Gaussian input-noise sweep stayed within the margin. Across five independent 64 µV Gaussian fields, the mean interaction change was +0.0306 pp (95% field t interval −0.0029 to +0.0641). Across 15 comparisons, DSP-minus-ResNet interaction averaged +0.059 pp (95% patient interval −0.316 to +0.415); all individual intervals included zero. At 1–20 µV RMS before filtering, all 180 nonzero-level paired AUROC-change intervals remained within the approximate margin. At 12 dB pooled baseline-wander SNR, the same five input-referred 8-bit ADC half-ranges (±1, ±1.25, ±2, ±2.5 and ±5 mV) met the clean-reference margin for every seed on both PTB-XL and Ningbo. At 0 dB, no tested range met this criterion on either cohort.

**Significance:** These are conditional results from one simulated pipeline. Margin containment is not a formal equivalence test. No hardware performance, clinical validity, or cheapest complete AFE is established.

## 1. Introduction

An ECG model receives a sampled voltage, not the signal that existed before the acquisition chain. Electrode mismatch can convert common-mode interference into differential voltage. High-pass filtering can change waveform shape. Downsampling can alias out-of-band energy, and quantization can remove small voltage differences. A classifier trained on clean benchmark recordings may respond differently to each of these changes.

PTB-XL provides public 12-lead recordings at 500 Hz and a matched 100 Hz version, with patient-aware folds that are commonly used for training, validation, and held-out evaluation [1, 2]. Recent work has examined related questions. Freedman et al. compared CNN and Patch Transformer performance at 100, 300, and 500 Hz on PTB-XL [8]. Yanık tested quality-tiered filtering and probability calibration against fixed preprocessing, using patient-wise folds and noise conditions [9]. This study focuses on selected signal-chain effects: modeled electrode mismatch and CMRR, ADC resolution, and filtering before decimation. Most sweeps keep the classifier fixed, while the retraining and denoiser analyses are separate. The overlap in dataset and robustness motivation makes it important to keep the conclusions specific to the model and simulated conditions tested here. The response of one classifier is not a general property of ECG hardware.

This project asks four practical questions. Which selected simulated front-end conditions cause the largest changes in a fixed lead-II classifier? Which tested ADC settings remain close to its clean-signal score? Do selected results hold when recorded noise or a second cohort replaces the original PTB-XL test examples? Under one fixed simulated mains input, does a post-ADC notch preserve classification performance as well as an analog CMRR upgrade?

We answer these questions with public recordings, a configurable signal-chain simulator, and paired comparisons on identical records. We use a relative 1% AUROC margin as an engineering comparison rule. It is not a clinical equivalence margin. The work models selected effects separately and tests a few interactions. It does not measure a physical device or estimate the cost of a complete AFE.

## 2. Methods

### 2.1. Data and classification task

The primary dataset was PTB-XL v1.0.3 [1, 2]. The project loader retained 21,388 records with at least one usable diagnostic superclass label. The primary test analysis used the official fold 10: 2,158 records grouped into 1,877 patients. Inputs were 10-second lead-II signals. The 500 Hz analyses used the high-rate waveform files; the 100 Hz ADC analysis used the matched low-rate files and a separately trained model.

PTB-XL records age at each ECG and provides a binary recorded-sex field, coded male=0 and female=1 [1]. Of the 2,158 fold-10 records, 1,110 were recorded as male and 1,048 as female; at patient level, the counts were 952 and 925. The dataset's age=300 privacy code appeared in 32 records for ages above 89. Among the other 2,126 records, age at recording had a median of 63 years (IQR 50–74). PTB-XL does not provide a gender-identity field. Age and recorded sex were not model inputs and were not used for tuning. A post hoc subgroup analysis of one 16-bit CMRR/mismatch contrast is summarized in Section 3.16. The aggregate is reproducible with [`analysis/summarize_ptbxl_fold10_demographics.py`](../analysis/summarize_ptbxl_fold10_demographics.py); results are saved in [`analysis/ptbxl_fold10_demographics.json`](../analysis/ptbxl_fold10_demographics.json).

The target was multilabel classification of five PTB-XL diagnostic superclasses: normal ECG (NORM), myocardial infarction (MI), ST/T change (STTC), conduction disturbance (CD), and hypertrophy (HYP). The official folds 1–8 were used for training, fold 9 for model selection, and fold 10 for final evaluation. No fold-10 examples were used for fitting or checkpoint selection.

For the external-cohort analysis, we used lead II from the Ningbo First Hospital subset of PhysioNet ECG Arrhythmia v1.0.0 [4, 5, 10]. Challenge annotation mappings [7] were used to construct approximate superclass labels. We retained 16,787 records from 16,787 patients with at least one mapped target; 18,118 records had no mapped target. One source record corresponded to each retained patient. The models remained frozen from PTB-XL: no Ningbo examples were used for training, calibration, or threshold selection.

Recorded-artifact tests used the three noise sources in the MIT-BIH Noise Stress Test Database (NSTDB): baseline wander, electrode motion, and muscle artifact [3]. Its three source recordings were divided into 10-second windows, resampled from 360 to 500 Hz, and assigned to ECGs in five shuffled passes. The five passes reuse and permute the same source recordings; they are not five independent artifact sessions.

### 2.2. Classifier and metrics

The classifier was a single-channel one-dimensional ResNet with a 32-channel convolutional stem, three residual stages with 32, 64, and 128 channels, global average pooling, dropout, and five independent output logits. Each seed was trained with weighted binary cross-entropy and AdamW (learning rate 0.001, weight decay 0.0001, batch size 32), for at most 20 epochs with patience 5. The checkpoint with the best fold-9 macro AUROC was evaluated on fold 10. Seeds were 0, 1, and 2. The 100 Hz baseline was trained separately with the same split and training configuration.

Macro AUROC was the primary metric. Macro F1 used a fixed probability threshold of 0.5. AUROC losses are reported in percentage points (pp). For selected ADC comparisons, the engineering margin was 1% of the matching clean model AUROC, about 0.85 pp at these baselines. A result inside that margin does not imply equal clinical utility or safe device performance.

Most robustness sweeps evaluated the matching clean-trained checkpoint on corrupted inputs. The high-pass recovery analysis trained new models on filtered folds 1–8 and selected them on filtered fold 9. The denoiser was also trained on folds 1–8, selected by waveform reconstruction error on fold 9, and evaluated through the corresponding fixed clean-trained classifier.

### 2.3. Simulated acquisition conditions

The configurable signal chain models selected acquisition effects in software. Unless specified otherwise, classifiers were fixed and received one lead. The following experiments are reported:

- **High-pass filtering:** fixed-model evaluations used cutoffs of 0.05, 0.5, 0.67, and 1.0 Hz. The 1.0 Hz recovery and denoiser pilots used the project's first-order high-pass condition.
- **CMRR and electrode mismatch:** a 100 mV, 60 Hz common-mode sinusoid was passed through a simplified electrode divider and amplifier model. The grid used CMRR values of 60, 80, 100, and 120 dB; one electrode impedance was fixed at 1 kΩ and the other at 1, 10, or 100 kΩ. The resulting maximum mismatch was 99 kΩ. The original classifier test used a 16-bit ADC. A follow-up trained three fresh clean 500 Hz baselines and evaluated 6-, 8-, and 16-bit ADCs across this same grid, with no additional amplifier noise or analog filtering. Its primary contrast compared the 8-bit versus 16-bit AUROC difference at 60 dB with Zb=100 kΩ and Za=1 kΩ with that at 120 dB with both electrodes at 1 kΩ.
- **Analog versus digital mains-noise handling:** under simulated 100 mV common-mode tones at 49, 50, 51, 59, 60, or 61 Hz and 99 kΩ electrode mismatch, a fixed clean-trained classifier was evaluated with 60 dB CMRR and no notch, with a causal second-order post-ADC IIR notch (Q=30) centered at nominal 50 or 60 Hz, and with 80 dB analog CMRR. The ADC was fixed at 8 bits over ±5 mV. The notch started from zero state for each 10-second record. This tests exact-tone and synthetic 1 Hz offset conditions; it does not estimate implementation cost or energy.
- **Standalone notch effects on recorded references:** the same 500 Hz fold-10 lead-II records were quantized to 8 bits over ±5 mV, then evaluated with no notch or a causal second-order 50 or 60 Hz IIR notch (Q=30). No synthetic mains tone was added. Because the source recordings are not certified mains-free, this estimates the combined response to any recorded interference and ECG content near the notch frequency.
- **ADC resolution:** uniform quantizers used 6, 8, 10, 12, or 16 bits with an input-referred range of ±5 mV. Separate 100 and 500 Hz models were used. A follow-up tested 7 bits. ADC cost analysis used bit rate and a conversion-energy index; the index assumes conversion energy doubles per added bit and is not a measured power result.
- **Recorded noise:** NSTDB windows were mean-centered, then scaled by one factor per condition to reach a pooled 6, 12, or 18 dB SNR relative to mean-centered ECG power. Noise was added after resampling to the model input grid. Individual ECGs therefore did not all have the same SNR. This test does not include a filter, clipping, or ADC interaction unless specifically stated.
- **Recorded-noise and ADC interaction:** an 8-bit, ±5 mV quantizer was applied in follow-up comparisons with recorded noise. The PTB-XL analysis used 12 dB conditions. The Ningbo analysis used the same selected recorded-noise and ADC comparison with frozen models.
- **Recorded noise through the nominal filter/ADC chain:** PTB-XL 12 dB conditions were evaluated with and without linear interpolation to 1 kHz, causal zero-state first-order Butterworth high-pass filtering at 0.05 Hz, causal zero-state second-order Butterworth low-pass filtering at 150 Hz, resampling to 500 Hz, and 8-bit quantization over ±5 mV (39.0625 µV per step). The primary contrast was the chain effect with recorded noise minus the chain effect without noise. No additional front-end noise was added.
- **Recorded-noise high-pass-cutoff interaction:** the same PTB-XL cohort, model seeds, NSTDB assignments, and 12 dB noise conditions were evaluated with high-pass cutoffs of 0.5, 0.67, and 1.0 Hz, while holding the 150 Hz low-pass and 8-bit ±5 mV ADC fixed. The 0.05 Hz nominal-chain predictions were reused as the paired reference. Each cutoff interaction and its difference from 0.05 Hz used identical patient-cluster bootstrap draws.
- **Recorded-noise low-pass-cutoff interaction:** low-pass cutoffs of 40, 100, and 200 Hz were compared with the 150 Hz nominal reference while holding the high-pass at 0.05 Hz, the ADC at 8 bits over ±5 mV, and pooled SNR at 12 dB. The same fold-10 records, three NSTDB sources, five window assignments, and three model seeds were used. There were 45 contrasts per cutoff and 5,000 patient-cluster bootstrap draws per contrast. The same patient resamples were used across the four low-pass settings, and all 45 nominal 150 Hz metric and interval values reproduced the PR #36 reference.
- **Recorded-noise SNR interaction with the nominal chain:** pooled SNRs of 6 and 18 dB were compared with the 12 dB reference using the same 0.05 Hz high-pass, 150 Hz low-pass, and 8-bit ±5 mV ADC. The same PTB-XL records, NSTDB sources and window assignments, and three model seeds were used. There were 45 source × assignment × model-seed contrasts per SNR. Each used 5,000 patient-cluster bootstrap draws, shared across the three SNRs within a contrast. The 12 dB point estimates, intervals, and raw predictions were checked against the nominal-chain and recorded-noise robustness runs.
- **Recorded-noise ADC half-range sensitivity:** with the nominal filter chain and pooled 12 dB recorded-noise SNR fixed, the 8-bit ADC half-range was set to ±0.625, ±1, ±1.25, ±2, ±2.5, ±5, ±10, ±20, or ±40 mV. The same five NSTDB window assignments and three model seeds were used. Each range interaction was compared with its ±5 mV reference using shared patient-cluster resamples across all ranges.
- **Added ADC-input-noise stress test:** zero-mean Gaussian noise was added after filtering and 500 Hz resampling, immediately before the nominal 8-bit, ±5 mV quantizer. Tested RMS levels were 0, 1, 4, 16, and 64 µV. The recorded-noise target was matched before this added noise. A single standard-normal sample array per ECG was reused across levels and conditions. This is a simple stress model and not a model of measured component noise.
- **ADC gain and range under baseline wander:** an 8-bit ideal quantizer was evaluated on PTB-XL and Ningbo at 500 Hz using one NSTDB baseline-wander window assignment and pooled 12 or 0 dB SNR. No analog high-pass filter was applied. The gain grid (1, 2, 4 and 8 V/V) and ADC half-ranges (0.5–40 mV) yield 13 distinct input-referred half-ranges. Each seed was compared with its clean unquantized reference using 4,000 paired patient-cluster draws.
- **Amplifier-input noise:** one shared standard-normal field at 1 kHz was scaled to 0, 1, 4, 16 and 20 µV RMS before the causal high-pass and low-pass filters. RMS is defined on that grid. The nominal chain, 12 dB pooled recorded-noise SNR, three fixed models and five assignments were held fixed. The paired contrast was the change in the recorded-noise-by-chain interaction versus zero added noise.
- **Independent ADC-input noise fields:** five Gaussian fields at 64 µV RMS were each shared across the 45 source, assignment and model-seed conditions. The 64 µV versus zero-noise change in the recorded-noise-by-AFE interaction was paired within each condition.
- **Recorded-noise interaction across classifier families:** the three fixed ResNet seeds were compared with the existing deterministic DSP logistic-regression model, selected on fold 9 and frozen for fold 10 (C=0.1, 139 features, threshold 0.5). For each NSTDB source and assignment, the mean ResNet interaction was compared with the DSP interaction using shared patient-cluster resamples.
- **Downsampling and anti-alias filtering:** 500 Hz signals were reduced to 100 Hz by a factor of five. Raw decimation was compared with causal Butterworth filters at 35 Hz (order 4), 40 Hz (orders 2, 4, and 8), and 45 Hz (order 4). A synthetic 100 µV peak 60 Hz residual was used to test alias sensitivity. The tone is an equivalent input residual for a simulation, not a measured AFE output. Filters used zero initial state, so a record-start transient is part of the tested implementation.
- **Digital low-pass sensitivity:** a separate sweep applied digital low-pass cutoffs of 40, 60, 80, 100, and 150 Hz while keeping the model input at 500 Hz. This tests classifier sensitivity to filtering; it does not test rejection of aliases during 100 Hz sampling.

### 2.4. Uncertainty and comparisons

For paired comparisons, the bootstrap resampled patients with replacement and retained all records from each sampled patient. The same records and patient clusters were used for both sides of each contrast. Most follow-up intervals used 10,000 valid bootstrap draws; the PTB-XL recorded-noise × ADC interaction, the nominal filter/ADC interaction, and its SNR follow-up each used 5,000 draws per contrast; the CMRR × mismatch × ADC primary contrast used 4,000 draws per model seed; and the analog CMRR versus digital notch comparisons, including the frequency-sensitivity and standalone-reference follow-ups, used 10,000 draws per seed and contrast. The initial single-assignment recorded-noise run used 2,000 draws. Each high-pass, low-pass, and SNR contrast used 45 source × assignment × model-seed rows. The SNR follow-up reused the same patient resamples across its 6, 12, and 18 dB settings. High-pass cutoff differences from 0.05 Hz used identical patient-cluster draws across all four settings; low-pass comparisons used identical draws across all four settings. These intervals are conditional on each assignment and model seed; the five assignments reuse the same NSTDB recordings and do not provide independent session-level estimates. Seed-specific intervals are reported separately because the three model seeds use the same patients. The seeds are not independent test cohorts.

The independent-field follow-up used 5,000 patient-cluster draws per condition. A separate two-sided Student-t interval with four degrees of freedom summarizes the five equally weighted field means. It describes variation over simulated fields and is separate from patient intervals.

The ADC half-range, added-noise, classifier-family, and amplifier-input-noise follow-ups each used 5,000 valid patient-cluster bootstrap draws per contrast. Patient resamples were shared across ADC ranges, noise levels, and classifier conditions within each paired comparison.

The reported 95% intervals are pointwise. No adjustment was made for the number of cutoffs, sources, assignments, SNRs, seeds, or other contrasts examined. Accordingly, isolated intervals that exclude zero should be treated as exploratory, especially in the larger grids.

## 3. Results

### 3.1. Clean reference and comparison model

At 500 Hz, the clean ResNet achieved mean fold-10 macro AUROC 0.8533 (seed SD 0.0007) and macro F1 0.6309 (SD 0.0051). At 100 Hz, the separately trained clean models achieved macro AUROC 0.8518 (SD 0.0010) and macro F1 0.6236 (SD 0.0024). These standard deviations describe variation across three training seeds on the same test fold.

A deterministic Pan–Tompkins-style [6] feature and logistic-regression baseline scored 0.8009 macro AUROC and 0.5802 macro F1 on the same 500 Hz fold. This is a benchmark comparison, not evidence that the ResNet is preferable for every device or task.

![Fold-10 macro AUROC, macro F1, and per-class AUROC for the clean ResNet baselines and DSP comparison.](../figures/ptbxl_fold10_baseline_comparison.png)

*Figure 1. Error bars show standard deviation across three model seeds; the DSP baseline is one deterministic run. This is not patient-level or test-split uncertainty.*

### 3.2. Filtering, quantization, and electrode mismatch

The mean macro-AUROC losses for 0.5, 0.67, and 1.0 Hz high-pass cutoffs were 0.41, 0.76, and 1.59 pp, respectively. The 1 Hz condition scored 0.8373 macro AUROC and 0.6112 macro F1, compared with 0.8533 and 0.6309 for the clean model. A separate 500 Hz digital low-pass sweep had a maximum point-estimate loss of 0.305 pp at 40 Hz; all 15 seed-specific intervals were inside the relative 1% margin. These digital low-pass results do not establish anti-alias performance.

![Per-class fold-10 AUROC loss under four high-pass cutoffs.](../figures/highpass_patient_ci.png)

*Figure 2. Points and 95% intervals summarize effects across three fixed checkpoints and resample patients; they do not measure model-training variability.*

For the ±5 mV quantizer, 8 bits was the lowest tested setting whose paired patient-bootstrap intervals stayed within the 1% AUROC margin at both 100 and 500 Hz. All tested 6-bit intervals fell below the margin. The 8-bit result also held on the Ningbo mapped subset: every seed-specific 8-bit interval was inside the margin, while every 6-bit interval was below it. The separate 7-bit point estimates were inside the margin, but intervals were inconclusive for one of three seeds at 100 Hz and two of three seeds at 500 Hz. Thus 8 bits is the coarsest tested setting with consistent interval support in these experiments, not a general minimum ADC specification.

![Fold-10 ADC classification performance and relative conversion-cost proxies at 100 and 500 Hz.](../figures/ptbxl_adc_bit_depth_cost_frontier.png)

*Figure 3. The energy and bit-rate axes are modeled proxies, not measured device power or a complete system cost.*

At 60 dB CMRR and 99 kΩ mismatch, the modeled 100 mV common-mode condition reduced macro AUROC by 5.38, 6.05, and 5.42 pp across the three seeds. At 80 dB CMRR or higher, drops were near zero across the tested mismatch values. At 60 dB, increasing mismatch from 0 to 99 kΩ added about 0.97–1.29 pp of loss. However, the claim that this severe CMRR condition consistently hurts more than 6-bit quantization was not established: only one seed's paired interval for that comparison excluded zero. The result depends on the simplified impedance model and the selected common-mode amplitude.

![Fold-10 macro-AUROC loss across the tested CMRR and electrode-mismatch grid.](../figures/ptbxl_cmrr_mismatch_100mv.png)

*Figure 4. Each panel shows one fixed model seed; points and intervals are conditional on the simulated 100 mV common-mode input and the patient bootstrap.*

A follow-up evaluated 6-, 8-, and 16-bit ADCs across the same CMRR and mismatch grid using three fresh clean 500 Hz baselines. Their fold-10 macro AUROC averaged 0.85336 (SD 0.00049) and macro F1 averaged 0.63061 (SD 0.00190) across model seeds. The primary difference-in-differences compared the 8-bit minus 16-bit AUROC gap at 60 dB CMRR and Zb=100 kΩ with the same gap at 120 dB and Zb=1 kΩ; Za was 1 kΩ in both cases.

| Model seed | Primary 8-vs-16 difference-in-differences, pp (95% CI) | Exploratory 6-vs-16 difference-in-differences, pp (95% CI) |
|---:|---:|---:|
| 0 | +0.052 (-0.114, +0.215) | +4.133 (+3.248, +5.007) |
| 1 | +0.099 (-0.062, +0.261) | +4.473 (+3.621, +5.361) |
| 2 | -0.050 (-0.204, +0.103) | +2.711 (+1.915, +3.503) |

All three primary intervals include zero, so this experiment did not show that the 8-bit versus 16-bit gap becomes worse under the severe simulated analog condition. At 16 bits, the severe condition's AUROC was 4.98, 12.05, and 5.96 pp below the reference condition across seeds; those raw differences are descriptive and do not have separate intervals here. The exploratory 6-bit contrast was positive for all three seeds, which means the 6-bit penalty was larger at the reference condition. This secondary comparison had no multiplicity adjustment and may reflect a floor effect after the larger analog impairment.

### 3.3. Recorded noise and its interaction with ADC quantization

Recorded-noise effects depended on source and SNR. At 18 dB pooled SNR, all tested patient-cluster intervals for baseline wander, electrode motion, and muscle artifact were inside the relative 1% margin across the five assignments. At 6 dB, all 15 electrode-motion intervals were beyond the margin; muscle artifact also reduced AUROC in all 15 comparisons, with five intervals beyond the margin. At 12 dB, electrode-motion intervals were below zero for all assignments and seeds, but 13 of 15 did not resolve whether the loss exceeded the 1% margin. The five assignments are alternative permutations of the same recordings, so they do not measure between-session variation.

In the PTB-XL 12 dB recorded-noise × 8-bit analysis, 43 of 45 AUROC interaction intervals included zero. The two intervals excluding zero were both for muscle artifact and one model seed. All 45 macro-F1 intervals included zero. Point-estimate AUROC interactions ranged from −0.071 to +0.199 pp. These are pointwise findings from one test fold and one SNR.

On Ningbo, the mean AUROC interaction was −0.070 pp for baseline wander, −0.030 pp for electrode motion, and −0.088 pp for muscle artifact. Seventeen of 45 seed-by-assignment intervals excluded zero, all with negative estimates, but all 45 remained inside the approximately 0.85 pp margin. The largest noise-only loss was 0.763 pp for electrode motion; the extra 8-bit quantization effect in that condition was 0.049 pp. The combination of frozen PTB-XL models and mapped Ningbo labels limits the interpretation of this external check.

![Classifier AUROC response to three recorded-noise sources across pooled SNR levels.](../figures/recorded_noise_snr_assignment_robustness.png)

*Figure 5. Points average five window assignments and bars show their minimum-to-maximum range, not confidence intervals. The same three NSTDB recordings are reused across assignments.*

![Patient-bootstrap macro-AUROC interaction between recorded noise and 8-bit quantization on PTB-XL.](../figures/recorded_noise_adc_interaction.png)

*Figure 6. Intervals are paired patient-bootstrap estimates across model seeds and five window assignments; the assignments reuse the same NSTDB recordings.*

### 3.4. Downsampling and the synthetic residual-tone test

Under clean conditions, all 18 comparisons of candidate anti-alias filters with native 100 Hz inputs stayed inside the 1% AUROC margin. All 15 filtered-versus-raw clean comparisons also stayed inside the margin.

With the synthetic 100 µV peak 60 Hz residual present before factor-five downsampling, raw decimation reduced macro AUROC by 3.35–4.73 pp across seeds; all three paired intervals excluded zero. The tested causal filters improved the raw-tone result by 2.93–4.80 pp, and improved it by 2.93–4.78 pp relative to the native-100-Hz tone condition. Their measured 60 Hz attenuation in this simulation was 8.23–30.10 dB, while the gain change at 10 Hz was at most 0.016 dB. These results show a risk from unfiltered decimation under this synthetic residual. They do not identify an optimal analog filter or show the residual level produced by physical hardware.

### 3.5. Retraining and denoising

Retraining on 1 Hz high-pass signals improved macro AUROC relative to evaluating the clean-trained model on those same filtered inputs for all three seeds in the PTB-XL patient-cluster analysis. The seed-specific AUROC gains were 1.29–2.48 pp, and all three 95% intervals were above zero. The recovery signal was smaller on the Ningbo subset: the frozen PTB-XL retrained models exceeded the fixed clean-trained model by 0.57–1.20 pp across seeds, with all three intervals above zero. This comparison still uses a single lead and mapped labels.

The denoiser's mean seed-specific recovery was 0.560 of the clean-to-corrupted AUROC gap. Its 95% patient-bootstrap interval was 0.328–0.747, so the interval includes the pilot threshold of 0.5. Mean AUROC improved by 0.882 pp over raw 1 Hz high-pass input, but denoised macro F1 was 2.345 pp below clean. This is a mixed pilot result, not confirmation that a small denoiser recovers most of the loss.

![Patient-bootstrap intervals for the 1 Hz high-pass denoiser pilot.](../figures/denoiser_patient_ci.png)

*Figure 7. Paired differences and 95% intervals use 10,000 patient-bootstrap draws over the 1,877 fold-10 patients. The right panel compares recovery with the 50% pilot threshold.*

### 3.6. Analog CMRR versus digital notch filtering

With the 100 mV peak, 60 Hz common-mode input, 99 kΩ mismatch, and 8-bit, ±5 mV ADC held fixed, the digital-notch condition had macro AUROC 0.85255, 0.85242, and 0.85224 for seeds 0, 1, and 2. The 80 dB analog CMRR condition scored 0.85237, 0.85113, and 0.85129. The paired digital-notch-minus-80 dB differences were:

| Model seed | Digital notch minus 80 dB CMRR, pp (95% CI) |
|---:|---:|
| 0 | +0.017 (-0.124, +0.156) |
| 1 | +0.129 (-0.014, +0.277) |
| 2 | +0.095 (-0.046, +0.234) |

All three intervals include zero and fit within the relative 1% margin (about ±0.85 pp at these baseline scores). This is no detected difference within the project's engineering margin for this one simulated condition, not formal equivalence. Increasing CMRR from 60 to 80 dB improved AUROC over 60 dB by 4.96, 11.90, and 5.98 pp; each paired interval was above zero. The mean fitted 60 Hz residual was 109.9 µV peak at 60 dB CMRR, 20.0 µV at 80 dB, and 1.87 µV after the digital notch. No condition clipped. The run used the same 2,158 fold-10 records and 1,877 patient clusters for all three seeds.

The reproducibility config, aggregate results, prediction hashes, and figure are recorded in [experiment PR #33](https://github.com/eknoorahluwalia1/AFE-Autopsy-research/pull/33). The comparison only measures classifier scores for this simulated input; it does not measure the relative cost, area, or energy of either implementation.

### 3.7. Sensitivity to notch-frequency offset

The follow-up tested actual common-mode tone frequencies of 49, 50, 51, 59, 60, and 61 Hz. At each frequency, the nominally matched notch (50 Hz for 49–51 Hz, 60 Hz for 59–61 Hz) was compared with 80 dB analog CMRR under the same tone. The table reports notch-minus-analog macro AUROC in percentage points, separately for each fixed model seed.

| Actual tone | Notch center | Seed 0 (95% CI, pp) | Seed 1 (95% CI, pp) | Seed 2 (95% CI, pp) |
|---:|---:|---:|---:|---:|
| 49 Hz | 50 Hz | -2.29 [-2.79, -1.79] | -3.56 [-4.28, -2.89] | -2.27 [-2.83, -1.73] |
| 50 Hz | 50 Hz | +0.05 [-0.08, +0.18] | -0.04 [-0.17, +0.09] | +0.05 [-0.08, +0.18] |
| 51 Hz | 50 Hz | -2.25 [-2.76, -1.76] | -3.64 [-4.37, -2.95] | -2.25 [-2.84, -1.70] |
| 59 Hz | 60 Hz | -2.69 [-3.27, -2.13] | -4.53 [-5.36, -3.75] | -2.74 [-3.36, -2.16] |
| 60 Hz | 60 Hz | +0.02 [-0.13, +0.16] | +0.13 [-0.01, +0.27] | +0.10 [-0.04, +0.24] |
| 61 Hz | 60 Hz | -2.69 [-3.29, -2.12] | -5.01 [-5.86, -4.18] | -2.92 [-3.55, -2.32] |

At the exact 50 and 60 Hz tones, all six seed-specific intervals fit within the approximate ±0.85 pp margin. With a 1 Hz offset, all 12 seed-frequency intervals fell below zero and outside the margin; the point estimates ranged from 2.25 to 5.01 pp lower than 80 dB analog CMRR. These contrasts are pointwise and unadjusted. The exact 60 Hz point metrics reproduce the earlier comparison in PR #33; the bootstrap intervals differ because this follow-up used a separate bootstrap seed. The run configuration, aggregate results, and prediction hashes are in [experiment PR #34](https://github.com/eknoorahluwalia1/AFE-Autopsy-research/pull/34).

![Notch-minus-80 dB analog macro-AUROC differences across actual tone frequencies.](../figures/cmrr_notch_frequency_sensitivity.png)

*Figure 8. Points show the nominal 50 or 60 Hz notch compared with 80 dB analog CMRR at the same tone. Bars are pointwise paired patient-bootstrap intervals; they are not adjusted for multiple comparisons. Shading shows the approximate ±1% AUROC margin. The 49/51 and 59/61 Hz tones are synthetic frequency offsets.*

### 3.8. Standalone notch effects on recorded references

This follow-up applied a causal 50 or 60 Hz notch to the same-quantized PTB-XL fold-10 references without adding a synthetic mains tone. It compared each filtered condition with the no-notch 8-bit reference on the same 2,158 records and 1,877 patient clusters. The table reports notch-minus-reference macro AUROC changes and pointwise 95% paired patient-cluster intervals. Macro-F1 changes are point estimates.

| Notch | Seed 0: AUROC delta (95% CI, pp) | Seed 1: AUROC delta (95% CI, pp) | Seed 2: AUROC delta (95% CI, pp) | Macro-F1 delta range (pp) |
|---:|---:|---:|---:|---:|
| 50 Hz | +0.006 [-0.044, +0.056] | -0.001 [-0.058, +0.055] | +0.051 [-0.007, +0.107] | -0.144 to -0.067 |
| 60 Hz | +0.001 [-0.039, +0.042] | -0.038 [-0.084, +0.008] | +0.058 [+0.007, +0.108] | -0.375 to +0.086 |

All three 50 Hz AUROC intervals include zero. Two of the three 60 Hz intervals include zero; the remaining interval is a small positive estimate for seed 2. The six intervals are exploratory and unadjusted, and the three seeds share the same patients. The point estimates do not show a consistent AUROC benefit. The maximum absolute macro-F1 change was below 0.4 pp. No condition clipped.

The mean per-record RMS waveform difference from the same-quantized control was 4.14 µV for the 50 Hz notch and 3.26 µV for the 60 Hz notch. The recorded references can contain unknown mains interference, so these changes cannot be interpreted as ECG-content loss alone or as evidence that the notch removed real-world mains noise.

![Standalone 50 and 60 Hz notch effects on the PTB-XL reference signals.](../figures/cmrr_notch_reference_filter_effect.png)

*Figure 9. Deltas are notch minus same-quantized no-notch reference. Bars show pointwise 95% patient-cluster intervals for AUROC; macro F1 is shown as point estimates only. The intervals are unadjusted, and PTB-XL recordings are not certified mains-free.*

The run configuration, aggregate results, comparison table, and prediction hashes are recorded in [experiment PR #35](https://github.com/eknoorahluwalia1/AFE-Autopsy-research/pull/35).

### 3.9. Recorded-noise interaction with the nominal AFE chain

This follow-up evaluated 2,158 PTB-XL fold-10 records from 1,877 patients at a pooled 12 dB SNR. For each of the three NSTDB sources, five window assignments, and three model seeds, we compared the 0.05 Hz high-pass, 150 Hz low-pass, and 8-bit ADC chain effect with recorded noise against its effect on clean inputs. The mean AUROC interaction across the 45 contrasts was +0.056 pp, with point estimates from −0.048 to +0.193 pp. One of 45 paired patient-cluster intervals excluded zero. The full interval endpoint range was −0.266 to +0.396 pp, inside the approximate ±0.853 pp engineering margin. This is not a test of equivalence. The intervals are pointwise and conditional on each assignment and seed.

| Recorded-noise source | Mean interaction (pp) | Point-estimate range across assignments and seeds (pp) | Intervals excluding zero |
|---|---:|---:|---:|
| Baseline wander | +0.061 | −0.048 to +0.193 | 1/15 |
| Electrode motion | +0.067 | −0.035 to +0.125 | 0/15 |
| Muscle artifact | +0.039 | −0.030 to +0.178 | 0/15 |

No ADC clipping occurred, and the largest pooled SNR deviation from 12 dB was 4.63 × 10⁻⁷ dB. Two of 45 secondary macro-F1 intervals excluded zero; these comparisons were unadjusted. Each source's five assignments reuse the same NSTDB recordings, so the assignment ranges are descriptive and do not represent independent noise sessions. The run configuration, aggregate results, and figure are in [experiment PR #36](https://github.com/eknoorahluwalia1/AFE-Autopsy-research/pull/36).

### 3.10. Recorded-noise interaction across high-pass cutoffs

The cutoff follow-up evaluated the same 2,158 records and 1,877 patients at 12 dB for each of the three NSTDB sources, five window assignments, and three model seeds. The 0.05 Hz predictions from PR #36 were reused, and all 45 nominal AUROC point estimates and patient-bootstrap intervals reproduced. The low-pass cutoff remained 150 Hz, and the ADC remained 8-bit over ±5 mV. Each cutoff used 5,000 patient-cluster draws; the same resamples were used for the 0.05 Hz comparison.

| High-pass cutoff (Hz) | Mean interaction (pp) | Point-estimate range across 45 conditions (pp) | Interaction intervals excluding zero | Mean paired change vs 0.05 Hz (pp) | Paired-change point range (pp) | Paired-change intervals excluding zero |
|---:|---:|---:|---:|---:|---:|---:|
| 0.05 | +0.056 | −0.048 to +0.193 | 1/45 | +0.000 | 0.000 to 0.000 | 0/45 |
| 0.5 | −0.002 | −0.335 to +0.251 | 5/45 | −0.058 | −0.459 to +0.240 | 7/45 |
| 0.67 | +0.113 | −0.260 to +0.442 | 9/45 | +0.057 | −0.384 to +0.264 | 2/45 |
| 1.0 | −0.030 | −0.393 to +0.201 | 5/45 | −0.086 | −0.517 to +0.212 | 5/45 |

![Paired recorded-noise AFE interactions across high-pass cutoffs.](../figures/recorded_noise_afe_filter_cutoff_interaction.png)

*Figure 10. Points are mean paired changes across five window assignments and three model seeds. Whiskers span the 15 point estimates for each source and cutoff; they are not confidence intervals. Patient-bootstrap intervals are reported above. The assignments reuse the same NSTDB recordings.*

The interaction estimates varied by source, assignment, and model seed, without a consistent increase or decrease across cutoff. Fourteen of the 135 pointwise paired-change intervals excluded zero; no multiplicity adjustment was applied. The endpoint envelopes for both the interaction and its paired change remained inside ±0.853 pp, the approximate relative 1% margin. This is not a formal equivalence test. No samples clipped, the largest pooled SNR deviation was 4.63 × 10⁻⁷ dB, and all 5,000 bootstrap draws were valid. The assignment ranges remain conditional on permutations of the same three NSTDB recordings. The run note and artifacts are in [experiment PR #37](https://github.com/eknoorahluwalia1/AFE-Autopsy-research/pull/37).

### 3.11. Recorded-noise interaction across low-pass cutoffs

The low-pass follow-up evaluated 40, 100, and 200 Hz against the 150 Hz nominal condition. It held the high-pass at 0.05 Hz, the ADC at 8 bits over ±5 mV, and pooled SNR at 12 dB. The analysis used the same 2,158 fold-10 records, 1,877 patients, three NSTDB sources, five assignments, and three model seeds. Each cutoff had 45 source × assignment × model-seed contrasts and 5,000 patient-cluster bootstrap draws. The 150 Hz AUROC and macro-F1 point estimates and intervals reproduced across all 45 nominal rows. No additional analog noise was added.

| Low-pass cutoff (Hz) | Mean AUROC interaction (pp) | Point-estimate range across 45 conditions (pp) | Interaction intervals excluding zero | Mean paired change vs 150 Hz (pp) | Paired-change intervals excluding zero |
|---:|---:|---:|---:|---:|---:|
| 40 | −0.004 | −0.162 to +0.194 | 1/45 | −0.059 | 3/45 |
| 100 | +0.083 | −0.058 to +0.241 | 4/45 | +0.028 | 4/45 |
| 150 | +0.056 | −0.048 to +0.193 | 1/45 | +0.000 | 0/45 |
| 200 | +0.032 | −0.174 to +0.200 | 1/45 | −0.024 | 2/45 |

![Recorded-noise AFE interaction across low-pass cutoffs.](../figures/recorded_noise_afe_lowpass_cutoff_interaction.png)

*Figure 11. Points are mean paired changes across five window assignments and three model seeds. Whiskers show the range of the 15 point estimates for each source and cutoff, not confidence intervals. Patient-bootstrap intervals are reported above. The assignments reuse the same NSTDB recordings.*

Across 180 AUROC interactions, interval endpoints ranged from −0.352 to +0.462 pp. The 135 nonnominal paired-change endpoints ranged from −0.384 to +0.253 pp. All were inside the approximate ±0.853 pp relative 1% margin, but this is not a formal equivalence test. Seven of 180 interaction intervals and nine of 135 paired-change intervals excluded zero without multiplicity adjustment. Macro-F1 is secondary. Mean interaction was +0.068, +0.238, +0.175, and +0.290 pp at 40, 100, 150, and 200 Hz, respectively; 12 of 180 pointwise intervals excluded zero. Mean paired macro-F1 change versus 150 Hz was −0.107, +0.063, 0.000, and +0.115 pp; four of 135 nonnominal intervals excluded zero. No samples clipped, and the maximum pooled-SNR deviation was 4.63 × 10⁻⁷ dB. The source-wise figure, full aggregate, analysis, and run note are in [experiment PR #38](https://github.com/eknoorahluwalia1/AFE-Autopsy-research/pull/38).

### 3.12. Recorded-noise interaction across pooled SNRs

The nominal chain was evaluated at pooled SNRs of 6, 12, and 18 dB on the same 2,158 fold-10 records from 1,877 patients. Each SNR had 45 source × assignment × model-seed contrasts and 5,000 patient-cluster bootstrap draws per contrast. The 12 dB aggregate reproduced the nominal-chain point estimates and intervals exactly; its raw predictions also matched the recorded-noise robustness run.

| Pooled SNR (dB) | Mean AUROC interaction (pp) | Point-estimate range across 45 conditions (pp) | Interaction intervals excluding zero | Mean paired change vs 12 dB (pp) | Paired-change intervals excluding zero |
|---:|---:|---:|---:|---:|---:|
| 6 | +0.092 | −0.183 to +0.250 | 3/45 | +0.036 | 3/45 |
| 12 | +0.056 | −0.048 to +0.193 | 1/45 | +0.000 | 0/45 |
| 18 | +0.037 | −0.067 to +0.164 | 1/45 | −0.019 | 3/45 |

![Recorded-noise AFE interaction across pooled SNRs.](../figures/recorded_noise_afe_snr_interaction.png)

*Figure 12. Points are mean paired AUROC interactions across five window assignments and three model seeds. Whiskers show the range across the five assignments, not confidence intervals. Patient-bootstrap intervals are reported above. The assignments reuse the same NSTDB recordings.*

Across all 135 interaction intervals, endpoints ranged from −0.440 to +0.522 pp. Across the 90 nonnominal paired changes, endpoints ranged from −0.481 to +0.478 pp. All stayed inside the approximate ±0.853 pp relative 1% margin, but this is not a formal equivalence test. Six paired-change intervals excluded zero without multiplicity adjustment. Macro-F1 is secondary: mean interactions were +0.228, +0.175, and +0.130 pp at 6, 12, and 18 dB; five of 135 interaction intervals and five of 90 nonnominal paired-change intervals excluded zero, all without multiplicity adjustment. The maximum SNR deviation was 4.63 × 10⁻⁷ dB, and no samples clipped. The aggregate, analysis, run note, and figure are in [experiment PR #39](https://github.com/eknoorahluwalia1/AFE-Autopsy-research/pull/39).

### 3.13. Recorded-noise interaction across ADC input ranges

The nominal 0.05 Hz high-pass, 150 Hz low-pass, and pooled 12 dB recorded-noise SNR were held fixed while the 8-bit ADC half-range varied across nine settings. The analysis used 2,158 fold-10 records from 1,877 patients, three NSTDB sources, five assignments, and three model seeds. The ±5 mV reference reproduced the preceding AFE aggregate exactly. Each setting had 45 source × assignment × model-seed contrasts with 5,000 paired patient-bootstrap draws.

| ADC half-range (mV) | LSB (µV) | Mean AUROC interaction (pp) | Mean change vs ±5 mV (pp) | Paired-change intervals excluding zero | Intervals not contained in ±0.853 pp |
|---:|---:|---:|---:|---:|---:|
| 0.625 | 4.883 | −0.002 | −0.058 | 5/45 | 0/45 |
| 1 | 7.813 | +0.004 | −0.052 | 1/45 | 0/45 |
| 1.25 | 9.766 | +0.007 | −0.049 | 1/45 | 0/45 |
| 2 | 15.625 | +0.015 | −0.041 | 1/45 | 0/45 |
| 2.5 | 19.531 | −0.010 | −0.065 | 1/45 | 0/45 |
| 5 | 39.063 | +0.056 | +0.000 | 0/45 | 0/45 |
| 10 | 78.125 | +0.138 | +0.082 | 0/45 | 0/45 |
| 20 | 156.250 | +0.782 | +0.726 | 36/45 | 43/45 |
| 40 | 312.500 | +1.021 | +0.966 | 39/45 | 43/45 |

All 270 paired-change intervals from ±0.625 through ±10 mV were contained within the approximate margin. At ±20 and ±40 mV, 43 of 45 intervals at each setting were not contained in it. Neither range clipped. Across the eight nonreference settings, 84 paired-change intervals excluded zero without multiplicity adjustment. The maximum pooled-SNR deviation was 4.63 × 10⁻⁷ dB. Margin containment is not a formal equivalence test.

![Recorded-noise AFE interaction across 8-bit ADC input ranges.](../figures/recorded_noise_afe_adc_range_interaction.png)

*Figure 13. Points average five NSTDB window assignments. Whiskers show assignment min–max, not confidence intervals. Patient-bootstrap intervals are summarized above and in experiment [PR #41](https://github.com/eknoorahluwalia1/AFE-Autopsy-research/pull/41). Selected x ticks are labeled for readability.*

### 3.14. Recorded-noise interaction with added ADC-input noise

Zero-mean Gaussian noise was added immediately before quantization at the nominal 8-bit ±5 mV ADC. The added levels were 0, 1, 4, 16, and 64 µV RMS. The 12 dB recorded-noise target was matched before the added noise, so total ADC-input noise increased at nonzero levels. Each of the 225 source × assignment × model-seed × level rows used 5,000 valid paired patient-bootstrap draws.

| Added input-noise RMS (µV) | Mean AUROC interaction (pp) | Mean change vs 0 µV (pp) | Paired-change intervals excluding zero | Intervals outside ±0.853 pp |
|---:|---:|---:|---:|---:|
| 0 | +0.056 | +0.000 | 0/45 | 0/45 |
| 1 | +0.052 | −0.004 | 2/45 | 0/45 |
| 4 | +0.019 | −0.037 | 5/45 | 0/45 |
| 16 | −0.016 | −0.072 | 3/45 | 0/45 |
| 64 | +0.128 | +0.072 | 8/45 | 0/45 |

All 225 paired-change intervals stayed within the approximate ±0.853 pp margin, while 18 excluded zero without multiplicity adjustment. Five secondary macro-F1 intervals excluded zero, also without adjustment. The zero-added-noise condition reproduced the nominal AFE aggregate exactly; raw predictions were identical across levels, and no samples clipped. The ideal ADC has a 39.06 µV step and 11.28 µV RMS quantization noise. Results are conditional on one generated Gaussian-noise realization and do not model component spectra, electrode impedance, amplifier noise, aliasing, or a measured AFE noise floor. This is not a formal equivalence test.

![Recorded-noise AFE interaction under added ADC-input noise.](../figures/recorded_noise_afe_analog_noise.png)

*Figure 14. Points average five NSTDB window assignments; whiskers show assignment min–max, not confidence intervals. Dotted lines mark the approximate ±0.853 pp margin. The fixed Gaussian-noise realization is a stress model, not a measured component-noise model. See experiment [PR #42](https://github.com/eknoorahluwalia1/AFE-Autopsy-research/pull/42).*

### 3.15. Recorded-noise interaction across classifier families

The comparison used the same PTB-XL fold-10 test records and the nominal 12 dB AFE conditions. The ResNet family averages three fixed seeds. The DSP baseline is one frozen logistic-regression model with 139 features, selected on fold 9. The DSP clean predictions reproduced the saved baseline to 1.67 × 10⁻¹⁶ maximum absolute error, and the ResNet interaction reference reproduced exactly. Each of 15 source × assignment comparisons used 5,000 paired patient-bootstrap draws.

| NSTDB source | Mean ResNet interaction (pp) | Mean DSP interaction (pp) | Mean ResNet minus DSP (pp) |
|---|---:|---:|---:|
| Baseline wander | +0.061 | +0.059 | +0.001 |
| Electrode motion | +0.067 | +0.174 | −0.107 |
| Muscle artifact | +0.039 | +0.111 | −0.072 |

The mean ResNet-minus-DSP difference across the 15 comparisons was −0.059 pp, with point estimates from −0.321 to +0.289 pp. All 15 paired AUROC intervals included zero. One interval, for assignment 20261212 and muscle artifact, extended to −0.869 pp, slightly past the approximate lower margin of −0.853 pp. No paired macro-F1 interval excluded zero. This comparison does not establish equivalence between classifier families: it has one DSP model, three fixed ResNet seeds, and intervals conditional on the models and reused NSTDB recordings.

![Recorded-noise AFE interaction by classifier family.](../figures/recorded_noise_afe_classifier_families.png)

*Figure 15. Top row shows each family's AUROC interaction; bottom row shows the paired ResNet-minus-DSP interaction. Error bars are pointwise paired patient-bootstrap 95% intervals, conditional on fixed models and noise waveforms. The five assignments reuse the same three NSTDB recordings. Dotted lines mark ±0.853 pp. See experiment [PR #43](https://github.com/eknoorahluwalia1/AFE-Autopsy-research/pull/43).*

### 3.16. Age and recorded-sex sensitivity of the CMRR/mismatch contrast

This post hoc analysis compared the severe 16-bit condition (60 dB CMRR, Zb=100 kΩ, Za=1 kΩ) with the 16-bit reference (120 dB, both electrodes 1 kΩ) within age-at-recording and recorded-sex groups. Both conditions used a 100 mV, 60 Hz common-mode input and a ±5 mV ADC range.

Age groups were assigned per ECG record as under 50, 50–64, and 65 years or older. The PTB-XL age=300 privacy code was assigned to the 65+ band. The same patient-cluster resamples were paired across the two conditions and three fixed model seeds within each group; the seed-specific AUROC differences were averaged within each bootstrap draw.

| Recorded sex | Age at recording | Records (patients) | Severe minus reference macro AUROC, pp (95% CI) |
|---|---:|---:|---:|
| Male | <50 | 275 (249) | −6.053 (−9.712, −2.716) |
| Male | 50–64 | 396 (345) | −8.042 (−10.442, −5.696) |
| Male | 65+ | 439 (364) | −8.464 (−10.666, −6.209) |
| Female | <50 | 246 (226) | −4.637 (−9.289, +0.077) |
| Female | 50–64 | 227 (199) | −6.741 (−10.693, −2.921) |
| Female | 65+ | 575 (501) | −6.367 (−7.876, −4.954) |

All six point estimates were negative, and five of the six pointwise 95% intervals were below zero. The female under-50 interval included zero. This analysis estimates the severe-versus-reference difference within each group; it does not formally test whether that difference changes with age or recorded sex. Intervals are unadjusted across groups. Patients can contribute records to multiple age bands. Full analysis details are available in the [run note and figure for draft PR #44](https://github.com/eknoorahluwalia1/AFE-Autopsy-research/pull/44).

### 3.17. Shared resampling across classifier families

We repeated the classifier-family scoring with 5,000 patient-cluster draws shared across all models and all 15 source and assignment conditions. The primary difference is DSP minus the mean ResNet interaction, where the interaction is the chain effect on noisy signals minus the chain effect on clean signals. Each assignment and source had equal weight. The three ResNet scores were averaged within each draw; the DSP model was one fixed fit.

| NSTDB source | DSP minus mean ResNet interaction, pp (95% CI) |
|---|---:|
| Baseline wander | −0.001 (−0.381, +0.371) |
| Electrode motion | +0.107 (−0.299, +0.505) |
| Muscle artifact | +0.072 (−0.345, +0.475) |
| All sources | +0.059 (−0.316, +0.415) |

All 15 individual AUROC and macro-F1 family difference intervals included zero. The all-source macro-F1 difference was +0.139 pp (−0.644, +0.887). Clean macro AUROC was 0.801 for DSP and 0.853 for mean ResNet. The shared draws quantify patient uncertainty for these fixed models and reused noise recordings; they do not establish equivalence or measure variability over model training runs. The 90 point estimates agreed with the earlier analysis to within 2.97 × 10⁻¹⁴ pp.

![Shared patient-bootstrap classifier interactions by noise source.](../figures/recorded_noise_classifier_family_shared.png)

*Figure 16. Bars show pointwise 95% patient-cluster intervals. The right panel uses paired DSP-minus-ResNet differences. See the [shared-bootstrap run](https://github.com/eknoorahluwalia1/AFE-Autopsy-research/pull/47).*

### 3.18. Independent ADC-input noise realizations

Five independent 64 µV RMS Gaussian fields were evaluated against the same
zero-added-noise reference. Each field used the same three fixed ResNet seeds,
three NSTDB sources and five assignments. The change in the recorded-noise-by-AFE
interaction was computed for each of the 225 conditions. The table averages the
45 AUROC changes within each field.

| Gaussian seed | Mean AUROC change (pp) |
|---:|---:|
| 20261215 | +0.0433 |
| 20261216 | −0.0022 |
| 20261217 | +0.0223 |
| 20261218 | +0.0694 |
| 20261219 | +0.0202 |

The mean across fields was +0.0306 pp (95% field t interval −0.0029 to +0.0641), with sample SD
0.0270 pp. The interval has four degrees of
freedom and measures variation over simulated fields. Separately, 32/225
pointwise patient intervals excluded zero and 0/225 had endpoints outside
the approximate ±0.853 pp margin. 26/225 secondary macro-F1 intervals
excluded zero. These intervals are unadjusted and conditional on the fields,
models and reused NSTDB recordings.

![Independent Gaussian-field means and conditional patient intervals.](../figures/recorded_noise_analog_noise_realizations.png)

*Figure 17. Panel A shows means of 45 contrasts per field and the across-field
95% Student-t interval. Panel B shows the range of point estimates and the
outer endpoints of the 45 conditional patient intervals per field. Dotted lines
mark the approximate margin. See the [run note](../notes/runs/2026-12-16-recorded-noise-analog-noise-realizations-results.md).*

### 3.19. Amplifier-input noise before filtering

We added one shared Gaussian field (seed 20261221) on the 1 kHz input grid at 0, 1, 4, 16 and 20 µV RMS. The same field was scaled across levels and used for clean and recorded-noise signals, sources, assignments and models. Noise entered before the causal 0.05 Hz high-pass and 150 Hz low-pass filters. The output was sampled at 500 Hz and quantized to 8 bits over ±5 mV. The recorded noise was matched to 12 dB pooled SNR before adding amplifier noise.

For each source, assignment and model, the interaction for each metric was (chain-noisy minus raw-noisy) minus (chain-clean minus raw-clean). We then subtracted the interaction at 0 µV. The table reports these paired changes in percentage points.

| RMS input noise (µV) | Mean AUROC change (pp) | Range (pp) | AUROC intervals excluding zero | Mean macro-F1 change (pp) |
|---:|---:|---:|---:|---:|
| 0 | +0.000 | +0.000 to +0.000 | 0/45 | +0.000 |
| 1 | +0.023 | −0.030 to +0.078 | 5/45 | +0.057 |
| 4 | −0.035 | −0.112 to +0.058 | 5/45 | −0.017 |
| 16 | −0.007 | −0.118 to +0.125 | 0/45 | −0.114 |
| 20 | −0.028 | −0.162 to +0.101 | 2/45 | −0.213 |

Across the 180 nonzero-level contrasts, 12 pointwise AUROC intervals excluded zero and all were contained within the approximate ±0.853 pp margin. No samples clipped. The largest absolute mean macro-F1 change was −0.213 pp at 20 µV. The intervals used 5,000 paired patient-cluster draws and were not adjusted for multiple comparisons. They condition on one simulated white Gaussian field, the fixed models and reused NSTDB recordings. The RMS is defined before filtering, which changes the noise bandwidth and output RMS. These results do not establish tolerance to a measured amplifier spectrum. See the [run note](../notes/runs/2026-12-16-amplifier-input-noise-results.md).

![Amplifier-input noise interaction changes.](../figures/amplifier_input_noise.png)

*Figure 18. Panel A shows mean paired interaction changes across 45 conditions. Panel B shows ranges of point estimates and pointwise patient-interval endpoints. The same simulated field is shared across levels and conditions. Dotted lines mark the approximate ±0.853 pp margin.*

### 3.20. ADC gain and range under baseline wander

At 12 dB pooled baseline-wander SNR, the same five input-referred 8-bit ADC half-ranges (±1, ±1.25, ±2, ±2.5 and ±5 mV) met the clean-reference margin for every seed on both PTB-XL and Ningbo. At 0 dB, no tested range met this criterion on either cohort. At 12 dB, ±0.5, ±0.625 and ±10 mV had mixed or inconclusive interval classifications, and ±0.0625, ±0.125, ±0.25, ±20 and ±40 mV were below the margin for every seed on both cohorts. The clipped sample fraction fell from 1.33% to 0.36% on PTB-XL and from 1.68% to 0.52% on Ningbo when the half-range increased from ±0.625 to ±1 mV. At ±20 mV there was no clipping, but AUROC fell 3.58–4.67 pp on PTB-XL and 4.32–5.53 pp on Ningbo. At 0 dB, the noisy unquantized reference itself lost 0.62–0.63 pp on PTB-XL and 0.79–1.18 pp on Ningbo. These sweeps characterize one baseline-wander assignment without high-pass filtering. They compare total degradation against the clean reference, whereas Section 3.13 measures change in an interaction relative to the nominal ADC range. See the [PTB-XL run](../notes/runs/2026-12-10-adc-wander-range.md) and [Ningbo replication](../notes/runs/2026-12-10-ningbo-wander-range.md).

## 4. Discussion

The main result is that the classifier did not respond to one generic notion of signal quality. It was relatively insensitive to tested clean-signal ADC quantization down to 8 bits, but it was sensitive to a severe modeled combination of low CMRR and electrode mismatch. It was also sensitive to electrode-motion noise at low SNR, and to a synthetic 60 Hz residual when the 500 Hz signal was decimated without filtering. These findings are conditional on the simulator and this classifier.

Adding the nominal 0.05 Hz high-pass, 150 Hz low-pass, and 8-bit ADC chain produced mean AUROC interactions of +0.092, +0.056, and +0.037 pp at 6, 12, and 18 dB. The high-pass follow-up found small mean paired changes versus nominal (−0.058, +0.057, and −0.086 pp). The low-pass sweep found mean interactions from −0.004 to +0.083 pp across 40–200 Hz. All pointwise AUROC interaction and paired-change interval endpoints stayed inside the approximate 1% margin. These results do not establish equivalence; six of 90 paired SNR-change intervals and nine of 135 low-pass paired-change intervals excluded zero without multiplicity adjustment. They remain conditional on this model, cohort, 8-bit ±5 mV ADC, and the reused NSTDB recordings.

The ADC range sweep found paired-change intervals within the approximate margin through ±10 mV. At ±20 and ±40 mV, 43 of 45 intervals at each range were not contained in the margin despite zero clipping. The added-noise stress test kept every interval within the margin, but its single Gaussian realization does not represent component noise; 18 paired intervals excluded zero without multiplicity adjustment. The ResNet-minus-DSP comparison averaged −0.059 pp in the original analysis. The shared-draw reanalysis gave DSP-minus-ResNet +0.059 pp (−0.316 to +0.415); all 15 individual intervals included zero. The independent-field follow-up gave +0.0306 pp (95% field t interval −0.0029 to +0.0641). It used the same cohort and recorded artifacts. These comparisons remain conditional on the selected signal models, fixed classifiers, and test fold.

At exact 50 and 60 Hz tones, the fixed post-ADC notch and 80 dB CMRR upgrade produced AUROC differences inside the project's 1% engineering margin. The 1 Hz offset follow-up found lower scores for the fixed notch at every tested detuned frequency and seed. This suggests sensitivity to frequency setting in this synthetic Q=30 case. It does not test frequency tracking, realistic mains drift, or effects on diagnostic waveform features. The comparison also lacks the hardware and processor costs needed to answer which choice is cheaper overall.

Applying the notches to recorded references without a synthetic tone produced small, seed-variable classification changes. That result is hard to interpret because the recordings may already contain mains interference. The run does not separate removal of that interference from attenuation of ECG content and does not establish that a fixed notch preserves diagnostic features.

The CMRR-by-mismatch-by-ADC follow-up separates overall analog loss from the ADC interaction. At 16 bits, the severe simulated condition had several percentage points lower AUROC than the reference condition, but the predeclared 8-bit versus 16-bit difference-in-differences stayed near zero and all three intervals included zero. This does not establish equivalence or mean that severe analog settings are harmless. It means this run did not detect a change in the 8-bit penalty under the severe condition. The positive 6-bit contrast is exploratory and could reflect a floor effect.

The sampling result has a practical interpretation: reducing sample rate can be inexpensive in data rate, but decimation should be treated as a filtering operation. A digital low-pass sensitivity sweep at a fixed 500 Hz output does not answer whether out-of-band energy will alias into a 100 Hz stream. The separate anti-alias test addresses that mechanism, although its tone amplitude was synthetic.

The baseline-wander sweeps replicated a bounded input-range region at 12 dB in both cohorts. At 0 dB, the recorded artifact itself limited the clean-reference comparison. The prefilter amplifier-noise experiment found small interaction changes across the tested levels, conditional on one white-noise field.

The ADC sweep supports 8-bit quantization under a ±5 mV input range for this one-lead task. The extra 7-bit test is useful because its point estimates alone would suggest a lower resolution might work, while its uncertainty intervals do not consistently meet the margin. Neither result includes front-end noise, drift, electrode offsets, clipping under a broader population, ADC nonlinearity, or device-specific power measurements. The modeled CMRR result also shows that a nominal resolution number does not summarize all acquisition risks.

The external analysis is a useful check, but it is not a new-model validation study. The Ningbo cohort was filtered to records with one of five approximate mapped labels, and the PTB-XL models were frozen. In particular, only 165 retained records had an MI label. Macro-AUROC gives that class equal weight to classes with many more positives. The result should be read as transfer evidence for the tested subset and label mapping.

The project question originally included the cheapest complete AFE that stayed close to clean performance. The experiments do not answer that question yet. The ADC analysis compares bit rate and a relative conversion-energy index. A separate price shortlist uses dated one-piece component prices. Neither includes a measured AFE, complete bill of materials, system power, area, or verified analog performance. The results therefore support design constraints to test in hardware, not a bill-of-materials recommendation.

## 5. Limitations

This study has several limits that affect how far the conclusions can be generalized.

1. The principal classifier experiments use one ECG lead, one official PTB-XL test fold, and three model seeds. The patient bootstrap estimates uncertainty over patients represented by that fold, conditional on its model, labels, and input conditions. It does not replace new acquisition sites or test splits. Most experiments were not stratified by age or recorded sex. The exploratory CMRR follow-up includes one severe-versus-reference contrast in six groups, with unadjusted pointwise intervals and no formal subgroup-by-condition test.
2. The AFE is simulated. The electrode divider, CMRR response, filter behavior, and equivalent residual tone were not validated against built hardware. We did not measure power, area, price for a complete circuit, or performance on a wearable device.
3. The artifact bank contains three NSTDB recordings. Reassigning their windows does not create independent noise recordings. The pooled SNR does not fix every ECG's individual SNR. The filter/ADC interaction follow-ups covered high-pass cutoffs from 0.05 to 1.0 Hz and low-pass cutoffs from 40 to 200 Hz, with the other filter held at its nominal value. The SNR follow-up used pooled 6, 12, and 18 dB on the nominal chain. The endpoints for these filter-cutoff and SNR sweeps stayed inside the approximate 1% margin, but six of 90 nonnominal SNR-change and nine of 135 low-pass paired-change intervals excluded zero without adjustment. The ADC half-range comparison found 43/45 paired-change intervals outside the margin at each of ±20 and ±40 mV. The original added-noise sweep used one Gaussian realization. The follow-up used five independent fields at 64 µV, but these do not model measured component noise or supply independent NSTDB sessions. The prefilter amplifier-noise experiment used one additional white Gaussian field and the baseline-wander gain sweep used one window assignment. These intervals are not formal equivalence tests.
4. Ningbo labels were constructed from public challenge mappings. The models were frozen from PTB-XL, and the retained cohort is an annotated subset rather than an unselected clinical population.
5. The relative 1% AUROC margin is an engineering rule. It has not been tied to clinical outcomes or a user requirement. Most intervals are pointwise with no correction across the many exploratory contrasts.
6. The denoiser, 7-bit ADC, and severe CMRR comparisons remain inconclusive or mixed. The primary 8-bit versus 16-bit CMRR interaction intervals include zero; the positive 6-bit interaction is secondary and unadjusted. The study should report these results as such rather than selecting only favorable point estimates.
7. The analog CMRR versus digital notch comparison tests six synthetic single-tone frequencies, one common-mode amplitude, one mismatch, one lead, and one fold. It does not test realistic frequency drift or adaptive tracking. The standalone notch analysis uses recorded PTB-XL references that are not certified mains-free, so it cannot separate artifact removal from attenuation of ECG content. Neither analysis establishes diagnostic waveform effects near the notch band. The study does not measure component cost, board area, analog power, or digital compute energy.

## 6. Data, code, and declarations

**Data availability:** PTB-XL v1.0.3, the ECG Arrhythmia/Ningbo dataset, and MIT-BIH NSTDB are available through PhysioNet under their dataset terms [2, 3, 5, 11, 12]. This study does not redistribute source recordings.

**Code availability:** Analysis scripts, configurations, run notes, and result summaries are maintained in the [AFE-Autopsy-research repository](https://github.com/eknoorahluwalia1/AFE-Autopsy-research). This integration draft includes the experiment summaries and scripts listed in [the publication checklist](README.md). The underlying experiment PRs still need review and merge, followed by a frozen release. A versioned archival release and permanent code DOI have not yet been created.

**Ethics and consent:** The analysis used existing public datasets and did not recruit participants or collect new signals. The team should confirm any institutional determination and the target venue's required ethics wording before submission.

**Funding, conflicts of interest, and author contributions:** To be completed by the project team.

## References

1. Wagner P, Strodthoff N, Bousseljot RD, Kreiseler D, Lunze FI, Samek W, Schaeffter T. PTB-XL, a large publicly available electrocardiography dataset. *Scientific Data*. 2020;7:154. [doi:10.1038/s41597-020-0495-6](https://doi.org/10.1038/s41597-020-0495-6).
2. Wagner P, Strodthoff N, Bousseljot RD, et al. PTB-XL, a large publicly available electrocardiography dataset, version 1.0.3. PhysioNet. [doi:10.13026/kfzx-aw45](https://doi.org/10.13026/kfzx-aw45).
3. Moody GB, Muldrow WE, Mark RG. A noise stress test for arrhythmia detectors. *Computers in Cardiology*. 1984;11:381–384. See also the [MIT-BIH Noise Stress Test Database](https://physionet.org/content/nstdb/1.0.0/).
4. Zheng J, Zhang J, Danioko S, Yao H, Guo H, Rakovski C. A 12-lead electrocardiogram database for arrhythmia research covering more than 10,000 patients. *Scientific Data*. 2020;7:48. [doi:10.1038/s41597-020-0386-x](https://doi.org/10.1038/s41597-020-0386-x).
5. Zheng J, Guo H, Chu H. ECG Arrhythmia, version 1.0.0. PhysioNet. [doi:10.13026/wgex-er52](https://doi.org/10.13026/wgex-er52).
6. Pan J, Tompkins WJ. A real-time QRS detection algorithm. *IEEE Transactions on Biomedical Engineering*. 1985;32(3):230–236. [doi:10.1109/TBME.1985.325532](https://doi.org/10.1109/TBME.1985.325532).
7. Reyna MA, Sadr N, Perez Alday EA, et al. Will Two Do? Varying Dimensions in Electrocardiography: The PhysioNet/Computing in Cardiology Challenge 2021. *Computing in Cardiology*. 2021;48. [doi:10.22489/CinC.2021.134](https://doi.org/10.22489/CinC.2021.134).
8. Freedman C, Hassan SZ, Alvarez M, et al. Sampling frequency has architecture-dependent effects on electrocardiogram deep learning classification: convolutional neural networks are robust, whereas transformers benefit modestly. *Heart Rhythm*. 2026. [doi:10.1016/j.hrthm.2026.07.045](https://doi.org/10.1016/j.hrthm.2026.07.045).
9. Yanık H. Homeostasis-inspired, quality-adaptive preprocessing for multi-label ECG diagnosis: a pre-registered multi-objective evolutionary study with negative findings and falsifiable design principles. *Biomimetics*. 2026;11(10):744. [doi:10.3390/biomimetics11100744](https://doi.org/10.3390/biomimetics11100744).

---
**Internal review note:** This draft is scoped as simulation-only because the project has no physical AFE measurements. Before submission, the team still needs to confirm author names/order and affiliations, choose a venue, complete funding and contribution declarations, review the final merged experiment artifacts, and create a versioned code/data archive.

10. Zheng J, Chu H, Struppa D, et al. Optimal multi-stage arrhythmia classification approach. *Scientific Reports*. 2020;10:2898. [doi:10.1038/s41598-020-59821-7](https://doi.org/10.1038/s41598-020-59821-7).
11. Pollard T, Moody BE, Lehman LWH, et al. PhysioNet as a global platform for biomedical research. *Nature Health*. 2026;1:792–795. [doi:10.1038/s44360-026-00096-z](https://doi.org/10.1038/s44360-026-00096-z).
12. Goldberger AL, Amaral LAN, Glass L, et al. PhysioBank, PhysioToolkit, and PhysioNet: components of a new research resource for complex physiologic signals. *Circulation*. 2000;101:e215–e220. [doi:10.1161/01.CIR.101.23.e215](https://doi.org/10.1161/01.CIR.101.23.e215).
