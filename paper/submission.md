# Simulation-Based Robustness of an ECG Acquisition Front End for Fixed Classifiers

**Authors and affiliations:** Pending confirmation from the project team.

## Abstract

**Objective.** We tested how selected simulated ECG acquisition effects change the performance of fixed classifiers, and compared analog common-mode rejection with a digital notch.

**Methods.** Three single-lead ResNet checkpoints were evaluated on PTB-XL fold 10 (2,158 records from 1,877 patients). We used paired patient-cluster bootstrap intervals and a relative 1% macro-AUROC engineering margin. Selected comparisons used a mapped Ningbo cohort and a frozen DSP classifier. Recorded noise came from three MIT-BIH Noise Stress Test Database recordings.

**Results.** An 8-bit, ±5 mV ideal quantizer stayed within the margin at 100 and 500 Hz. Six-bit results fell below it, while 7-bit intervals were inconclusive for some seeds. A simulated 60 Hz common-mode input at 60 dB CMRR and 99 kΩ mismatch reduced AUROC by 5.38–6.05 percentage points. Unfiltered decimation of a synthetic 60 Hz residual reduced AUROC by 3.35–4.73 points. A fixed notch with 1 Hz detuning scored 2.25–5.01 points below 80 dB analog CMRR. Recorded-noise interactions were small at the nominal chain, while wide ADC ranges had larger paired changes. At 1–20 µV RMS before filtering, all 180 nonzero-level paired AUROC-change intervals remained within the approximate margin. At 12 dB pooled baseline-wander SNR, the same five input-referred 8-bit ADC half-ranges (±1, ±1.25, ±2, ±2.5 and ±5 mV) met the clean-reference margin for every seed on both PTB-XL and Ningbo. At 0 dB, no tested range met this criterion on either cohort.

**Conclusion.** The simulated conditions identify acquisition choices worth testing in hardware. The results do not establish clinical equivalence or a lowest-cost complete AFE.

## 1. Introduction

ECG classifiers receive signals after acquisition, filtering, sampling and quantization. Electrode mismatch can convert common-mode interference into a differential signal. A high-pass filter can change waveform shape, and unfiltered downsampling can alias residual interference. The effect on classification depends on the input, the acquisition settings and the trained model.

We asked which tested effects changed fixed-model performance, which ADC settings stayed close to clean performance, and how a digital notch compared with an analog CMRR change. Prior work has studied architecture-dependent effects of ECG sampling [8] and quality-adaptive preprocessing [9]. Here we tested selected signal-chain effects with a common set of paired inputs. The extended report and run notes give the complete sweeps and secondary analyses.

## 2. Methods

### 2.1. Data and models

We used PTB-XL v1.0.3 [1, 2], retaining 21,388 records with at least one of five diagnostic superclasses: NORM, MI, STTC, CD and HYP. The official test fold contained 2,158 lead-II records from 1,877 patients. Each record lasted 10 seconds. We trained on folds 1–8, selected on fold 9 and evaluated on fold 10. The 100 Hz and 500 Hz models used the corresponding PTB-XL waveforms and were trained separately.

The ResNet had a 32-channel stem, residual stages with 32, 64 and 128 channels, global average pooling, dropout and five output logits. We used AdamW, weighted binary cross-entropy, learning rate 0.001, weight decay 0.0001, batch size 32, up to 20 epochs and patience 5. The three seeds were 0, 1 and 2. A deterministic DSP baseline used a Pan–Tompkins-style feature extractor [6] and logistic regression selected on fold 9. Most tests kept the clean-trained models fixed. The separate high-pass retraining and denoiser pilots used training folds 1–8 and validation fold 9.

The external analysis used lead II from the Ningbo First Hospital subset of ECG Arrhythmia v1.0.0 [4, 5, 10]. Challenge mappings [7] gave approximate superclass labels. We retained 16,787 records with at least one mapped target. Models and thresholds stayed frozen from PTB-XL. The subset and label mapping limit transfer claims.

### 2.2. Simulation and comparisons

The simulator used a simplified resistive electrode divider and a scalar CMRR term. The main mismatch grid used 60, 80, 100 and 120 dB CMRR, with one electrode at 1 kΩ and the other at 1, 10 or 100 kΩ. The simulated common-mode sinusoid was 100 mV peak at 60 Hz. A follow-up crossed the same grid with 6-, 8- and 16-bit ADCs. Its primary contrast was the change in the 8-minus-16-bit AUROC gap between severe and reference analog settings.

Ideal uniform quantizers used a ±5 mV input-referred half-range. We tested 6, 8, 10, 12 and 16 bits at 100 and 500 Hz and then tested 7 bits separately. The ADC cost curves used bit rate and a relative conversion-energy proxy. We did not measure power or calculate a complete board cost. A separate range sweep varied the 8-bit half-range from ±0.625 to ±40 mV.

For downsampling, 500 Hz signals were decimated by five, with or without a causal Butterworth low-pass filter. We tested 35 Hz order 4, 40 Hz orders 2, 4 and 8, and 45 Hz order 4. A synthetic 60 Hz tone of 100 µV peak was added before decimation. Filter states started at zero for each record. A separate comparison tested a causal post-ADC notch (Q=30) against 80 dB analog CMRR at 49–51 and 59–61 Hz. The notch was centered at 50 or 60 Hz. Another test applied notches to recorded references without a synthetic tone.

NSTDB baseline wander, electrode motion and muscle artifact were divided into 10-second windows, resampled to 500 Hz and assigned to ECGs in five shuffled passes [3]. The passes reused the same three recordings. We scaled the windows to pooled SNRs of 6, 12 or 18 dB using mean-centered ECG power. Individual records could have different SNRs.

The nominal AFE chain interpolated to 1 kHz, applied a first-order 0.05 Hz high-pass and second-order 150 Hz low-pass, sampled at 500 Hz and quantized to 8 bits over ±5 mV. The interaction was the chain effect with recorded noise minus the chain effect without it. Follow-ups varied the high-pass, low-pass, SNR, ADC range and added noise. One study added Gaussian noise at the ADC input, and a repeat used five independent 64 µV fields. The amplifier-input study added one Gaussian field at 0, 1, 4, 16 and 20 µV RMS on the 1 kHz grid before filtering. RMS refers to the input grid. A separate gain/range sweep used 13 distinct input-referred half-ranges, 12 and 0 dB pooled baseline wander, and 4,000 patient-bootstrap draws per contrast against clean unquantized inputs on PTB-XL and Ningbo.

### 2.3. Metrics and uncertainty

Macro AUROC was primary. Macro F1 used a fixed 0.5 threshold. The engineering margin was 1% of clean macro AUROC, approximately ±0.853 percentage points (pp) at these baselines. It has no established link to clinical outcomes.

Paired bootstrap draws sampled patients with replacement and retained all their records. Each contrast used the same draw on both sides. Most follow-ups used 5,000 draws, with 10,000 for the ADC and notch comparisons and 4,000 for the primary CMRR-by-ADC contrast. The three model seeds share the test patients. Intervals are pointwise and unadjusted for multiple comparisons. The independent-field analysis used a separate Student-t interval across five field means.

## 3. Results

### 3.1. Quantization and analog mismatch

At 500 Hz, clean ResNet macro AUROC averaged 0.8533 and macro F1 averaged 0.6309. At 100 Hz the corresponding means were 0.8518 and 0.6236. The DSP baseline scored 0.8009 and 0.5802 at 500 Hz.

![Clean classifier performance.](../figures/ptbxl_fold10_baseline_comparison.png)

*Figure 1. Clean macro and per-class scores. Bars show variation across the three ResNet training seeds. DSP is one deterministic fit.*

Eight bits was the lowest tested resolution with every seed-specific interval inside the margin at both sampling rates. Six-bit intervals were below the margin. The 7-bit point estimates were within the margin, but intervals were inconclusive for one of three seeds at 100 Hz and two of three at 500 Hz. On the mapped Ningbo subset, the 8-bit intervals were inside the margin and the 6-bit intervals were below it.

![ADC performance and cost proxies.](../figures/ptbxl_adc_bit_depth_cost_frontier.png)

*Figure 2. ADC classification scores and modeled cost proxies. The energy index assumes conversion energy doubles per added bit.*

At 60 dB CMRR and 99 kΩ mismatch, the simulated common-mode input reduced AUROC by 5.38–6.05 pp across seeds. Only one of three paired intervals supported a larger loss than the 6-bit ADC condition. The primary 8-versus-16-bit interaction intervals all included zero. An exploratory 6-bit interaction was positive, possibly reflecting a floor effect after the larger analog loss.

![CMRR and mismatch results.](../figures/ptbxl_cmrr_mismatch_100mv.png)

*Figure 3. Loss across modeled CMRR and impedance mismatch settings. Each panel uses a fixed model seed.*

### 3.2. Filtering and digital alternatives

Unfiltered decimation with the synthetic 60 Hz tone reduced AUROC by 3.35–4.73 pp relative to raw clean decimation. The tested causal filters improved the tone-plus-raw result by 2.93–4.80 pp. Their simulated 60 Hz attenuation ranged from 8.23 to 30.10 dB. Clean filtered comparisons remained inside the engineering margin.

![Anti-alias comparison.](../figures/antialias_classifier.png)

*Figure 4. Paired performance comparisons for downsampling with and without the synthetic residual tone. Intervals are conditional on the fixed models.*

At exact 50 and 60 Hz, notch-minus-80 dB CMRR intervals included zero and fit within the approximate margin. At 1 Hz detuning, all 12 seed-frequency intervals fell below zero and outside the margin. The notch scored 2.25–5.01 pp lower. Applying a notch to recorded references without adding a tone produced small, variable changes. Those recordings may already contain mains interference.

![Notch sensitivity to frequency offset.](../figures/cmrr_notch_frequency_sensitivity.png)

*Figure 5. Notch-minus-analog AUROC differences for synthetic tone frequencies. Bars are pointwise paired patient intervals.*

High-pass cutoffs of 0.5, 0.67 and 1.0 Hz reduced mean AUROC by 0.41, 0.76 and 1.59 pp. Retraining on the 1 Hz condition improved AUROC over fixed-model evaluation by 1.29–2.48 pp. The denoiser recovered an estimated 56% of the gap, with a 95% interval of 32.8–74.7%. Its macro F1 remained 2.345 pp below clean. The pilot did not establish the 50% recovery threshold.

### 3.3. Recorded artifacts and the AFE

At 6 dB pooled SNR, all 15 electrode-motion comparisons were below the margin. At 18 dB, all source-by-assignment intervals stayed within it. At 12 dB, the nominal chain's mean AUROC interaction was +0.056 pp across the 45 source, assignment and model combinations. One of 45 pointwise intervals excluded zero. No samples clipped.

![Recorded noise at different pooled SNRs.](../figures/recorded_noise_snr_assignment_robustness.png)

*Figure 6. Recorded-artifact response across pooled SNRs. Bars show the range across five assignments of the same three recordings.*

High-pass, low-pass and SNR follow-ups had paired-change interval endpoints inside the approximate margin. The ±20 and ±40 mV ADC settings each had 43 of 45 paired-change intervals not contained in it, with no clipping. The wider range increased the quantization step. The result applies to this ideal quantizer and cohort.

![ADC range and recorded-noise interaction.](../figures/recorded_noise_afe_adc_range_interaction.png)

*Figure 7. Mean recorded-noise interaction across ADC half-ranges. The full report gives the pointwise patient intervals.*

The original added ADC-input noise sweep kept all paired-change intervals inside the margin. Five independent 64 µV fields gave a mean change of +0.0306 pp, with a 95% field t interval of −0.0029 to +0.0641. This interval measures simulated-field variation. The separate patient intervals are conditional on the field and recordings. The shared-draw DSP-minus-ResNet interaction was +0.059 pp (95% patient interval −0.316 to +0.415). All 15 individual AUROC intervals included zero.

![Classifier-family comparison.](../figures/recorded_noise_classifier_family_shared.png)

*Figure 8. Shared patient resamples for the fixed DSP and ResNet comparisons. The right panel shows paired DSP-minus-ResNet differences.*

At 1, 4, 16 and 20 µV RMS before filtering, mean AUROC interaction changes were +0.023, −0.035, −0.007, −0.028 pp respectively. All 180 nonzero-level intervals were inside the approximate margin; 12 excluded zero in pointwise comparisons. No samples clipped. The single field limits inference to this simulated stress.

At 12 dB pooled baseline-wander SNR, the same five input-referred 8-bit ADC half-ranges (±1, ±1.25, ±2, ±2.5 and ±5 mV) met the clean-reference margin for every seed on both PTB-XL and Ningbo. At 0 dB, no tested range met this criterion on either cohort. The 12 dB ±20 mV setting caused 3.58–4.67 pp loss on PTB-XL and 4.32–5.53 pp on Ningbo despite no clipping. These ranges were tested without high-pass filtering using a single window assignment.

![Amplifier-input noise sensitivity.](../figures/amplifier_input_noise.png)

*Figure 9. Mean interaction changes and the range of pointwise patient-interval endpoints across 45 conditions per level. Noise enters before the filters on the 1 kHz grid.*

### 3.4. Subgroup check

The post hoc severe-versus-reference CMRR comparison was negative in all six age and recorded-sex groups. Five of six pointwise intervals excluded zero. Patients could contribute records to more than one age group. We did not test effect modification. The full report gives group counts and intervals.

## 4. Discussion

The 8-bit result depends on the ±5 mV range and the fixed lead-II classifiers. The wide-range sweep shows why bit count alone is insufficient. Severe modeled common-mode leakage and unfiltered decimation of a residual tone caused larger changes under the tested conditions. A fixed notch was sensitive to a synthetic 1 Hz frequency offset. Adaptive tracking and realistic mains drift remain untested.

The recorded-artifact results reuse three noise recordings. The five assignments are not independent sessions. The mapped Ningbo analysis gives a limited external check, with few MI positives and approximate labels. The shared classifier comparison and independent Gaussian fields address different sources of variation. The intervals do not establish equivalence.

The AFE uses simplified impedance, CMRR, filters and ideal quantization. The Gaussian noise is white on a finite grid and has no measured component spectrum. The model omits electrode offsets, nonlinearities and hardware drift. We have no built circuit, measured board power, area or complete bill of materials. The cost proxy can guide a hardware comparison, but it cannot identify the cheapest complete design.

## 5. Data and code availability

PTB-XL v1.0.3, ECG Arrhythmia v1.0.0 and NSTDB v1.0.0 are available through PhysioNet [2, 3, 5, 11, 12]. The release tree contains aggregate results and cohort fingerprints. Source recordings and per-record predictions are excluded from the release snapshot. Some earlier Git commits contain prediction archives. The repository contains scripts, configs, run notes and reproduction instructions. A permanent archive identifier remains to be assigned after the release is approved.

## 6. Declarations

**Ethics and consent.** This study used existing public datasets and did not recruit participants. The project team must confirm the institution's determination and the journal's required wording.

**Funding, conflicts of interest and author contributions.** Pending confirmation from the project team.

## References

1. Wagner P, Strodthoff N, Bousseljot RD, et al. PTB-XL, a large publicly available electrocardiography dataset. *Scientific Data*. 2020;7:154. [doi:10.1038/s41597-020-0495-6](https://doi.org/10.1038/s41597-020-0495-6).
2. Wagner P, Strodthoff N, Bousseljot RD, et al. PTB-XL, version 1.0.3. PhysioNet. [doi:10.13026/kfzx-aw45](https://doi.org/10.13026/kfzx-aw45).
3. Moody GB, Muldrow WE, Mark RG. A noise stress test for arrhythmia detectors. *Computers in Cardiology*. 1984;11:381–384. [NSTDB v1.0.0](https://doi.org/10.13026/C2HS3T).
4. Zheng J, Zhang J, Danioko S, Yao H, Guo H, Rakovski C. A 12-lead electrocardiogram database for arrhythmia research covering more than 10,000 patients. *Scientific Data*. 2020;7:48. [doi:10.1038/s41597-020-0386-x](https://doi.org/10.1038/s41597-020-0386-x).
5. Zheng J, Guo H, Chu H. ECG Arrhythmia, version 1.0.0. PhysioNet. [doi:10.13026/wgex-er52](https://doi.org/10.13026/wgex-er52).
6. Pan J, Tompkins WJ. A real-time QRS detection algorithm. *IEEE Transactions on Biomedical Engineering*. 1985;32:230–236. [doi:10.1109/TBME.1985.325532](https://doi.org/10.1109/TBME.1985.325532).
7. Reyna MA, Sadr N, Perez Alday EA, et al. Will Two Do? Varying Dimensions in Electrocardiography. *Computing in Cardiology*. 2021;48. [doi:10.22489/CinC.2021.134](https://doi.org/10.22489/CinC.2021.134).
8. Freedman C, Hassan SZ, Alvarez M, et al. Sampling frequency has architecture-dependent effects on electrocardiogram deep learning classification. *Heart Rhythm*. 2026. [doi:10.1016/j.hrthm.2026.07.045](https://doi.org/10.1016/j.hrthm.2026.07.045).
9. Yanık H. Homeostasis-inspired, quality-adaptive preprocessing for multi-label ECG diagnosis. *Biomimetics*. 2026;11:744. [doi:10.3390/biomimetics11100744](https://doi.org/10.3390/biomimetics11100744).
10. Zheng J, Chu H, Struppa D, et al. Optimal multi-stage arrhythmia classification approach. *Scientific Reports*. 2020;10:2898. [doi:10.1038/s41598-020-59821-7](https://doi.org/10.1038/s41598-020-59821-7).
11. Pollard T, Moody BE, Lehman LWH, et al. PhysioNet as a global platform for biomedical research. *Nature Health*. 2026;1:792–795. [doi:10.1038/s44360-026-00096-z](https://doi.org/10.1038/s44360-026-00096-z).
12. Goldberger AL, Amaral LAN, Glass L, et al. PhysioBank, PhysioToolkit, and PhysioNet: components of a new research resource for complex physiologic signals. *Circulation*. 2000;101:e215–e220. [doi:10.1161/01.CIR.101.23.e215](https://doi.org/10.1161/01.CIR.101.23.e215).
