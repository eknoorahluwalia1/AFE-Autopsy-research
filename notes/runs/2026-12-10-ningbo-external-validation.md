# Independent ECG validation on Ningbo

Use the 34,905 Ningbo First Hospital records in [PhysioNet ECG Arrhythmia v1.0.0](https://physionet.org/content/ecg-arrhythmia/1.0.0/), with source IDs JS10647–JS45551. Each source ECG is 10 seconds at 500 Hz. Use calibrated lead II in volts as input to the existing AFE simulator. Ningbo is a separate cohort from PTB-XL. The frozen PTB-XL checkpoints supply both the clean-trained model and the model retrained on 1 Hz high-pass inputs. No Ningbo examples enter model fitting or threshold selection.

The [scored](https://github.com/physionetchallenges/evaluation-2021/blob/master/dx_mapping_scored.csv) and [unscored](https://github.com/physionetchallenges/evaluation-2021/blob/master/dx_mapping_unscored.csv) Challenge mappings define the source annotations. The evaluator lists the exact code sets. Isolated sinus rhythm is the proxy for NORM. MI uses explicit infarction codes. STTC uses ST/T-wave findings, CD uses conduction blocks, and HYP uses explicit chamber hypertrophy. Retain records with at least one mapped target, and report excluded and per-label counts. These are approximate mappings, particularly for NORM. AUROC is against the mapped annotations.

## Comparisons

- ADC uses the clean-trained checkpoint with unmodified input, simulated 6-bit input, and simulated 8-bit input on the same records. Both quantizers use gain 1 and the existing 5 mV full-scale parameter. Report 8 minus 6 directly and compare both with the clean input. The 8-bit interval must lie within ±1% of that seed's clean macro-AUROC, and the 6-bit interval must lie below the lower margin.
- Recovery applies the existing first-order 1 Hz high-pass condition to every included record. Compare the two checkpoints on identical filtered inputs and also report the fixed checkpoint's change from clean. The recovery interval must lie above zero.
- Report results for all three seeds with 10,000 paired patient bootstrap samples per contrast. One recording corresponds to one patient in the [source cohort](https://physionet.org/content/ecg-arrhythmia/1.0.0/). The seeds share that cohort.

## Results

The NRP job `afe-ningbo-evaluation-us` completed on December 10, 2026, from 16:07:41 to 16:25:28 UTC. The GPU was an NVIDIA TITAN Xp. The run verified 69,810 source files against the official SHA-256 manifest and retained 16,787 ECGs from 16,787 patients. The other 18,118 records had no mapped target. All retained lead II waveforms were finite. Positive label counts were NORM 4,542, MI 165, STTC 10,299, CD 3,271, and HYP 748. Counts overlap in multilabel cases. The three fixed-checkpoint hashes match the archived 500 Hz PTB-XL ADC run.

Values are macro-AUROC differences in percentage points with paired 95% patient-bootstrap intervals in brackets. All 15 contrasts had 10,000 valid draws.

| Seed | 6-bit minus clean | 8-bit minus clean | 8-bit minus 6-bit | 1 Hz fixed minus clean | 1 Hz retrained minus fixed |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | -5.27 [-5.74, -4.80] | -0.04 [-0.11, +0.04] | +5.24 [+4.76, +5.71] | -0.62 [-0.99, -0.27] | +0.57 [+0.18, +0.97] |
| 1 | -6.16 [-6.66, -5.66] | -0.02 [-0.09, +0.06] | +6.14 [+5.64, +6.64] | -1.21 [-1.57, -0.85] | +1.20 [+0.80, +1.62] |
| 2 | -4.74 [-5.18, -4.29] | <0.01 loss [-0.11, +0.09] | +4.73 [+4.30, +5.16] | -0.92 [-1.27, -0.58] | +0.55 [+0.14, +0.98] |

All 8-bit intervals stayed within the relative 1% margin, about ±0.85 percentage points. All 6-bit intervals fell below that margin. The recovery interval was positive for every seed, with a smaller point gain than the 1.29–2.48 percentage points observed on PTB-XL. Clean AUROC ranged from 0.8472 to 0.8577. The external result applies to the mapped Ningbo subset, 500 Hz lead II, and the fixed simulated AFE settings. The MI label had only 165 positives, and the macro average weights it equally with the other four targets.

[Aggregate metrics and checkpoint hashes](../../results/ningbo-external-validation/summary.json)

## Run

```bash
python -m data.download_ningbo data/raw/ecg-arrhythmia-1.0.0-ningbo

python -m analysis.evaluate_ningbo \
  --ningbo data/raw/ecg-arrhythmia-1.0.0-ningbo \
  --baseline-dir outputs/baseline_clean \
  --recovery-dir outputs/sweep_highpass_retrained/condition_004 \
  --output outputs/ningbo-external-validation --device cuda
```

The NRP job downloads the official archive and verifies the Ningbo files on local storage before GPU inference. It writes predictions and aggregate intervals to the research volume.

```bash
kubectl -n cms-ml create configmap afe-ningbo-evaluation --from-file=analysis/evaluate_ningbo.py --from-file=data/download_ningbo.py
kubectl -n cms-ml apply -f infra/nrp/ningbo-evaluation-job.yaml
```
