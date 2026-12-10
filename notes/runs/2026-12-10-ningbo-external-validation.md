# Independent ECG validation on Ningbo

Use the 34,905 Ningbo First Hospital records in [PhysioNet ECG Arrhythmia v1.0.0](https://physionet.org/content/ecg-arrhythmia/1.0.0/), with source IDs JS10647–JS45551. Each source ECG is 10 seconds at 500 Hz. Use calibrated lead II in volts as input to the existing AFE simulator. Ningbo is a separate cohort from PTB-XL. The frozen PTB-XL checkpoints supply both the clean-trained model and the model retrained on 1 Hz high-pass inputs. No Ningbo examples enter model fitting or threshold selection.

The [scored](https://github.com/physionetchallenges/evaluation-2021/blob/master/dx_mapping_scored.csv) and [unscored](https://github.com/physionetchallenges/evaluation-2021/blob/master/dx_mapping_unscored.csv) Challenge mappings define the source annotations. The evaluator lists the exact code sets. Isolated sinus rhythm is the proxy for NORM. MI uses explicit infarction codes. STTC uses ST/T-wave findings, CD uses conduction blocks, and HYP uses explicit chamber hypertrophy. Retain records with at least one mapped target, and report excluded and per-label counts. These are approximate mappings, particularly for NORM. AUROC is against the mapped annotations.

## Comparisons

- ADC uses the clean-trained checkpoint with unmodified input, simulated 6-bit input, and simulated 8-bit input on the same records. Both quantizers use gain 1 and the existing 5 mV full-scale parameter. Report 8 minus 6 directly and compare both with the clean input. The 8-bit interval must lie within ±1% of that seed's clean macro-AUROC, and the 6-bit interval must lie below the lower margin.
- Recovery applies the existing first-order 1 Hz high-pass condition to every included record. Compare the two checkpoints on identical filtered inputs and also report the fixed checkpoint's change from clean. The recovery interval must lie above zero.
- Report results for all three seeds with 10,000 paired patient bootstrap samples per contrast. One recording corresponds to one patient in the [source cohort](https://physionet.org/content/ecg-arrhythmia/1.0.0/). The seeds share that cohort.

## Run

```bash
python -m data.download_ningbo data/raw/ecg-arrhythmia-1.0.0-ningbo

python -m analysis.evaluate_ningbo \
  --ningbo data/raw/ecg-arrhythmia-1.0.0-ningbo \
  --baseline-dir outputs/baseline_clean \
  --recovery-dir outputs/sweep_highpass_retrained/condition_004 \
  --output outputs/ningbo-external-validation --device cuda
```

For NRP, apply the download job first and wait for completion. Create the evaluator ConfigMap with the checked-in source and then apply the evaluation job.

```bash
kubectl -n cms-ml create configmap afe-ningbo-source-download --from-file=data/download_ningbo.py
kubectl -n cms-ml apply -f infra/nrp/ningbo-download-job.yaml
kubectl -n cms-ml wait --for=condition=complete job/afe-ningbo-source-download --timeout=8h
kubectl -n cms-ml create configmap afe-ningbo-evaluation --from-file=analysis/evaluate_ningbo.py
kubectl -n cms-ml apply -f infra/nrp/ningbo-evaluation-job.yaml
```
