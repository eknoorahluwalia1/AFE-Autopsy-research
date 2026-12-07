# PTB-XL DSP baseline run (2026-12-07)

## Result

The CPU run completed successfully on PTB-XL 1.0.3. It used lead II at 500 Hz,
10-second signals, folds 1-8 for training, fold 9 for selecting regularization,
and fold 10 for the final evaluation. All 21,388 labeled records were processed;
the test fold has 2,158 records.

The feature cache contains 139 features per record. The one-vs-rest logistic
classifier uses balanced class weights and a 0.5 threshold. I selected `C=0.1`
from `{0.1, 1, 10}` by validation macro AUROC.

| Metric | Validation fold 9 | Test fold 10 |
| --- | ---: | ---: |
| Macro AUROC | 0.814867 | 0.800918 |
| Macro F1 | 0.595128 | 0.580213 |

| Class | Test AUROC | Test F1 |
| --- | ---: | ---: |
| NORM | 0.857005 | 0.768783 |
| MI | 0.769663 | 0.537509 |
| STTC | 0.829696 | 0.611024 |
| CD | 0.821243 | 0.624549 |
| HYP | 0.726982 | 0.359202 |

The strongest class was NORM. HYP and MI were hardest, especially HYP at the
fixed 0.5 threshold.

## Comparison and limits

The clean 1D ResNet baseline on the same fold 10 scored mean macro AUROC
`0.853260` (population SD `0.000741`) and mean macro F1 `0.630852` (SD
`0.005139`) across three seeds. The DSP model was lower by 5.234 percentage
points in macro AUROC and 5.064 points in macro F1. The clean-model values are
from `notes/runs/2026-12-06-training-recovery.md`.

This shows the clean ResNet scored higher on this shared test fold. The DSP run
is one deterministic model, so there is no across-seed estimate for it, and both
results use one test split and one ECG lead. Treat the difference as a result on
this benchmark split, not a general performance guarantee.

The test predictions were independently checked: macro AUROC, macro F1, and all
five per-class AUROCs recomputed from `test_predictions.csv` match `summary.json`
to numerical precision. The output record count and unique record IDs also
matched the summary.

## Run record

- Context: `nautilus`; namespace: `cms-ml`.
- PVC: `afe-autopsy-data`, mounted at `/data`; project path:
  `/data/AFE-Autopsy-research`.
- Job: `afe-dsp-baseline`. Successful pod: `afe-dsp-baseline-5hkzc` on
  `ucm-fiona01.ucmerced.edu`. CPU-only; no GPU was requested or used.
- Image: `pytorch/pytorch@sha256:77f17f843507062875ce8be2a6f76aa6aa3df7f9ef1e31d9d7432f4b0f563dee`.
- Commit: `aebc9434551eb22dbe32967176a222d79a274530`.
- Job submitted: `2026-12-07T19:16:49Z`; runner started:
  `2026-12-07T19:19:17Z`; runner finished: `2026-12-07T19:23:00Z`; exit code 0.
- No Job manifest edits were made. The helper pod and completed Job were deleted.
- Exact training command:

  ```bash
  python train_dsp_baseline.py dsp_baseline.yaml \
    --data-dir data/raw/ptbxl/ptb-xl-1.0.3 \
    --data-cache outputs/ptbxl_cache \
    --output-dir outputs/dsp_baseline
  ```

The first pod, `afe-dsp-baseline-tdcm7`, exited with code 2 before training
started. A Windows `git archive` transfer had converted `runner.sh` to CRLF;
Bash reported `set: pipefail\r: invalid option name`. The failed pod was
confirmed terminated, and it left no PID, environment record, log, or partial
DSP output. Its container log was saved during the run. I rebuilt the transfer
archive from the raw Git tree with `core.autocrlf=false`, verified the PVC files,
and relaunched. The Git commit itself already had LF line endings.

The feature extraction progress reached 21,388 records. If another run stops
after feature extraction begins, verify no runner is still alive, then reapply
the Job after deleting the failed Job and pod. The same command reuses the
validated feature cache and continues to classifier fitting:

```powershell
& $kubectl apply -f infra/nrp/dsp-baseline-job.yaml `
  --kubeconfig $cfg --context nautilus -n cms-ml
```

The summary, predictions, model, config, run log, and environment record were
copied from the PVC to the task-local `.nrp-transfer/dsp-baseline-results-20261207`
directory. Their hashes matched the PVC copies. The feature array was left on
the PVC and was not included in the transfer.

## Next step

Continue to the planned digital denoiser experiment (H4), then compare it with
the clean and DSP baselines on the same held-out fold.
