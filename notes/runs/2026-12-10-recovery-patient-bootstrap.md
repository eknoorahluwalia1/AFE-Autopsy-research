# 2026-12-10 patient-cluster interval for 1 Hz recovery

## What ran

The earlier recovery summary stored aggregate metrics but not per-record
predictions. This follow-up regenerated fold-10 predictions from the saved clean
baseline and 1 Hz retrained checkpoints, then compared the models on the same
cached corrupted signals. No training ran.

- Data: PTB-XL 1.0.3, lead II, 500 Hz, official fold 10.
- Test set: 2,158 records from 1,877 patients.
- Models: seeds 0, 1, and 2; each seed's retrained model is compared with its
  matching fixed clean-trained model.
- Interval: paired patient-cluster percentile bootstrap with 10,000 replicates
  per seed. Patients are sampled with replacement and all their records stay in
  the same cluster.
- NRP Job: `afe-recovery-patient-ci-r2`, pod
  `afe-recovery-patient-ci-r2-m7lsx`, NVIDIA A10 node
  `hcc-nrp-shor-c5925.unl.edu`. The pinned image is recorded in
  `infra/nrp/recovery-patient-ci-job.yaml`. The Job completed successfully on
  2026-12-10 from 09:33:19 to 09:37:41 UTC.
- The first retry stopped at seed 1 because it required macro F1 to match within
  0.00002. The final runner keeps that tolerance for macro AUROC and allows a
  0.0005 absolute difference for fixed-threshold macro F1. It writes the F1
  differences into the aggregate output. The largest observed difference was
  0.000207, and these F1 checks do not enter the AUROC interval.

## Results

The difference is retrained minus fixed-model macro AUROC. Values and confidence
intervals are in percentage points.

| Seed | Fixed macro AUROC | Retrained macro AUROC | Recovery | 95% patient-cluster CI |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.839236 | 0.857507 | +1.827 pp | +1.201 to +2.437 pp |
| 1 | 0.831741 | 0.856515 | +2.477 pp | +1.917 to +3.036 pp |
| 2 | 0.840959 | 0.853884 | +1.292 pp | +0.671 to +1.919 pp |

All three seed-specific intervals are above zero on this test fold. The per-seed
AUROCs match the archived values within 0.000002. The three intervals use the
same patients, so they are separate model-seed comparisons, not three
independent test sets. This supports a recovery effect on official fold 10; it
does not measure variation across other patients, sites, leads, or test folds.

The aggregate output is
[`analysis/patient_bootstrap_recovery.json`](../../analysis/patient_bootstrap_recovery.json).
Per-record predictions, patient IDs, and record IDs remain on the NRP PVC under
`outputs/sweep_highpass_retrained/condition_004/predictions/`; they are not part
of the repository.

## Reproduce

The runner command is configured by `infra/nrp/recovery-patient-ci-job.yaml` and
the `recovery-patient-ci` phase in `infra/nrp/runner.sh`:

```powershell
python -u -m analysis.export_recovery_patient_predictions `
  --config sweep_highpass.yaml `
  --ptbxl data/raw/ptbxl/ptb-xl-1.0.3 `
  --data-cache outputs/ptbxl_cache `
  --baseline-dir outputs/baseline_clean `
  --recovery-root outputs/sweep_highpass_retrained `
  --device cuda `
  --replicates 10000
```

The script checks fold-10 AUROC against the archived recovery metrics before
writing the aggregate result. Macro F1 uses a fixed 0.5 cutoff, so small score
changes near that cutoff can change the metric discretely. Its observed
differences are preserved in the JSON with the tolerance used for validation.
