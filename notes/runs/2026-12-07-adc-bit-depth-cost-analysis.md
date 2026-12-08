# ADC bit-depth and cost sensitivity: NRP transfer attempt

## Status

The experiment did not start. The NRP transfer helper stayed Pending, so no code
or data was copied to the PVC and no ADC sweep Job was submitted. No metrics or
figures are available yet.

## Run context

- Attempt recorded: 2026-12-08 05:42 UTC (2026-12-07 21:42 Pacific)
- Cluster context: `nautilus`
- Namespace: `cms-ml`
- PVC: `afe-autopsy-data` (Bound, 50 GiB, RWX, `rook-cephfs`)
- Project commit to sync: `fe82aa8` (`Add ADC bit-depth cost sensitivity analysis`)
- Planned Job: `afe-adc-bit-sweep` (not created)
- Transfer pod: `afe-autopsy-transfer` (created twice, remained Pending, then deleted)
- Node and GPU: none; the helper never scheduled
- Planned run image: `pytorch/pytorch@sha256:77f17f843507062875ce8be2a6f76aa6aa3df7f9ef1e31d9d7432f4b0f563dee`
- Live Job edits: none

## What happened

The PVC was Bound and the namespace had no existing ADC Job or transfer helper.
The first helper request (1 CPU, 512 MiB memory) remained Pending through a 90-second
readiness wait. After it was deleted, a second short-lived helper requested 250m CPU
and 256 MiB memory and stayed Pending through another 60-second wait. Its pod status
had no node assignment or scheduling condition. Other unrelated namespace workloads
were also Pending for CPU and GPU capacity. Both helper pods were deleted. The final
check showed no `afe-adc-bit-sweep` Job or `afe-autopsy-transfer` pod.

No `.synced_ref`, dataset-cache, or checkpoint contents were inspected because no
helper mounted the PVC. Existing PVC data was not changed. There was no CILogon
prompt; the existing kubectl OIDC credentials worked after adding the installed
`kubectl-oidc_login.exe` directory to `PATH`.

## Exact resume command

After a helper pod schedules, sync commit `fe82aa8` to `/data/AFE-Autopsy-research`
using the existing PVC-update procedure. Confirm its cache and baseline checkpoints
are present, then apply `infra/nrp/adc-bit-sweep-job.yaml`. The runner command is:

```bash
python -u run.py sweep_adc_bits.yaml \
  --data-dir data/raw/ptbxl/ptb-xl-1.0.3 \
  --data-cache outputs/ptbxl_cache \
  --baseline-dir outputs/baseline_clean \
  --output-dir outputs/sweep_adc_bits \
  --device cuda
```

The runner resumes completed bit-depth conditions from
`outputs/sweep_adc_bits/progress.json`. Do not overwrite ignored datasets or
checkpoints on the PVC. After the run, copy the result files back with hashes,
preserve any local/PVC differences, run `analysis/plot_adc_bit_depth_cost.py`,
review the generated figure and metrics, and update this note with the actual Job,
pod, node, GPU, and timestamps.
