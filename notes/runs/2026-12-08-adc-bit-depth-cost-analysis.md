# ADC bit-depth and cost sensitivity: NRP scheduling retry

## Status

The ADC experiment did not start. A short-lived transfer helper remained Pending
without a node assignment through the latest five-minute scheduling window. The
helper was deleted. No ADC Job was submitted, no PVC files were read or changed,
and there are no metrics or figures to report.

## Run context

- Latest cluster check: 2026-12-08 06:17 UTC
- Cluster context: `nautilus`
- Namespace: `cms-ml`
- PVC: `afe-autopsy-data` (Bound, 50 GiB, RWX, `rook-cephfs`)
- Source commit to sync: `7694ce8e892c4d332263d050907698ff353413b3`
- Planned Job: `afe-adc-bit-sweep` (not created)
- Transfer pod: `afe-autopsy-transfer` (created, Pending, then deleted)
- Node and GPU: none
- Experiment image: `pytorch/pytorch@sha256:77f17f843507062875ce8be2a6f76aa6aa3df7f9ef1e31d9d7432f4b0f563dee`
- Transfer image: `busybox@sha256:73aaf090f3d85aa34ee199857f03fa3a95c8ede2ffd4cc2cdb5b94e566b11662`
- Helper request and limit: 250m CPU, 256 MiB memory, 512 MiB ephemeral storage
- Live Job edits: none

## What happened

The PVC remained Bound. I retried the transfer helper with a lower resource request
and waited up to five minutes. It stayed Pending with no node assignment or pod
conditions, and Kubernetes returned no retained events for the pod. I deleted it
after the wait. An earlier 90-second retry also remained Pending and was deleted.
No source, dataset, cache, or checkpoint data was copied or modified.

## Exact resume command

After a helper pod schedules, update `/data/AFE-Autopsy-research` to the source
commit above using the PVC's `.synced_ref` and incremental update procedure. Keep
all ignored data and checkpoints. Confirm the PTB-XL cache and clean baseline
checkpoints exist, then apply `infra/nrp/adc-bit-sweep-job.yaml`. The runner command
is:

```bash
python -u run.py sweep_adc_bits.yaml \
  --data-dir data/raw/ptbxl/ptb-xl-1.0.3 \
  --data-cache outputs/ptbxl_cache \
  --baseline-dir outputs/baseline_clean \
  --output-dir outputs/sweep_adc_bits \
  --device cuda
```

The runner resumes completed bit-depth conditions from
`outputs/sweep_adc_bits/progress.json`. After it finishes, copy result files back
with hashes, preserve any local/PVC differences, run
`analysis/plot_adc_bit_depth_cost.py`, review the figure and metrics, and record the
Job, pod, node, GPU, actual runner timestamps, and verified artifact hashes here.
