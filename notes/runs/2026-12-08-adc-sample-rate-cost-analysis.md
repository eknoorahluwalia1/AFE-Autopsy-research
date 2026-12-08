# Matched ADC sample-rate cost run

## Scope

Compare the clean-trained ResNet and 6/8/10/12/16-bit ADC sweep at 100 Hz with the completed 500 Hz results. Keep PTB-XL 1.0.3 lead II, official fold 10 (2,158 labeled records), and model seeds 0, 1, and 2 matched. The bit-rate and conversion-energy values are proxies; this run does not measure converter power.

## NRP record

- Context: `nautilus`
- Namespace: `cms-ml`
- PVC: `afe-autopsy-data`, mounted at `/data`
- Repository: `/data/AFE-Autopsy-research`
- Synced code commit for the pending baseline: `9592d10a1f0ad7357a8902dc24a3fd61ee383944` (merged PR #12 head; merge commit `7fda46ee3aed272f437248f13f3b4d78d0067c5a`)
- Image: `pytorch/pytorch@sha256:77f17f843507062875ce8be2a6f76aa6aa3df7f9ef1e31d9d7432f4b0f563dee`
- Job manifests: `infra/nrp/ptbxl-100hz-cache-job.yaml`, `infra/nrp/baseline-100hz-job.yaml`, `infra/nrp/adc-bit-sweep-100hz-job.yaml`
- No live `kubectl` Job patches or deadline changes. The baseline manifest was reduced before submission from 8 CPU / 32 GiB to 4 CPU / 16 GiB, then to 4 CPU / 8 GiB after the scheduler identified memory pressure; four threads and the A10 pin remain unchanged. The 24-hour deadline is unchanged.

### 100 Hz cache

- Job/pod: `afe-ptbxl-100hz-cache` / `afe-ptbxl-100hz-cache-zjkpv`
- Node: `k8s-haosu-07.sdsc.optiputer.net` (CPU-only)
- Started: `2026-12-08T19:06:35.875304Z`
- Finished: `2026-12-08T19:43:25.812393Z`, exit code 0
- Command: `python -m data.cache_ptbxl data/raw/ptbxl/ptb-xl-1.0.3 --cache-dir outputs/ptbxl_cache_100hz --lead II --sampling-rate 100 --duration-seconds 10`
- Result: 21,388 labeled records, each with 1,000 float32 samples; 411 unlabeled records skipped.
- Cache files remain on the PVC. The small metadata/log transfer is in the local ignored `.nrp-transfer/100hz-cache-4f76527` directory. The completed Job and temporary helper pod were deleted.
- The cache stage used the earlier synced code commit `4f7652703fa9e5b6b54fc43edef3299018e10b9b`.

### 100 Hz clean baseline

- First Job/pod: `afe-baseline-100hz` / `afe-baseline-100hz-7gnbq`
- First submission: `2026-12-08T19:48:08Z`; it remained Pending for 95 minutes with no node assigned and no container process. I deleted it before it started so it would not run pre-merge code.
- After syncing the merged code, I copied the changed-file archive and Git bundle to the PVC and verified their SHA-256 hashes: tar `80d4c07bec654b707c4096db6062cac3e08c93afb7f72ef58d53901b78c37d84`; bundle `3ee2e347babf82f9126896e6f61b960f9eba1739337f3f179eaa768717bdec27`.
- First resubmission: `afe-baseline-100hz` / `afe-baseline-100hz-njb8m`, submitted `2026-12-08T21:33:08Z`; it remained Pending for 18 minutes with no node assigned and no container process. I deleted it before it started to reduce CPU and memory requests.
- Second resubmission: `afe-baseline-100hz` / `afe-baseline-100hz-pmqb9`, submitted `2026-12-08T21:51:43Z` with 4 CPU / 16 GiB. At `2026-12-08T21:57:24Z` it was still Pending with no node; scheduler events reported 30 eligible A10 nodes short on GPUs and 5 short on memory. I deleted it before startup to lower memory.
- Current manifest resources for the next submission: 4 CPU, 8 GiB memory, and one A10 GPU; `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, and `NUMEXPR_NUM_THREADS` are all 4, matching the sweep Job.
- GPU requested: one NVIDIA A10; the image digest and 24-hour active deadline are pinned in the manifest.
- Status at `2026-12-08T21:52:05Z`: Pending, no node assigned, so the container has not started and no run log exists yet.
- The previous pod's scheduler events reported that eligible A10 nodes lacked free GPUs. There were no code/data errors; current scheduling is still pending.
- Intended command from `infra/nrp/runner.sh`: `python train_baseline.py baseline_clean_100hz.yaml --data-dir data/raw/ptbxl/ptb-xl-1.0.3 --data-cache outputs/ptbxl_cache_100hz --output-dir outputs/baseline_clean_100hz`
- Expected log and environment record: `results/baseline_100hz_logs/run.log` and `results/baseline_100hz_logs/environment.json`.
- The training runner resumes from progress/checkpoint files on the PVC. If the pod fails, first save its log, PID, and partial outputs and confirm no runner remains alive; then delete the failed Job and reapply `infra/nrp/baseline-100hz-job.yaml` to resume the same command.

## Next steps

1. Monitor the A10 queue and, once assigned, inspect the environment record and live log.
2. Verify all three baseline seeds, fold-10 record IDs, checkpoint files, summary metrics, and exit code 0; record the assigned node, GPU, and timestamps.
3. Delete the completed baseline Job, then submit `infra/nrp/adc-bit-sweep-100hz-job.yaml` and record its node, GPU, timestamps, exact command, and exit status.
4. Retrieve only small result artifacts and logs through a short-lived helper pod; do not copy the 100 Hz cache or checkpoints. Remove the helper after transfer.
5. Run `python analysis/plot_adc_bit_depth_cost.py --summary results/adc_bit_depth_sweep/summary.json --summary results/adc_bit_depth_sweep_100hz/summary.json`, inspect the matched-record/seed check and combined outputs, then add the two-rate results and limitations here, in `README.md`, and in `PLAN.md`.
