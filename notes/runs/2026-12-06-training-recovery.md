# 2026-12-06 PTB-XL training-recovery run

## Status

PTB-XL 1.0.3 downloaded and passed `physionet verify` on the PVC. The verified data directory contains 87,203 files (2.96 GB). A large `kubectl cp` dataset transfer was interrupted, so it is not being used. The first AWS download attempt reported `Unable to locate credentials` and wrote no dataset files; its environment, PID, and log are preserved under `results/dataset_download_logs/attempt-001/`.

The CPU precompute Job completed successfully at 2026-12-07T02:20:29Z and generated all four corruption caches. Each cache was verified as a `(21388, 5000)` float32 array (427,760,128 bytes) with the expected cutoff metadata; the finished Job was deleted. The first baseline attempt was stopped before any checkpoint because it held an A10 at 0% GPU utilization while reading individual WFDB records from CephFS. Its log, PID, environment, and final I/O snapshot are preserved under `results/baseline_logs/attempt-001/`. A CPU-only cache job then completed at 2026-12-07T03:59:20Z. Its final `(21388, 5000)` float32 array and manifest were verified on the PVC. The cache-based baseline retry completed successfully with three seeds and test metrics. Recovery training is next.

## Experiment

Train the clean PTB-XL baseline for seeds 0, 1, and 2. Then compare the fixed clean model with a model retrained on each of the four `sweep_highpass.yaml` cutoffs. Folds 1–8 are for training, fold 9 for early stopping, and fold 10 for the final comparison. The PTB-XL 1.0.3 signals use the 500 Hz records and lead II.

## NRP setup

- Context: `nautilus`
- Namespace: `cms-ml`, inferred from the authenticated `oidcgroup:cms-ml` membership and confirmed by successful namespace-scoped permission checks.
- Kubeconfig: `%USERPROFILE%\.kube\config`
- PVC: `afe-autopsy-data`, Bound, 50 GiB, ReadWriteMany, `rook-cephfs`
- GPU: `NVIDIA-A10`; the cluster currently reports 35 nodes with this product label.
- Faulty nodes: none recorded for this project. `infra/nrp/faulty_nodes.yaml` is the only list; each Job currently has a valid `NotIn` placeholder until a node is confirmed faulty.
- Image: `pytorch/pytorch@sha256:77f17f843507062875ce8be2a6f76aa6aa3df7f9ef1e31d9d7432f4b0f563dee`
- Container dependencies: `infra/nrp/requirements.txt`
- PVC project path: `/data/AFE-Autopsy-research`
- Authentication: the downloaded kubeconfig used an existing valid CILogon token cache. The initial `default` namespace check was forbidden as expected; no login prompt was needed.

## Stages

1. `afe-dataset-download` downloaded PTB-XL 1.0.3 on a CPU node using the pinned `physionet` downloader. The command used `--source auto --jobs 4`, then ran `physionet verify`; both commands exited 0.
2. `afe-recovery-precompute` completed on a CPU node at 2026-12-07T02:20:29Z. It created and verified all four resumable corruption caches.
3. `afe-baseline` attempt 001 ran on an A10 for 1h14m56s and was stopped before its first checkpoint because GPU utilization stayed at 0% during CephFS loading. Its PVC snapshot is under `results/baseline_logs/attempt-001/`.
4. `afe-ptbxl-cache` completed on a CPU node and created the resumable single-lead signal cache. The baseline and recovery GPU jobs read this cache.
5. `afe-baseline` retry completed successfully on an A10 using the cached signals. Its three seed metrics are recorded below.
6. `afe-recovery` compares the fixed and retrained models on one A10 using these baseline checkpoints. Its first Job attempt was replaced before the runner started because of the long queue and node CPU/memory pressure; the retry requests 4 CPUs and 16 GiB RAM, with thread counts set to 4.

Each stage uses `restartPolicy: Never`, `backoffLimit: 0`, and `activeDeadlineSeconds: 86400`. Checkpoints and corruption caches live on the PVC, so a retry resumes completed seeds and epochs. The runner writes its PID, log, and environment record under `results/<phase>_logs/`.

## Run record

- Dataset and recovery-precompute commit: `aeec762af4ae9c93ffb4863607ffa09d50b0cb9e`. The cache-builder and training retry commit will be recorded in each new Job's `environment.json`.
- Dataset: `afe-dataset-download` / pod `afe-dataset-download-fldx4`, node `igrok-la.cenic.net`, CPU-only; started 2026-12-07T00:23:11Z and finished 2026-12-07T01:22:36Z, exit code 0. Image digest is recorded above.
- Baseline attempt 001: `afe-baseline` / pod `afe-baseline-zjxk6`, node `gpu-09.nrp.mghpcc.org`, NVIDIA A10; started 2026-12-07T01:27:05Z and was deleted at 02:43Z after confirming there were no active checkpoints or output directory. Final snapshot: about 702 MB read, process waiting on CephFS metadata, GPU at 0%, no restarts. `run.log` was empty because no Python output is emitted until data loading completes. PID and environment were copied to `results/baseline_logs/attempt-001/` before deletion; pod removal was confirmed.
- Precompute: `afe-recovery-precompute` / pod `afe-recovery-precompute-wpwg9`, node `rci-nrp-cpu-03.sdsu.edu`, CPU-only; pod start 2026-12-07T01:25:22Z, finish 2026-12-07T02:20:25Z, exit code 0. The Job completed at 02:20:29Z. All four cache arrays are `(21388, 5000)` float32 and 427,760,128 bytes each. The finished Job was deleted after verification.
- PTB-XL cache: `afe-ptbxl-cache` / pod `afe-ptbxl-cache-lztks`, node `k8s-haosu-07.sdsc.optiputer.net`, CPU-only; Job started at 2026-12-07T03:08:54Z and completed at 03:59:20Z. The runner exited 0 at 03:59:16Z on commit `8e34ca9c242838b19ec522f19ca5864379944cd7`. `progress.json` ended at index 21,388; the final `signals_v.npy` was 427,760,128 bytes, shape `(21388, 5000)`, float32. The manifest records lead II, 500 Hz, 10 seconds, and 411 skipped unlabeled records. The finished Job and transfer helper were deleted after checking the artifacts.
- Baseline retry: Job submitted at 2026-12-07T04:04:05Z; pod `afe-baseline-c8hrq` ran from 04:15:26Z to 04:30:24Z on `hcc-nrp-shor-c5913.unl.edu`, NVIDIA A10, exit 0. Job completed at 04:30:30Z. It used commit `8e34ca9c242838b19ec522f19ca5864379944cd7` and the pinned image above. The exact command was `python train_baseline.py baseline_clean.yaml --data-dir data/raw/ptbxl/ptb-xl-1.0.3 --data-cache outputs/ptbxl_cache --output-dir outputs/baseline_clean`. GPU samples during training ranged from 44% to 75%; lower snapshots occurred during checkpoint writes. All three seeds have `metrics.json`, `history.csv`, and checkpoints.
- Baseline test results on fold 10: macro AUROC was 0.852598, 0.852886, and 0.854294 for seeds 0, 1, and 2. Mean 0.853260, population SD 0.000741. Macro F1 at the fixed 0.5 threshold was 0.625694, 0.628995, and 0.637866. Mean 0.630852, SD 0.005139. Validation-best epochs were 16, 14, and 20. NORM AUROC was highest across the classes (about 0.899 mean); HYP was lowest (about 0.803 mean). These seed runs share the same official fold-10 test set, so the small SD measures seed variation, not variation across test splits.
- Recovery attempt 1: Job `afe-recovery` / pod `afe-recovery-jcs45` was submitted at 2026-12-07T04:37:59Z. At 04:55:04Z the pod was still Pending with no node and no container status, so the runner had not started. Scheduler events reported insufficient A10 GPUs plus CPU and memory pressure. The Job and pod were deleted before any runner artifacts existed. The retry manifest keeps the A10 pin but requests/limits 4 CPUs and 16 GiB, and sets the BLAS/OpenMP thread counts to 4.
- Recovery training retry: not started yet. It depends on the baseline checkpoints; record the pod, node, GPU use, finish time, and condition metrics after it completes.
- Live Job edits: none.
- Failed-run recovery: save the PVC log, PID, and partial artifacts; confirm the old pod and runner are gone; then delete the failed Job and apply its manifest again.

The cache stage was submitted with this command:

```powershell
$toolDir = Join-Path $env:USERPROFILE '.kube\tools\k8s-v1.37.0-kubelogin-v1.36.5'
$env:PATH = "$toolDir;$env:PATH"
$kubectl = Join-Path $toolDir 'kubectl.exe'
$cfg = Join-Path $env:USERPROFILE '.kube\config'
& $kubectl apply -f infra/nrp/ptbxl-cache-job.yaml --kubeconfig $cfg --context nautilus -n cms-ml
```

The baseline retry uses the cached signals and keeps the same checkpoint directory:

```powershell
& $kubectl apply -f infra/nrp/baseline-job.yaml --kubeconfig $cfg --context nautilus -n cms-ml
```

For a failed precompute or recovery Job, replace the Job name and manifest with `afe-recovery-precompute` / `infra/nrp/recovery-precompute-job.yaml` or `afe-recovery` / `infra/nrp/recovery-job.yaml`.
