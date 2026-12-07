# 2026-12-06 PTB-XL training-recovery run

## Status

A CPU-only PTB-XL download stage is in place. No training Job has been submitted yet. The repo extraction is present on the PVC; a large `kubectl cp` dataset transfer was interrupted, so the incomplete transfer is not being used. The first AWS download attempt used the PhysioNet CLI, which reported `Unable to locate credentials` for the public mirror and wrote no dataset files. Attempt 001's environment, PID, and log are preserved under `results/dataset_download_logs/attempt-001/`. The retry uses the CLI `auto` source, which uses HTTPS against the S3 mirror when available, verifies each file against PhysioNet SHA-256 checksums, and then runs `physionet verify` over the saved directory.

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

1. `afe-dataset-download` downloads PTB-XL 1.0.3 from the public AWS mirror on a CPU node using the pinned `physionet` downloader, which checks the published SHA-256 values.
2. `afe-baseline` runs the clean baseline on one A10.
3. `afe-recovery-precompute` creates the four corruption caches on a CPU node without requesting a GPU.
4. `afe-recovery` compares the fixed and retrained models on one A10.

Each stage uses `restartPolicy: Never`, `backoffLimit: 0`, and `activeDeadlineSeconds: 86400`. Checkpoints and corruption caches live on the PVC, so a retry resumes completed seeds and epochs. The runner writes its PID, log, and environment record under `results/<phase>_logs/`.

## Run record

- Repository commit: fill in before submission; the runner records the exact SHA in each `environment.json`.
- Job and pod names: pending.
- Node and observed GPU: pending.
- Start and finish timestamps: pending.
- Live Job edits: none.
- Failed-run recovery: save the PVC log, PID, and partial artifacts; confirm the old pod and runner are gone; then delete the failed Job and apply its manifest again.

The exact rerun command for a failed baseline Job is:

```powershell
$toolDir = Join-Path $env:USERPROFILE '.kube\tools\k8s-v1.37.0-kubelogin-v1.36.5'
$env:PATH = "$toolDir;$env:PATH"
$kubectl = Join-Path $toolDir 'kubectl.exe'
$cfg = Join-Path $env:USERPROFILE '.kube\config'
& $kubectl delete job afe-baseline --kubeconfig $cfg --context nautilus -n cms-ml
& $kubectl apply -f infra/nrp/baseline-job.yaml --kubeconfig $cfg --context nautilus -n cms-ml
```

For a failed precompute or recovery Job, replace the Job name and manifest with `afe-recovery-precompute` / `infra/nrp/recovery-precompute-job.yaml` or `afe-recovery` / `infra/nrp/recovery-job.yaml`.
