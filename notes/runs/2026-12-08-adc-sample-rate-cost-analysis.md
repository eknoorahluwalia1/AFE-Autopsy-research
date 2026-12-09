# Matched ADC sample-rate cost run

## Scope

Compare the clean-trained ResNet and 6/8/10/12/16-bit ADC sweep at 100 Hz with the completed 500 Hz results. Keep PTB-XL 1.0.3 lead II, official fold 10 (2,158 labeled records), and model seeds 0, 1, and 2 matched. The bit-rate and conversion-energy values are proxies; this run does not measure converter power.

## NRP record

- Context: `nautilus`
- Namespace: `cms-ml`
- PVC: `afe-autopsy-data`, mounted at `/data`
- Repository: `/data/AFE-Autopsy-research`
- The failed baseline start used code commit `9592d10a1f0ad7357a8902dc24a3fd61ee383944` (merged PR #12 head; merge commit `7fda46ee3aed272f437248f13f3b4d78d0067c5a`). The fixed restart uses commit `a50b525e86d53e2a3329c40e5262583677547124`.
- Image: `pytorch/pytorch@sha256:77f17f843507062875ce8be2a6f76aa6aa3df7f9ef1e31d9d7432f4b0f563dee`
- Job manifests: `infra/nrp/ptbxl-100hz-cache-job.yaml`, `infra/nrp/baseline-100hz-job.yaml`, `infra/nrp/adc-bit-sweep-100hz-job.yaml`
- No live `kubectl` Job patches or deadline changes. The baseline manifest was reduced before submission from 8 CPU / 32 GiB to 4 CPU / 16 GiB, then to 4 CPU / 8 GiB after the scheduler identified memory pressure. After the corrected A10 Job remained unscheduled, both 100 Hz GPU manifests were changed to pin `NVIDIA-GeForce-RTX-3090`. The 3090 pool also remained unscheduled, so both manifests now pin `NVIDIA-L40`; the 500 Hz reference remains on A10. Both 100 Hz GPU Jobs use 2 CPU / 4 GiB and two matching CPU threads. The 24-hour deadline is unchanged.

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
- Previous manifest resources: 4 CPU, 8 GiB memory, and one pinned RTX 3090 GPU; all four thread settings were 4.
- GPU requested: one `NVIDIA-GeForce-RTX-3090`; the image digest and 24-hour active deadline are pinned in both 100 Hz manifests.
- Third resubmission: Job/pod `afe-baseline-100hz` / `afe-baseline-100hz-x8fqb`, submitted `2026-12-08T21:58:46Z`. It ran on `hcc-nrp-shor-c6029.unl.edu` with the A10 selector and pinned image. Environment timestamps were `2026-12-08T21:59:48.223576Z` to `2026-12-08T22:00:20.195382Z`; exit code 1.
- Failure: the new loader creates 5-field record tuples after adding `patient_id`, but `_cache_manifest` still unpacked 4 fields. It stopped while loading the cache, before model training. The run PID was `510`; no `outputs/baseline_clean_100hz` directory or checkpoints were created. The pod is terminal and the failed Job has no active runner.
- The environment JSON, PID, and traceback were archived from the PVC to local `.nrp-transfer/baseline-x8fqb/results/baseline_100hz_logs`; the archive SHA-256 is `938d86585b24c76a6afd96814ecc950052fd1a762feec4bf5e1c21f834cfd54f`.
- Fix: commit `a50b525e86d53e2a3329c40e5262583677547124` changes `_cache_manifest` to ignore the patient-ID tuple field when hashing the signal cache inputs. The existing cache remains compatible and unchanged. The changed-file tar SHA-256 is `9c85e9206a8468c659aaf9c6e4d41202c67330af206ee2407e7e3767ad3b552c`; the Git bundle SHA-256 is `5b12f712520d9ad7acd5b0062925d60c2822d7926a0dee5440b8da7737e325d3`.
- The fix is synced on the PVC and `.synced_ref` matches `a50b525e86d53e2a3329c40e5262583677547124`. The 100 Hz cache and 500 Hz seed-0 checkpoint were verified intact; the failed attempt created no 100 Hz checkpoint/output directory.
- The failed Job was deleted after archiving its logs. The failure artifacts are saved both under the PVC `results/baseline_100hz_logs/attempts/afe-baseline-100hz-x8fqb/` and local ignored `.nrp-transfer/`; the short-lived helper pod was deleted.
- Corrected A10 retry: pod `afe-baseline-100hz-zstj4`, submitted `2026-12-08T22:25:48Z`; it remained Pending for 12 minutes without a node. Scheduler events still showed all eligible A10 GPUs occupied, so I deleted this no-process Job before switching both 100 Hz manifests to the pinned RTX 3090 pool.
- RTX 3090 retry: pod `afe-baseline-100hz-b2q2g`, submitted `2026-12-08T22:45:20Z` at 4 CPU / 8 GiB. It remained Pending without a node; events reported 29 nodes short on GPU, 19 on CPU, and 8 on memory. I deleted it before startup.
- Reduced-resource RTX 3090 retry: pod `afe-baseline-100hz-82fv4`, submitted at 2 CPU / 4 GiB. It remained Pending for 13 minutes without a node; events reported 29 nodes short on GPU, 10 on CPU, and 4 on memory. The cluster listed 52 RTX 3090 nodes and 17 L40 nodes. I deleted the pending Job and changed both 100 Hz manifests to pin `NVIDIA-L40` so the baseline and ADC sweep use the same GPU type.
- Intended command from `infra/nrp/runner.sh`: `python train_baseline.py baseline_clean_100hz.yaml --data-dir data/raw/ptbxl/ptb-xl-1.0.3 --data-cache outputs/ptbxl_cache_100hz --output-dir outputs/baseline_clean_100hz`
- Expected log and environment record: `results/baseline_100hz_logs/run.log` and `results/baseline_100hz_logs/environment.json`.
- L40 baseline Job/pod: `afe-baseline-100hz` / `afe-baseline-100hz-rbj65`; node `rci-tide-gpu-01.sdsu.edu`; actual GPU `NVIDIA L40`; image digest is recorded above. The pod was created at `2026-12-09T01:42:16Z`; the environment record shows the command started at `2026-12-09T01:43:45.300029Z` and finished at `2026-12-09T01:46:25.206580Z`, exit code 0. No live manifest patch or deadline change was made.
- The three clean seeds completed with best epochs 12, 5, and 14. Fold-10 test macro AUROC was 0.852544, 0.850363, and 0.852542 (mean 0.851817, population SD 0.001028); macro F1 was 0.626667, 0.620871, and 0.623351 (mean 0.623630, SD 0.002374). Each seed produced predictions for all 2,158 fold-10 records. The saved record IDs match the 500 Hz summary in the same order; each seed has 1,877 unique patient IDs.
- Small results and logs are copied locally under `results/baseline_clean_100hz/` and `results/baseline_100hz_logs/`; no checkpoints were copied. The transfer archive SHA-256 is `51d13547d0b40a0e7921eea75aabc79e4222004a2b3907a5b0d83fc1c6c8ec47`. The PVC cache and the 500 Hz seed-0 checkpoint were still present after the run. The completed Job and temporary helper pod were deleted after the artifacts were saved.
- The training runner resumes from progress/checkpoint files on the PVC. If the pod fails, first save its log, PID, and partial outputs and confirm no runner remains alive; then delete the failed Job and reapply `infra/nrp/baseline-100hz-job.yaml` to resume the same command.

### 100 Hz ADC bit sweep

- Job/pod: `afe-adc-bit-sweep-100hz` / `afe-adc-bit-sweep-100hz-rvvht`
- Node: `rci-tide-gpu-04.sdsu.edu`; pinned GPU product: `NVIDIA-L40`; namespace `cms-ml`; image digest is recorded above.
- Code commit: `0f4e9a3b05e8e425190424b73ce69cedb379d84f`.
- The pod was created while the L40 pool was busy and waited about 7 minutes for scheduling. The container started at `2026-12-09T02:05:44Z` and finished at `2026-12-09T02:07:06Z`. The Job completed 1/1 in 9 minutes 35 seconds. `environment.json` records command start `2026-12-09T02:06:30.611241Z`, finish `2026-12-09T02:07:05.637707Z`, and exit code 0. No live manifest patch or deadline change was made.
- Exact command: `python -u run.py sweep_adc_bits_100hz.yaml --data-dir data/raw/ptbxl/ptb-xl-1.0.3 --data-cache outputs/ptbxl_cache_100hz --baseline-dir outputs/baseline_clean_100hz --output-dir outputs/sweep_adc_bits_100hz --device cuda`; run PID was `493`.
- The run evaluated clean plus 6/8/10/12/16-bit conditions for seeds 0, 1, and 2 on all 2,158 official fold-10 records. Its clean reference matches the standalone 100 Hz baseline metrics for every seed. All 18 saved condition/seed prediction files have the same record IDs, patient IDs, and labels as the baseline.
- Mean macro AUROC by bit depth was 0.821933 ± 0.008559, 0.850038 ± 0.001291, 0.851679 ± 0.001030, 0.851841 ± 0.001055, and 0.851817 ± 0.001032. Mean macro F1 was 0.496030 ± 0.047402, 0.618971 ± 0.005074, 0.622963 ± 0.003031, 0.623457 ± 0.001752, and 0.623695 ± 0.002339. Eight bits was the lowest tested point within 1% of clean mean AUROC; 6 bits failed. The 6-bit F1 varied substantially across seeds, with seed 2 at 0.429072.
- The small results and logs are copied locally to `results/adc_bit_depth_sweep_100hz/` and `results/adc_bit_sweep_100hz_logs/`; checkpoints were excluded. The transfer archive SHA-256 is `977ec767fe43a2c31bf9318956dc0386ec2fadf0e631b089a9631179fe6bc9f4`.
- Cross-rate analysis command: `python analysis/plot_adc_bit_depth_cost.py --summary results/adc_bit_depth_sweep/summary.json --summary results/adc_bit_depth_sweep_100hz/summary.json --metrics-output analysis/adc_bit_depth_cost_metrics_sample_rates.json --figure-dir figures/sample_rate_adc_cost`. It passed the exact fold-10 record-ID and model-seed checks and generated PNG/PDF plots. Error bars are population SD across model seeds, not patient-level confidence intervals. Energy values remain sensitivity proxies, not measured power.
- The completed sweep Job and temporary helper pod were deleted after the artifacts were saved.

## Next steps

1. Retrieve or regenerate per-record predictions for the 500 Hz run, then run the documented paired patient-cluster bootstrap across the matched fold-10 records.
2. Replace the relative energy proxy with component-specific ADC and AFE power, area, and price data before making hardware-cost claims.
