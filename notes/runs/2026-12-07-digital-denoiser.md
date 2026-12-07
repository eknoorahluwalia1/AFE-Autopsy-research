# Digital denoiser (H4) pilot

Date: 2026-12-07

## Design

The pilot tests whether a small 1D residual denoiser can recover information lost
through the 1 Hz high-pass AFE condition. It trains on paired clean and corrupted
PTB-XL lead II waveforms from folds 1-8, selects each seed's checkpoint by fold-9
reconstruction MSE, then evaluates clean, corrupted, and denoised signals with
the matching clean-trained ResNet checkpoint on fold 10.

PTB-XL 1.0.3 has 21,388 labeled records here: 17,084 train, 2,146 validation,
and 2,158 test records. Signals are 500 Hz and 10 seconds. The cached AFE
condition uses a first-order 1 Hz high-pass filter, with no injected noise,
16-bit ADC, and 120 dB CMRR. The classifier seeds are 0, 1, and 2; best denoiser
epochs were 30, 9, and 29.

The primary metric is macro AUROC. The predeclared pilot criterion is a mean
paired-seed recovery of at least half of a positive clean-to-corrupted fold-10
macro-AUROC gap. Seed variation does not measure uncertainty across patients or
test splits.

## Results

Means and standard deviations are across the three matched seeds.

| Signal | Macro AUROC | Macro F1 |
|---|---:|---:|
| Clean | 0.853260 ± 0.000741 | 0.630852 ± 0.005139 |
| 1 Hz high-pass | 0.837312 ± 0.004002 | 0.611225 ± 0.012828 |
| Denoised | 0.846129 ± 0.003098 | 0.607403 ± 0.008889 |

The denoiser recovers a mean 0.559618 (SD 0.096950) of the positive macro-AUROC
gap, passing the pilot criterion. Its macro AUROC is 0.008817 above the raw
high-pass signal and 0.007131 below clean. Macro F1 moves in the other direction:
it is 0.003823 below the raw high-pass result and remains below clean.

| Class | Clean AUROC | High-pass AUROC | Denoised AUROC |
|---|---:|---:|---:|
| NORM | 0.899243 | 0.874261 | 0.890533 |
| MI | 0.824045 | 0.821181 | 0.819792 |
| STTC | 0.873820 | 0.855352 | 0.865326 |
| CD | 0.866118 | 0.866541 | 0.862894 |
| HYP | 0.803072 | 0.769226 | 0.792097 |

Mean fold-10 waveform MSE falls from 0.007352 to 0.004273 mV² (41.9%); RMSE
falls from 0.085742 to 0.064862 mV. The reconstruction improvement and AUROC
recovery are promising pilot signals, but the lower macro F1 makes the result
mixed. This is one lead and one official test fold, and it does not establish
clinical performance or generalization to other patients, leads, or splits.

## NRP execution and recovery

- Context: `nautilus`; namespace: `cms-ml`; PVC: `afe-autopsy-data`, mounted at
  `/data/AFE-Autopsy-research`.
- Job name: `afe-digital-denoiser`. Image:
  `pytorch/pytorch@sha256:77f17f843507062875ce8be2a6f76aa6aa3df7f9ef1e31d9d7432f4b0f563dee`.
- The first pod, `afe-digital-denoiser-f5vt9`, ran on
  `hcc-nrp-shor-c5825.unl.edu` with an A10 request. It started at
  2026-12-07 21:42:08 UTC and exited 128 at 21:43:38 UTC, before training, on
  commit `cd155739ddff7936c59acb9edb13ff84ae7b8e88`. The synced commit marker
  retained a Windows newline, so Git rejected the SHA.
- The second pod, `afe-digital-denoiser-qwqcf`, ran on
  `hcc-nrp-shor-c5825.unl.edu` with an NVIDIA A10. Runner timestamps were
  21:52:52-22:06:19 UTC on commit
  `492178d6d55e6fb3d7fc77bde8e2ed476818be34`. Training and checkpoints completed,
  then evaluation failed because the classifier input had shape `[1,32,5000]`
  instead of `[N,1,L]`.
- The successful evaluation pod, `afe-digital-denoiser-qthz8`, ran on
  `gpu-16.nrp.mghpcc.org` with an NVIDIA A10, using commit
  `01e475b33088de3aca8508272e4cf4b30bef3a46`. The runner started at
  `2026-12-07T22:17:16.468185Z`, finished at `2026-12-07T22:23:36.837076Z`, and
  exited 0. It reused the completed checkpoints from the second attempt.
- No live Job edits were made. `activeDeadlineSeconds` was 86400. A brief GPU
  monitor sample during evaluation showed the process waiting on PVC page I/O;
  a later sample reached 16% utilization. Sustained utilization above 40% was
  not observed or claimed.
- Logs and partial outputs from the failed attempts were preserved locally under
  the ignored `.nrp-transfer/` directory. The final results archive was copied
  from the PVC and all 12 included files matched their PVC SHA256 hashes. The
  archive SHA256 is
  `82a98ac082b93bfe9b0e67e04208ce5684ca90c124d03bbb6c758603ed01f4f5`.
- After transfer, a cluster query returned no Jobs with
  `app=afe-digital-denoiser` and no transfer helper pods with
  `app=afe-autopsy-transfer` in `cms-ml`.

Exact successful/resume command:

```bash
python -u train_denoiser.py digital_denoiser.yaml \
  --data-dir data/raw/ptbxl/ptb-xl-1.0.3 \
  --data-cache outputs/ptbxl_cache \
  --baseline-dir outputs/baseline_clean \
  --corrupted-cache-dir outputs/sweep_highpass_retrained/condition_004 \
  --output-dir outputs/digital_denoiser_hp1 \
  --require-corrupted-cache
```

## Metric verification

The final prediction file contains 6,474 rows: 2,158 fold-10 records for each
of three seeds. An independent recomputation of macro AUROC, macro F1, and all
five class AUROCs matched the saved summary to absolute tolerance `1e-12`. The
per-seed predictions and reconstruction metrics are in the NRP results
directory `outputs/digital_denoiser_hp1/`.
