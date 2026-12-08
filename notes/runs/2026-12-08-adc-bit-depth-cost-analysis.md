# ADC bit-depth and cost sensitivity: completed NRP experiment

## Status

The A10 Job completed successfully. It evaluated all 15 combinations of five ADC
resolutions and three model seeds on the official PTB-XL fold-10 records. The
result files were copied from the PVC, checked against the recorded PVC hashes,
and passed through `analysis/plot_adc_bit_depth_cost.py`. The figure and metrics
are in `figures/` and `analysis/adc_bit_depth_cost_metrics.json`.

## Run context

- Run date: 2026-12-08 (UTC)
- Cluster context: `nautilus`
- Namespace: `cms-ml`
- PVC: `afe-autopsy-data` (50 GiB RWX, `rook-cephfs`)
- Source commit: `61d8b33e5c7ce23b984a1d74531767a8674cacea`
- Job: `afe-adc-bit-sweep`
- Experiment pod: `afe-adc-bit-sweep-cqwfc`
- Node: `hcc-nrp-shor-c5905.unl.edu`
- GPU: `NVIDIA-A10`
- Image: `pytorch/pytorch@sha256:77f17f843507062875ce8be2a6f76aa6aa3df7f9ef1e31d9d7432f4b0f563dee`
- Job start / completion: `2026-12-08T07:42:35Z` / `2026-12-08T08:13:09Z`
- Container start / finish: `2026-12-08T08:08:36Z` / `2026-12-08T08:13:05Z`
- Runner start / finish: `2026-12-08T08:09:50.324350Z` / `2026-12-08T08:13:05.027734Z`
- Runner duration: about 3m 15s; Job duration includes about 26 minutes in the queue
- Job requests and limits: 4 CPU, 16 GiB memory, 20 GiB ephemeral storage, 1 GPU
- Live Job edits: none
- Result transfer helper: `afe-adc-results-transfer` on `gpn-fiona.usd.edu`; a later
  Kubernetes check returned NotFound, so no transfer helper remains

The AFE sweep isolates quantization at 500 Hz. It uses lead II, 2,158 labeled
fold-10 records, seeds 0–2, zero configured input noise, zero mains amplitude,
and a fixed clean-trained classifier. These results do not include a noisy or
otherwise realistic analog front end.

## Metrics

Values are mean ± population SD across the three model seeds. All seeds use the
same official fold-10 records. The acceptance gate is at least 99% of the clean
mean macro AUROC (clean mean: 0.853260; gate: 0.844727).

| ADC bits | Macro AUROC | Macro F1 | Relative bit rate | Relative energy proxy | Passes AUROC gate |
|---:|---:|---:|---:|---:|:---:|
| 6 | 0.805719 ± 0.004625 | 0.417916 ± 0.013748 | 0.375 | 0.00097656 | No |
| 8 | 0.852245 ± 0.000128 | 0.627614 ± 0.006546 | 0.500 | 0.00390625 | Yes |
| 10 | 0.853031 ± 0.000599 | 0.630439 ± 0.004327 | 0.625 | 0.01562500 | Yes |
| 12 | 0.853260 ± 0.000766 | 0.630352 ± 0.004826 | 0.750 | 0.06250000 | Yes |
| 16 | 0.853257 ± 0.000739 | 0.630759 ± 0.005156 | 1.000 | 1.00000000 | Yes |

Eight bits is the lowest tested setting that passes the AUROC gate. Its macro
AUROC is 0.102 percentage points below the clean mean, and its macro F1 is 0.324
points below the clean mean. The 6-bit setting loses 4.754 AUROC points and
21.294 F1 points. The 10–16-bit settings are numerically close on this fold.

The bit-rate values are exact ratios at the same sample rate. The energy values
are only a proxy that assumes conversion energy doubles for each added bit and
scales linearly with sample rate. The 8-bit value is 1/256 of the 16-bit proxy;
this is not a measured power saving. The error bars show model-seed variation on
one test fold, not patient-level or split-level confidence intervals.

![ADC bit-depth performance and relative cost](../../figures/ptbxl_adc_bit_depth_cost_frontier.png)

The next cost experiment should add matched clean baselines and ADC sweeps at
other sample rates. This run only supports a bit-depth comparison at 500 Hz.

## Artifacts and hashes

The six transferred text artifacts are archived in
`results/adc_bit_depth_sweep/`. Large model checkpoints were left on the PVC and
excluded from the result transfer. SHA-256 hashes below are for the local copies;
the summary, progress, environment, and run-log hashes match the values checked
on the PVC during transfer.

| File | SHA-256 |
|---|---|
| `summary.json` | `631a822d8cc1e19d2366f2529736d59b23f9fd1a912616cedb42da786b1dd6e2` |
| `progress.json` | `a0955082bbb601e596eaa834cf747e5f37e551cdbedc7b49df978dd9977336ac` |
| `config.yaml` | `4c6e169c5305ef7b7f972d14ca324eab87a2eb6eec8741ffde8cd8d736e944f3` |
| `results.csv` | `c00abdb35ae6daf6989416d142f6b5c09ca60890aa28c82797e5481e2dce793c` |
| `environment.json` | `ee2efcf9b5686438958fb689b9b34a849a4023bfc0adc36feaa6ef49900b6287` |
| `run.log` | `6895ddafd86aedfdeda4a8780c94101986750b69299f4a7cb6e06fb3ff5aa3a6` |

## Exact run command

```bash
python -u run.py sweep_adc_bits.yaml \
  --data-dir data/raw/ptbxl/ptb-xl-1.0.3 \
  --data-cache outputs/ptbxl_cache \
  --baseline-dir outputs/baseline_clean \
  --output-dir outputs/sweep_adc_bits \
  --device cuda
```

The runner resumes completed bit-depth conditions from
`outputs/sweep_adc_bits/progress.json`. The checked-in result summary can be used
to regenerate the figure and metrics with `python analysis/plot_adc_bit_depth_cost.py`.
