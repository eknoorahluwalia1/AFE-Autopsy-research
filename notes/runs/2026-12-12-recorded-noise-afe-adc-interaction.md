# Recorded noise × nominal AFE chain interaction

## Question and protocol

Does the modeled filter-and-ADC chain change how recorded NSTDB noise affects
the fixed PTB-XL classifier? This follow-up uses lead II at 500 Hz and official
fold 10 (2,158 records from 1,877 patients), with the same three clean-trained
ResNets used in the recorded-noise analyses.

The chain linearly interpolates each 500 Hz waveform to a 1 kHz analog grid,
applies a zero-state causal Butterworth 0.05 Hz first-order high-pass and 150 Hz
second-order low-pass, samples back to 500 Hz, and quantizes with an ideal
8-bit ADC over ±5 mV (39.0625 µV per step). This is one wideband operating
point, not a filter sweep. For baseline wander (`bw`), electrode motion (`em`),
and muscle artifact (`ma`), the run uses five assignments of 360 NSTDB windows
at a pooled 12 dB SNR.

Four paired inputs are evaluated for each record: clean, clean through the AFE
chain, recorded noise without the chain, and recorded noise through the chain.
The primary contrast is
`(chain effect with recorded noise) − (chain effect on clean input)`, in
macro-AUROC percentage points. Each of the 45 source × assignment × model-seed
contrasts uses 5,000 paired patient-cluster bootstrap draws.

## Results

The 45 AUROC interaction estimates ranged from −0.048 to +0.193 pp, with an
overall mean of +0.056 pp. One of 45 pointwise 95% patient intervals excluded
zero. Every interval stayed inside the ±0.853 pp band, which is 1% of the mean
clean AUROC (0.853258). Two of 45 macro-F1 intervals excluded zero; neither
metric has a multiplicity adjustment, so these are nominal results. The
largest achieved-SNR deviation from 12 dB was 4.63 × 10⁻⁷ dB, and no ADC
samples clipped.

| Noise source | Mean interaction (pp) | Point-estimate range (pp) | AUROC intervals excluding zero |
|---|---:|---:|---:|
| Baseline wander (`bw`) | +0.061 | −0.048 to +0.193 | 1/15 |
| Electrode motion (`em`) | +0.067 | −0.035 to +0.125 | 0/15 |
| Muscle artifact (`ma`) | +0.039 | −0.030 to +0.178 | 0/15 |

The estimates are small at this specific chain setting. They do not show a
large, consistent change in the modeled AFE-chain effect under 12 dB recorded
noise. The five assignments reuse the same NSTDB recordings, and each patient
interval is conditional on its assignment and model seed. Those intervals are
not independent recording sessions or test cohorts.

## Limits and provenance

Only the 0.05/150 Hz filter pair, 8-bit ±5 mV ADC, 12 dB SNR, lead II, and
PTB-XL fold 10 were tested here. Other filter corners, operating points,
cohorts, and model families remain open. This is a signal-processing
simulation. It does not measure AFE hardware, power, board area, or full-system
cost.

The checkpoint SHA256 values match the archived official clean-model hashes.
The fold-10 prediction archives were not alongside those checkpoints, so the
run regenerated clean predictions from the matching checkpoint files rather
than checking them against saved prediction arrays. The aggregate JSON contains
summary metrics only; per-record predictions remain on the research PVC.

## Artifacts

- Aggregate results: [`analysis/recorded_noise_afe_adc_interaction.json`](../../analysis/recorded_noise_afe_adc_interaction.json)
- Figure: [`figures/recorded_noise_afe_adc_interaction.png`](../../figures/recorded_noise_afe_adc_interaction.png) and [vector PDF](../../figures/recorded_noise_afe_adc_interaction.pdf)
- Figure generator: [`figures/gen_fig_recorded_noise_afe_adc_interaction.py`](../../figures/gen_fig_recorded_noise_afe_adc_interaction.py)
- Analysis: [`analysis/recorded_noise_afe_adc_interaction.py`](../../analysis/recorded_noise_afe_adc_interaction.py)
- NRP job: [`infra/nrp/recorded-noise-afe-adc-interaction-job.yaml`](../../infra/nrp/recorded-noise-afe-adc-interaction-job.yaml)

The successful NRP job was `afe-recorded-noise-afe-adc-interaction-retry1`.
It reads the existing PTB-XL and NSTDB files and fixed baseline checkpoints
from the research PVC. To rerun it there, create the experiment ConfigMap from
the analysis script and apply the job manifest:

```bash
kubectl -n cms-ml create configmap afe-recorded-noise-afe-adc-interaction \
  --from-file=recorded_noise_afe_adc_interaction.py=analysis/recorded_noise_afe_adc_interaction.py \
  --dry-run=client -o yaml | kubectl apply -f -
kubectl apply -f infra/nrp/recorded-noise-afe-adc-interaction-job.yaml
```

The job runs:

```bash
python -u /experiment/recorded_noise_afe_adc_interaction.py \
  --ptbxl data/raw/ptbxl/ptb-xl-1.0.3 \
  --nstdb /data/recorded-noise-classifier/nstdb \
  --baseline-dir outputs/baseline_clean \
  --predictions-dir outputs/recorded_noise_afe_adc_interaction_20261212/predictions \
  --output outputs/recorded_noise_afe_adc_interaction_20261212/results.json \
  --assignment-seeds 20261209 20261210 20261211 20261212 20261213 \
  --sources bw em ma --replicates 5000 --bootstrap-seed 20261212 \
  --hp-cutoff-hz 0.05 --lp-cutoff-hz 150 \
  --device cuda --batch-size 64
```
