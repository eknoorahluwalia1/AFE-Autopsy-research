# AFE Autopsy

AFE Autopsy is a simulation study of how wearable ECG hardware imperfections affect
ECG diagnostic classification. We pass public PTB-XL recordings through a modeled
analog front end (AFE), then compare classifier performance against a clean-signal
baseline. The main goal is to find which hardware limitations matter most and how
little hardware is needed to stay close to clean-signal performance.

The first implementation milestones are a reproducible clean-data baseline and a
runner for testing that fixed model on AFE-corrupted signals. Both use lead II, the
500 Hz PTB-XL records, and PTB-XL's official patient-level folds. The target is
multi-label classification into the five diagnostic superclasses NORM, MI, STTC, CD,
and HYP. These are diagnostic categories, not an arrhythmia-only label set.

## Get the data

Install the Python dependencies and a PyTorch build that matches your machine. For
the AMD MI300X, install the ROCm build of PyTorch as described by the official
PyTorch instructions.

```powershell
pip install -r requirements.txt
python data/download.py ptbxl
```

This downloads PTB-XL to `data/raw/ptbxl`. Cite PTB-XL and PhysioNet as their pages
instruct. Data files are ignored by Git.

## Train the clean baseline

```powershell
python train_baseline.py
```

The command reads `baseline_clean.yaml`, trains one small 1D ResNet per configured
seed, uses folds 1-8 for training and fold 9 for validation, then evaluates the
selected checkpoint on fold 10. It reports macro AUROC, macro F1, and per-class
AUROC. Checkpoints, per-seed histories, and a seed summary go under
`outputs/baseline_clean/` and are not committed.

The defaults are a starting point for the first baseline, not reported results.
No model results are included in the repository.

## Evaluate the fixed model on corrupted signals

After training the clean baseline, the runner applies each AFE condition to the
official fold-10 test records and evaluates the matching clean-trained checkpoint.
It does not retrain the model. The existing sweep configs cover high-pass cutoff,
CMRR with electrode mismatch, and ADC resolution:

~~~powershell
python run.py sweep_highpass.yaml
python run.py sweep_cmrr_mismatch.yaml
python run.py sweep_adc_bits.yaml
~~~

Results go to a folder named for the sweep under outputs. The summary.json and
results.csv files include clean and corrupted metrics for each model seed, per-class
AUROC, and the drop from clean performance in percentage points. A positive drop
means the corrupted signal scored worse. The runner uses a repeatable, different AFE
noise seed for each record, then evaluates the same corrupted records for every model
seed. It also refers the ADC output back to the ECG input scale used during training.

The sweep must keep analog_fs and fs_out at the clean model's sampling rate
(500 Hz with the current baseline). Sample-rate sweeps need a separately trained
matching baseline. Use --baseline-dir, --data-dir, or --output-dir to override
the default paths.

## Project plan

See [PLAN.md](PLAN.md) for the research questions, hypotheses, planned sweeps, and
validation limits. The paper is a simulation study. Simulated-noise realism and
hardware cost estimates will need to be reported with their assumptions, and no
result from this repository alone establishes device or clinical performance.
