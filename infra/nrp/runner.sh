#!/usr/bin/env bash
set -euo pipefail

repo_dir=/data/AFE-Autopsy-research
phase=${PHASE:?PHASE must be set}

if ! command -v git >/dev/null 2>&1; then
  apt-get update
  apt-get install -y --no-install-recommends git
  rm -rf /var/lib/apt/lists/*
fi

git config --global --add safe.directory "$repo_dir"
cd "$repo_dir"

sync_commit=${SYNC_COMMIT:-}
if [[ -n "${SYNC_COMMIT_FILE:-}" ]]; then
  sync_commit=$(tr -d '\r\n' < "$SYNC_COMMIT_FILE")
fi
if [[ -n "$sync_commit" || -n "${SYNC_BUNDLE:-}" ]]; then
  : "${sync_commit:?SYNC_COMMIT or SYNC_COMMIT_FILE must be set when syncing a bundle}"
  : "${SYNC_BUNDLE:?SYNC_BUNDLE must be set when syncing a bundle}"
  git fetch "$SYNC_BUNDLE" HEAD
  git update-ref HEAD "$sync_commit"
  git reset --hard HEAD
  printf '%s\n' "$sync_commit" > "$repo_dir/.synced_ref"
fi

case "$phase" in
  dataset-download)
    log_dir=results/dataset_download_logs
    command=(/bin/bash -lc 'python -m physionet download ptb-xl --version 1.0.3 --output data/raw/ptbxl --source auto --jobs 4 && python -m physionet verify data/raw/ptbxl/ptb-xl-1.0.3')
    ;;
  ptbxl-cache)
    log_dir=results/ptbxl_cache_logs
    command=(python -m data.cache_ptbxl data/raw/ptbxl/ptb-xl-1.0.3 \
      --cache-dir outputs/ptbxl_cache --lead II --sampling-rate 500 --duration-seconds 10)
    ;;
  ptbxl-cache-100hz)
    log_dir=results/ptbxl_100hz_cache_logs
    command=(python -m data.cache_ptbxl data/raw/ptbxl/ptb-xl-1.0.3 \
      --cache-dir outputs/ptbxl_cache_100hz --lead II --sampling-rate 100 --duration-seconds 10)
    ;;
  baseline)
    log_dir=results/baseline_logs
    command=(python train_baseline.py baseline_clean.yaml \
      --data-dir data/raw/ptbxl/ptb-xl-1.0.3 \
      --data-cache outputs/ptbxl_cache \
      --output-dir outputs/baseline_clean)
    ;;
  baseline-100hz)
    log_dir=results/baseline_100hz_logs
    command=(python train_baseline.py baseline_clean_100hz.yaml \
      --data-dir data/raw/ptbxl/ptb-xl-1.0.3 \
      --data-cache outputs/ptbxl_cache_100hz \
      --output-dir outputs/baseline_clean_100hz)
    ;;
  recovery-precompute)
    log_dir=results/recovery_precompute_logs
    command=(python train_recovery.py sweep_highpass.yaml \
      --data-dir data/raw/ptbxl/ptb-xl-1.0.3 \
      --output-dir outputs/sweep_highpass_retrained \
      --device cpu --prepare-data-only)
    ;;
  recovery)
    log_dir=results/recovery_logs
    command=(python train_recovery.py sweep_highpass.yaml \
      --data-dir data/raw/ptbxl/ptb-xl-1.0.3 \
      --data-cache outputs/ptbxl_cache \
      --baseline-dir outputs/baseline_clean \
      --output-dir outputs/sweep_highpass_retrained)
    ;;
  highpass-patient-ci)
    log_dir=results/highpass_patient_ci_logs
    command=(python -u -m analysis.highpass_patient_ci \
      --config sweep_highpass.yaml \
      --ptbxl data/raw/ptbxl/ptb-xl-1.0.3 \
      --data-cache outputs/ptbxl_cache \
      --baseline-dir outputs/baseline_clean \
      --recovery-root outputs/sweep_highpass_retrained \
      --output-dir outputs/highpass_patient_ci \
      --summary-output analysis/highpass_patient_bootstrap.json \
      --figure-output figures/highpass_patient_ci.png \
      --device auto \
      --replicates 10000)
    ;;
  recovery-patient-ci)
    log_dir=results/recovery_patient_ci_logs
    command=(python -u -m analysis.export_recovery_patient_predictions \
      --config sweep_highpass.yaml \
      --ptbxl data/raw/ptbxl/ptb-xl-1.0.3 \
      --data-cache outputs/ptbxl_cache \
      --baseline-dir outputs/baseline_clean \
      --recovery-root outputs/sweep_highpass_retrained \
      --device cuda \
      --replicates 10000)
    ;;
  dsp-baseline)
    log_dir=results/dsp_baseline_logs
    command=(python train_dsp_baseline.py dsp_baseline.yaml \
      --data-dir data/raw/ptbxl/ptb-xl-1.0.3 \
      --data-cache outputs/ptbxl_cache \
      --output-dir outputs/dsp_baseline)
    ;;
  lowpass-classifier)
    log_dir=results/lowpass_classifier_logs
    command=(python -u run.py sweep_lowpass_classifier.yaml \
      --data-dir data/raw/ptbxl/ptb-xl-1.0.3 \
      --data-cache outputs/ptbxl_cache \
      --baseline-dir outputs/baseline_clean \
      --output-dir outputs/lowpass_classifier \
      --device cuda)
    ;;
  cmrr-mismatch-classifier)
    log_dir=results/cmrr_mismatch_classifier_100mv_logs
    command=(/bin/bash -lc 'nvidia-smi --query-gpu=name --format=csv,noheader; exec python -u run.py sweep_cmrr_mismatch_100mv.yaml \
      --data-dir data/raw/ptbxl/ptb-xl-1.0.3 \
      --data-cache outputs/ptbxl_cache \
      --baseline-dir outputs/baseline_clean \
      --output-dir outputs/cmrr_mismatch_classifier_100mv \
      --device cuda')
    ;;
  adc-bit-sweep)
    log_dir=results/adc_bit_sweep_logs
    command=(python -u run.py sweep_adc_bits.yaml \
      --data-dir data/raw/ptbxl/ptb-xl-1.0.3 \
      --data-cache outputs/ptbxl_cache \
      --baseline-dir outputs/baseline_clean \
      --output-dir outputs/sweep_adc_bits \
      --device cuda)
    ;;
  adc-bit-sweep-predictions)
    log_dir=results/adc_bit_sweep_prediction_logs
    command=(python -u run.py sweep_adc_bits.yaml \
      --data-dir data/raw/ptbxl/ptb-xl-1.0.3 \
      --data-cache outputs/ptbxl_cache \
      --baseline-dir outputs/baseline_clean \
      --output-dir outputs/sweep_adc_bits_patient_ci \
      --device cuda)
    ;;
  adc-bit-sweep-100hz)
    log_dir=results/adc_bit_sweep_100hz_logs
    command=(python -u run.py sweep_adc_bits_100hz.yaml \
      --data-dir data/raw/ptbxl/ptb-xl-1.0.3 \
      --data-cache outputs/ptbxl_cache_100hz \
      --baseline-dir outputs/baseline_clean_100hz \
      --output-dir outputs/sweep_adc_bits_100hz \
      --device cuda)
    ;;
  antialias-classifier)
    log_dir=results/antialias_classifier_logs
    command=(python -u -m analysis.run_antialias_classifier_sweep sweep_antialias_classifier.yaml \
      --data-dir data/raw/ptbxl/ptb-xl-1.0.3 \
      --data-cache-500hz outputs/ptbxl_cache \
      --data-cache-100hz outputs/ptbxl_cache_100hz \
      --baseline-dir outputs/baseline_clean_100hz \
      --output-dir outputs/antialias_classifier \
      --device cuda)
    ;;
  digital-denoiser)
    log_dir=results/digital_denoiser_logs
    command=(python -u train_denoiser.py digital_denoiser.yaml \
      --data-dir data/raw/ptbxl/ptb-xl-1.0.3 \
      --data-cache outputs/ptbxl_cache \
      --baseline-dir outputs/baseline_clean \
      --corrupted-cache-dir outputs/sweep_highpass_retrained/condition_004 \
      --output-dir outputs/digital_denoiser_hp1 \
      --require-corrupted-cache)
    ;;
  *)
    echo "Unknown PHASE: $phase" >&2
    exit 2
    ;;
esac

mkdir -p "$log_dir"
environment_file="$log_dir/environment.json"
python - "$environment_file" "${command[@]}" <<'PY'
import json
import os
import subprocess
import sys
from datetime import datetime, timezone

payload = {
    "phase": os.environ["PHASE"],
    "started_at_utc": datetime.now(timezone.utc).isoformat(),
    "namespace": os.environ.get("POD_NAMESPACE"),
    "pod_name": os.environ.get("POD_NAME"),
    "node_name": os.environ.get("NODE_NAME"),
    "gpu_product": os.environ.get("GPU_PRODUCT") or None,
    "image": os.environ.get("IMAGE_REF"),
    "commit": subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True
    ).strip(),
    "command": sys.argv[2:],
}
if payload["gpu_product"] is None:
    try:
        payload["gpu_product"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).splitlines()[0]
    except (FileNotFoundError, subprocess.CalledProcessError, IndexError):
        pass
with open(sys.argv[1], "w", encoding="utf-8") as stream:
    json.dump(payload, stream, indent=2)
    stream.write("\n")
PY

python -m pip install --disable-pip-version-check --no-cache-dir \
  --requirement infra/nrp/requirements.txt

nohup "${command[@]}" >"$log_dir/run.log" 2>&1 &
run_pid=$!
printf '%s\n' "$run_pid" >"$log_dir/run.pid"
set +e
wait "$run_pid"
run_status=$?
set -e
RUN_STATUS="$run_status" python - "$environment_file" <<'PY'
import json
import os
import sys
from datetime import datetime, timezone

path = sys.argv[1]
with open(path, encoding="utf-8") as stream:
    payload = json.load(stream)
payload["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
payload["exit_code"] = int(os.environ["RUN_STATUS"])
with open(path, "w", encoding="utf-8") as stream:
    json.dump(payload, stream, indent=2)
    stream.write("\n")
PY
exit "$run_status"
