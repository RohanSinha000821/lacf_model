#!/usr/bin/env bash
set -uo pipefail
cd /mnt/drive/rohan/audio-deepfake-detection || exit 1
source activate.sh
export PYTHONPATH="$PWD/src:$PWD"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8
# Preserve the process-local workaround already validated for PyTorch2.8's
# oversized split-block release issue; this does not change model arithmetic.
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:65536
host=${1:?ssh1 or ssh2}
mode=${2:-run}
attempt=${3:-}
case "$host:$mode" in ssh1:run|ssh2:run|ssh1:probe|ssh2:probe) ;; *) exit 2 ;; esac
launch="outputs/experiments/lacf_moe_live_audio/launch/$host"
attempt_args=()
if [[ -n "$attempt" ]]; then
    [[ "$attempt" =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$ ]] || exit 2
    launch="outputs/experiments/lacf_moe_live_audio/attempts/$attempt/launch/$host"
    attempt_args=(--attempt "$attempt")
fi
log="$launch/${mode}.log"
exitfile="$launch/${mode}_exit.json"
if [[ -e "$log" || -e "$exitfile" ]]; then echo 'Existing attempt preserved'; exit 1; fi
python -u -B -m scripts.experiments.lacf_moe_live_audio.train "$mode" --host "$host" "${attempt_args[@]}" 2>&1 | tee "$log"
statuses=("${PIPESTATUS[@]}")
python - "$exitfile" "${statuses[@]}" <<'PY'
import json,sys,time
with open(sys.argv[1],'x')as stream:
    json.dump(dict(unix_time=time.time(),python_exit=int(sys.argv[2]),logger_exit=int(sys.argv[3])),stream,indent=2)
PY
[[ ${statuses[0]} -eq 0 && ${statuses[1]} -eq 0 ]]
