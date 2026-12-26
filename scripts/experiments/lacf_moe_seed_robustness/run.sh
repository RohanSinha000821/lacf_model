#!/bin/bash
set -euo pipefail
cd /mnt/drive/rohan/audio-deepfake-detection
source activate.sh
export PYTHONPATH="$PWD/src:$PWD" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TZ=Asia/Kolkata
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
mode=${1:?Specify train or evaluate}
case "$mode" in
train) module=train; host=${2:?Specify ssh1 or ssh2}; launch=outputs/experiments/lacf_moe_seed_robustness/launch/$host ;;
evaluate) module=evaluate; launch=outputs/experiments/lacf_moe_seed_robustness/evaluations/launch ;;
*) exit 2 ;;
esac
test -f "$launch/provenance.json"
exec 9>"$launch/controller.lock"
flock -n 9
test ! -e "$launch/console.log"
set +e
args=(run)
if [[ "$mode" == train ]]; then args+=(--host "$host"); fi
python -u -B -m "scripts.experiments.lacf_moe_seed_robustness.$module" "${args[@]}" 2>&1 | tee "$launch/console.log"
codes=("${PIPESTATUS[@]}")
python - "$launch" "${codes[0]}" "${codes[1]}" <<'PY'
import json,sys,time
from pathlib import Path
p=Path(sys.argv[1]);a,b=map(int,sys.argv[2:])
v=dict(process_exit=a,logger_exit=b,unix_time=time.time(),automatic_retry=False,
       verified_complete=a==0 and b==0 and (p/'complete.json').is_file())
with (p/'exit.json').open('x') as f:json.dump(v,f,indent=2)
sys.exit(0 if v['verified_complete'] else 1)
PY
