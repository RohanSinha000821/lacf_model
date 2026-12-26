#!/bin/bash
set -euo pipefail
cd /mnt/drive/rohan/audio-deepfake-detection
source activate.sh
export PYTHONPATH="$PWD/src:$PWD" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TZ=Asia/Kolkata
bash scripts/experiments/lacf_moe_seed_robustness/run.sh train ssh2
CUDA_VISIBLE_DEVICES='' python -u -B -m scripts.experiments.lacf_moe_seed_robustness.evaluate prepare
bash scripts/experiments/lacf_moe_seed_robustness/run.sh evaluate
CUDA_VISIBLE_DEVICES='' python -u -B -m scripts.experiments.lacf_moe_seed_robustness.report
