#!/bin/bash
set -euo pipefail
cd /mnt/drive/rohan/audio-deepfake-detection
source activate.sh
export PYTHONPATH="$PWD/src:$PWD" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TZ=Asia/Kolkata
# The successful original source controller and logger must finish first.
bash scripts/experiments/lacf_moe_random_anchors/run.sh train
python -u -B -m scripts.experiments.lacf_moe_random_anchors.evaluate prepare
bash scripts/experiments/lacf_moe_random_anchors/run.sh evaluate
