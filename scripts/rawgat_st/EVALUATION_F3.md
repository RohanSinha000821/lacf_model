# RawGAT-ST F3 native P1 evaluation

Owner authorized this evaluation on 16 December 2026. Use seed1234 selected
checkpoint epoch9 after completed epoch14 early stopping, source macro EER
1.9172151381%. The original producer completed successfully, including fresh
ALL-source reload, canonical CSV export and exact calibration. No recovery or
refitting is needed.

`evaluate_f3.py` reuses existing RawGAT source-history/CSV/parity helpers and the
same shared target scoring/metrics as F1/F2. Verify successful producer exit and
completion binding, source-only history/checkpoints/update counts, runtime bytes,
canonical source train/dev membership, every source CSV in original ID order,
ALL-source reload proof and exact calibration. Fresh first/middle/tail GPU parity
on ASV2019, CFAD and SpeechFake development must pass before opening ASV5 eval.
Historical full verification and fresh bounded parity are labelled separately.

Preserve FP32, batch1, first64600 samples after16kHz resampling/repeat-short/no
normalization, spoof-minus-bona-fide logits and selected BatchNorm state.
Matmul TF32off/cuDNN TF32on/deterministic/no benchmark;8workers/prefetch2/pinned/
CPU2. CPU resource gate requires no other compute processes,10GiB free GPU
(4GiB tensors+2GiB overhead+4GiB shared) and12GiB available RAM. SSH2 jobs are
untouched. No feature/audio cache writes, crop/precision fallback or skipped files.

```bash
source activate.sh
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=src:. \
  python scripts/rawgat_st/evaluate_f3.py --verify-only
# Authorized fresh launch only; never duplicate/retry an existing attempt:
PYTHONPATH=src:. HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python scripts/rawgat_st/evaluate_f3.py --fold f3 --seed 1234 \
  --num-workers 8 --prefetch-factor 2 --cpu-threads 2 --bootstrap-resamples 1000
```

Results: `outputs/rawgat_st/evaluations/f3/1234/`; sibling `launch/` contains
logs/progress/source parity/guards/producer exit. Tmux: `rawgat-st-f3-eval`.
Report EER/AUROC and raw/separate transductive z-score APCER/BPCER/ACER at
source-calibrated1/5/10% APCER,1000 class-stratified conditional bootstrap
intervals/seed2026. Thresholds and normalization statistics stay fixed within
resamples; intervals exclude training/calibration uncertainty. No target-guided
changes, other folds/targets, training, retry/resume/overwrite, downloads or
publication. Stop and preserve the attempt on failure.
