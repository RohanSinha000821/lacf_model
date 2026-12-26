# LHCC completed-run evaluation

The owner authorized native P1 evaluation of F1, seed 1234, on 4 December 2026.
This evaluates the existing `lhcc_frozen_v1` adaptation; it does not reproduce
published LHCC numbers or change its source-selected checkpoint/calibration.

Activate the existing environment and use the local audio cache:

```bash
source activate.sh
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 PYTHONPATH=src:. \
  python scripts/lhcc/evaluate.py --fold f1 --verify-only
```

The first command is CPU-only and never reads a target. The authorized GPU
entrypoint is:

```bash
HF_HUB_OFFLINE=1 PYTHONPATH=src:. python scripts/lhcc/evaluate.py --fold f1 \
  --num-workers 8 --prefetch-factor 2 --cpu-threads 2 --bootstrap-resamples 1000
```

Use a fresh launch only. The recorded launch is in tmux `lhcc-f1-eval` with
logs, guards and exit records under
`outputs/lhcc_frozen_v1/evaluations/f1/launch/`. Do not duplicate it.

The evaluator requires successful training-producer completion, pinned official
XLS-R files, strict checkpoint/config/runtime identity, canonical source exports
and exact original calibration. Training already reloaded ALL source scores;
reuse that verified proof and freshly reproduce first/middle/last source scores
for every source domain in both no-grad and inference mode before opening the
target. Source mismatch stops evaluation.

Preserve FP32, frozen encoder eval mode, all 24 Transformer outputs and the
unchanged trained AFM/DCM/head. Native input remains first 64,600 samples after
16 kHz conversion, repeating short inputs, with no waveform normalization.
Batch-one evaluation uses 8 loading workers, prefetch 2 and pinned memory.
There is no temporal feature cache. A CPU-only resource gate reserves the
parallel F2 trainer's unused 16 GiB allowance plus 4 GiB shared headroom; this
evaluation uses a 4 GiB tensor cap within a 6 GiB operating allowance.

Results append to `outputs/lhcc_frozen_v1/evaluations/f1/1234/`: canonical target
CSV, source-validation proof, score manifest, metrics and hash-bound completion.
Shared metrics include EER/AUROC and raw plus separately labelled transductive
z-score APCER/BPCER/ACER at source-calibrated 1%, 5%, 10% APCER. The 1,000
class-stratified bootstrap resamples (seed 2026) give conditional 95% intervals;
checkpoint, source calibration and target normalization statistics stay fixed.
They do not include training/calibration uncertainty. Prior target exposure
remains disclosed; no target-guided recipe changes or checkpoint selection.

Stop on failure without automatic retry/resume/overwrite, crop/skip/precision
fallback, new folds/seeds, downloads or publication. Source CPU verification and
synthetic tests do not establish GPU parity; the fresh GPU gate is mandatory.
The hashed training README is retained unchanged for historical provenance.
