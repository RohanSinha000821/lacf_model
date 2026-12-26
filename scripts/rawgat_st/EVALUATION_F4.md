# RawGAT-ST F4 queued native P1 evaluation

Owner authorized F4/seed1234 evaluation on 17 December2026 after the active
SSH2 source training finishes successfully. F3 evaluation is already complete;
keep its scores, metrics and intervals without a duplicate run.

`evaluate_f4.py` waits on CPU for the specific registered F4 training producer.
It binds its PID/start ticks, launcher/runtime/config/preflight hashes and stops
on failed training, changed guards, PID reuse or disappearance without successful
completion. The short exit-publication grace period does not restart anything.
No CUDA initialization or target access occurs during this wait.

After verified producer exit0 and its hash-bound completion, verify the selected
checkpoint, final history/early stopping/update counts, canonical source membership,
original-order source CSVs, ALL-source reload evidence and exact calibration.
Selected epoch is determined only by completed source training, never fixed to the
current best prematurely. Fresh first/middle/tail source GPU scores must match
before ASV2019 LA eval target access. Historical ALL-source verification and
fresh bounded parity are separately labelled.

Same native policy as F1--F3: FP32/batch1/16kHz/first64600/repeat-short/no
normalization/spoof-minus-bona-fide/selected BatchNorm; matmul TF32off, cuDNN
TF32on, deterministic/no benchmark.8workers/prefetch2/pinned/CPU2,4GiB tensor
cap. Wait for no other compute processes,10GiB free GPU and12GiB available RAM.
No existing job is stopped or resized. No feature caches or pretrained downloads.

```bash
source activate.sh
PYTHONPATH=src:. HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python scripts/rawgat_st/evaluate_f4.py --fold f4 --seed 1234 \
  --num-workers 8 --prefetch-factor 2 --cpu-threads 2 --bootstrap-resamples 1000
```

After training completes, `--verify-only` with CUDA hidden performs read-only
source checks. Results: `outputs/rawgat_st/evaluations/f4/1234/`; sibling
`launch/` holds queue/producer/source/resource/parity/progress/exit records.
Tmux `rawgat-st-f4-eval`. Raw and separate transductive z-score1/5/10% source
APCER operating points, EER/AUROC and1000 conditional class-stratified bootstrap
intervals/seed2026. Source thresholds/normalization stay fixed within resamples;
intervals exclude training/calibration uncertainty. No target-guided changes,
automatic retry/resume/overwrite, input/precision fallback or publication.
