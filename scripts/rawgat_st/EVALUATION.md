# RawGAT-ST F1 recovery and native P1 evaluation

Owner authorizes diagnosis/recovery and evaluation on8December2026. Fitting
finished at epoch11/patience5; source-selected epoch6/macroEER6.85849303%.
The original producer exited1 during CSV round-trip verification: the canonical
reader sorts IDs, but the trainer compared against unsorted checkpoint arrays.
The partial ASV2019 export exactly matches checkpoint scores after ID alignment.
Checkpoint selection and learned weights are unchanged. No fitting is resumed.

`evaluate_f1.py` validates the failed producer/immutable runtime, original
history/best/last/config/preflight, current canonical source train/dev identity,
checkpoint scores/metrics and any original partial exports on CPU. It verifies
CSV membership with canonical IDs, then verifies explicit original ID order and
bit-exact original-order scores. Calibration reductions preserve that order.
This isolated correction leaves `train.py` and the active F2 runtime untouched.
F2 still needs a separate authorized export handoff when appropriate.

After a CPU-only resource wait, load the unchanged selected model. Require fresh
first/middle/last and ALL180194 source-dev GPU scores bit-exact before writing
new source exports, exact1/5/10 source calibration, manifests and a distinct
`recovery_complete.json`. The failed training producer/CSV/log/exit are retained;
no synthetic successful training exit or replacement training completion is made.
Recovery output: `outputs/rawgat_st/f1/source_recovery/1234/`.

Only after successful recovery, evaluate F1 SpeechFake test with identical
native first64600/repeat-short/16kHz/no normalization/FP32, batch1/spoof-logit
minusBF-logit. Keep both CNNs, fixed filters and selected BN states.8workers,
prefetch2/pinnedpersistent/nonblocking/CPU2;4GiB tensor cap plus2GiB allowance,
unused15.5GiB RawGATF2 process-peak reservation,4GiB shared margin,12GiB RAM.
No feature/audio cache is saved. The native~4s input is a model policy, not a
memory workaround; no crop/skip/precision fallback occurs on failure.

```bash
source activate.sh
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=src:. \
  python scripts/rawgat_st/evaluate_f1.py --fold f1 --verify-only
# GPU launch is owner-authorized; do not duplicate an existing attempt:
PYTHONPATH=src:. HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python scripts/rawgat_st/evaluate_f1.py --fold f1 --seed 1234 \
  --num-workers 8 --prefetch-factor 2 --cpu-threads 2 --bootstrap-resamples 1000
```

tmux `rawgat-st-f1-eval`; logs/status/producer exit at
`outputs/rawgat_st/evaluations/f1/launch/`. Final scores/manifest/source proof/
metrics/completion at `outputs/rawgat_st/evaluations/f1/1234/`.
Raw and separately labelled transductive z-score transfer report APCER/BPCER/
ACER at source-calibrated1/5/10%, EER/AUROC and1000 conditional class-stratified
bootstrap intervals/seed2026. Prior target exposure and the end-to-end/native
duration/scoring adaptations remain disclosed; targets select nothing.

No other folds, target sets, training, checkpoint changes, automatic recovery
retry/resume/overwrite, downloads or Git publication. CPU synthetic tests alone
are not real-source GPU parity. Failure preserves artifacts and stops.
