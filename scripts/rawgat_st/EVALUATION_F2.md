# RawGAT-ST F2 native P1 evaluation

Owner requests evaluation on15December2026. Fitting stopped at epoch10 with
source-selected epoch5/macro EER6.6371663212%. Original final CSV-order failure
remains recorded. Its separate completed source recovery verified ALL selected
source scores bit-exact and exported exact calibration; no refitting is needed.

`evaluate_f2.py` reuses the immutable F1/F2 recovery checks through restored
process-local bindings and the shared score/metric helpers. Validate original fit/history/config/runtime,
checkpoint, canonical source train/dev membership, successful recovery producer,
all recovered CSV bytes/ID order/labels/scores and exact calibration on CPU.
Then freshly reproduce first/middle/tail source GPU scores before opening only
CFAD clean unseen test. Proof metadata distinguishes completed ALL-source
verification from this fresh bounded verification. Never rewrite recovery files.

Keep FP32/native first64600/repeat-short/16kHz/no normalization/batch1 and
spoof-minus-bona-fide logits, matmul TF32off/cuDNN TF32on/deterministic/no benchmark.
Use8workers/prefetch2/pinnedpersistent/nonblocking/CPU2;4GiB tensor cap plus2GiB
operational allowance,4GiB shared reserve and unused15.5GiB F3 process-peak
reservation; retain12GiB RAM. Unknown compute jobs block the CPU resource gate.
No audio/features are cached. Preserve running F3 and all guarded runtime bytes.

```bash
source activate.sh
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=src:. \
  python scripts/rawgat_st/evaluate_f2.py --verify-only
# Authorized fresh launch only; do not duplicate or retry a previous attempt:
PYTHONPATH=src:. HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python scripts/rawgat_st/evaluate_f2.py --fold f2 --seed 1234 \
  --num-workers 8 --prefetch-factor 2 --cpu-threads 2 --bootstrap-resamples 1000
```

Outputs `outputs/rawgat_st/evaluations/f2/1234/`; launch/progress/source proof/
logs/exit at sibling `launch/`; tmux `rawgat-st-f2-eval`. Shared raw/separately
labelled transductive z1/5/10 APCER/BPCER/ACER, EER/AUROC,1000conditional
class-stratified bootstrap intervals/seed2026. Source thresholds remain fixed.
No CFAD seen/noisy/codec/external targets, new training, automatic retry/resume/
overwrite, input/precision fallback, downloads or publication. Failure stops.
