# LACF with learned layer averaging

Only replace LACF-MoE's three residual experts and recording-dependent router
with 13 global trainable softmax weights. All 13 layers start equally weighted.
This experiment does not add a residual classifier or a direct embedding path.

```text
Cached WavLM Base+ [B,13,768]
  -> learned weighted average [B,768]
  -> original adapter 768 -> 512 -> 512 -> L2 norm
  -> original 8 concept probabilities p_W

Cached CLAP audio [B,512] -> original normalization -> 8 probabilities p_C

[p_W, p_C, |p_W-p_C|, p_W*p_C, JS, H_W, H_C] [B,35]
  -> original LayerNorm/MLP 35 -> 64 -> 16 -> 1 spoof logit
```

Both encoders and the original 3 bona-fide/5 spoof prototypes remain frozen.
Temperature 0.07, dropout 0.2, detection BCE only, actual BF16 final scores and
FP32-sensitive operations are unchanged. Trainable count: **661,492**, comprising
the original 661,479-parameter adapter/head plus 13 layer weights (MoE: 967,338).
The backend initializes identically to LACF-MoE for the same model seed.

The prepared runner matches **LACF-MoE4s**: one fixed random common training crop,
centered source-dev crop, identical shared Base+/CLAP caches, batch132,
domain/class sampling, AdamW LR3e-4/wd1e-4, constant LR, max30/patience5,
strict source macro-EER checkpoint selection. Folds retain the main plan's
three-source memberships. It does not introduce full-audio development/testing
or use the WavLM-WA optimizer, weighted CE or linear classifier.

Trainable averaging of cached features is supported for either feature duration
by the model; this runner explicitly binds the existing **4-second** source bank.
The weights are global across recordings and learned afresh; do not transplant
them from another fold or select them from target performance.

CPU-only preparation (already implemented; no training is implied):

```bash
PYTHONPATH=src:. python -m scripts.experiments.lacf_layer_average.train --prepare
```

After source resource checks and an explicit launch, `--train --fold f1 --seed
1234` fits one fresh source-only model. Existing fitter gates perform discarded
updates, full-source serialized reload checks, fresh initialization and selected
full-source score verification/export/calibration before writing completion.
Prior outputs are never overwritten. No target evaluation is implemented here.

Outputs: `outputs/experiments/lacf_layer_average/4s/<fold>/<seed>/`.
`run_all.py` implements the subsequently authorized sequence: train fresh
F1--F4 seed1234 models, then evaluate all four selected heads from the existing
centered4s dual-encoder target bank. It verifies full source score parity before
each target, exports raw and z-score operating errors at source1/5/10%, EER,
AUROC and 1,000 class-stratified bootstrap intervals (seed2026). No encoder is
loaded or executed. The full-recording target cache contains only WavLM; it
cannot supply the matching CLAP input for full-recording dual-branch evaluation.

The queue retains common source partitions between folds, frees excluded ones,
requires the estimated new features plus12GiB RAM reserve and2GiB free GPU,
and caps PyTorch tensors at1GiB with2CPUthreads. Cached loading uses reusable
pinned buffers/nonblocking transfers and0audio workers. Failed preflight,
reload, producer, hash or calibration checks stop the queue without retries.
Launch/status/logs: the output family's `launch/`; evaluations:
`outputs/experiments/lacf_layer_average/4s/evaluations_center4s/<fold>/1234/`.
CPU checks are not actual GPU validation; that occurs in each fitter before its
fresh final initialization. Existing runtime sources/results are preserved.

This tests global layer weighting versus the current MoE while retaining the
language-anchored bottleneck. Good WavLM-WA results do not guarantee this
adapter/relation head will preserve its performance. Changes in capacity are
part of the fusion comparison. Existing target exposure must be disclosed;
source-only selection does not undo that chronology.
