# LACF detector seed robustness

Owner-approved 20 December 2026: full F1–F4 source folds, training seeds
1234, 42 and 2026, detection BCE **only**. Both encoders remain frozen.

| Paper ID | Classifier input | Historical implementation | Trainables |
|---|---|---|---:|
| LACF | Full 35 relations, original three layer experts | Main LACF-MoE | 967338 |
| A1 | WavLM anchor probabilities, no CLAP audio | Core A3 | 965556 |
| A4 | WavLM embedding, no CLAP or anchors | Additional B1 | 998820 |
| A7 | Scalar JS(pW,pC), both branches/anchors retained | New, not historical A7 | 965092 |

A7 omits the first LayerNorm: LayerNorm of a single scalar would erase the
input. It retains the original 64/16/1 MLP and LayerNorm64. JS is a classifier
feature, **not** an auxiliary loss. Semantic and bona-fide JS loss are off.
All runs use original concepts, temperature .07, adapter and three experts.

Reuse the twelve verified historical LACF/A1/A4 seed1234 results without
retraining or target rescoring. There are exactly **36 fresh fits**: twenty on
SSH1 (seed42 for all models, plus A7 seed1234), sixteen on SSH2 (seed2026).
On each host two workers process F1→F2 and F3→F4; models run sequentially
within a fold to reuse its feature bank. SSH2 first waits for successful exit
of the **bound original entire random-anchor training/evaluation pipeline**.
It does not interrupt or introduce GPU workers that would stall that pipeline.
Unknown GPU compute jobs cause a CPU wait. No job is stopped or resized.

Use only existing verified common up-to10s source/target features. The owner
reconfirmed no new per-seed disk feature cache: load the existing bank into RAM
and feed batches as needed; save only study checkpoints/logs/scores/metrics. Cached
physical crops remain seed1234; fresh detector weights, dropout, balanced
replacement sampler and logical crop-choice streams follow each training seed.
Batch132, AdamW .0003/wd .0001/constant, max30/patience5, strict equal-source
macro dev EER selection (ties earlier), BF16 logits with sensitive FP32 stay
unchanged. These are full three-source fits, not inner rotations. Each fresh
fit requires discarded actual-source finite updates and full serialized dev
reload parity; reset seeds/weights/optimizer/sampler afterwards. The selected
checkpoint must reproduce all source scores bit-exact, canonical exports and
exact source-only calibration before completion.

CPU2, zero feature workers, pinned transfers; per-worker1GiB tensor cap,
2GiB operational GPU allowance, plus2GiB shared. Serialize source allocation;
require added feature arrays+4GiB allowance+12GiB available RAM. No encoders,
new feature caches, downloads or audio/cache transfers.

Prepare once, after CUDA-hidden tests and historical reuse verification:

```bash
source activate.sh
export PYTHONPATH="$PWD/src:$PWD" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
# SSH2: create exact historical bindings once.
CUDA_VISIBLE_DEVICES='' python -B -m scripts.experiments.lacf_moe_seed_robustness.reuse
# Copy only the identical reuse_index.json to SSH1, then prepare locally.
CUDA_VISIBLE_DEVICES='' python -B -m scripts.experiments.lacf_moe_seed_robustness.train prepare --host ssh1
# SSH2 uses --host ssh2 instead.
bash scripts/experiments/lacf_moe_seed_robustness/run.sh train ssh1
# SSH2 uses the complete queued pipeline:
bash scripts/experiments/lacf_moe_seed_robustness/all_ssh2.sh
```

A bound one-shot CPU handoff waits for original SSH1 controller/group/logger
successful exits, transfers only missing-or-identical study source outputs and
proofs, verifies SHA256, then publishes the transfer receipt. All36 targets run
on SSH2 after both source producers and the historical reference checks pass.
Four fold workers evaluate nine fresh cases per fold, each after fresh
ALL-source GPU score parity and unchanged checkpoint/config/source exports/
calibration/prototype/cache identities. Established target-producer/revision/
crop/canonical/payload gates remain. No target selects any model or recipe.

Native10s/head132, EER/AUROC and raw plus separately labelled transductive z-score
APCER/BPCER/ACER at source1/5/10% APCER;1000 conditional class-stratified bootstrap
resamples, seed2026, source thresholds/normalization fixed. Training seed2026
is independent of the fixed bootstrap seed. Summaries require all48 cases;
report per-fold mean±sample SD across seeds and overall mean±SD of each seed's
equal-fold mean. Do not treat fold SD or target bootstrap intervals as seed SD.

New code and outputs are isolated under `lacf_moe_seed_robustness/`. Historical
seed1235/1236, BCE+JS and other controls stay separate. Disclose prior target
exposure, three seeds, fixed physical cached crops and differing capacities.
No retry/resume/overwrite/fallback, extra fits/seeds, publication or unrelated
cleanup. On failure preserve evidence and stop that queue.
