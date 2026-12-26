# Final WavLM-layer + CLAP concatenation, BCE only

Owner requested19December2026, explicitly choosing to retain the existing
768→512 adapter. One new condition, LC1, four fresh full-source F1–F4 fits,
seed1234, followed by four fixed target evaluations. This is separate from
historical A2 (MoE WavLM + CLAP concatenation) and E3 (MoE + BCE/JS).

Use the final WavLM Base+ Transformer output (index12 of the13 pooled cached
states), original adapter LN768→512→GELU→dropout.2→512/FP32 L2, and original
double FP32 L2-normalized CLAP projected audio512. Concatenate to1024 and apply
the unchanged LN/64→16→1/GELU/dropout.2 classifier.726753trainable parameters.
No layer averaging/mixing, experts/router, text anchors, relations, semantic
loss or JS loss. Both foundation encoders stay frozen through existing caches.
Fresh adapter/classifier initialization matches historical concat A2 within seed;
no trained weights or prototype checkpoint is read to initialize this model.

Read the actual main plan and supplementary plan before implementation. Their
ordinary-concatenation ablation and adapter are retained; the owner's explicit
single-seed/BCE-only/final-layer decision governs this isolated control.
Exploratory study after prior target exposure; no target-guided recipe choices.
The main model, scientific recipe and historical artifacts remain unchanged.

Same existing up-to10s center+two fixed random training views/centered dev;
short recordings can alias views. Batch132/accum1/domain-class replacement/
recording-count epochs/AdamW3e-4/wd1e-4/constant/max30/patience5/strict equal-source
macro EER/ties earlier. BF16 final logits, sensitive FP32. Retain original crop,
encoder revision, canonical identities, complete payload hashes and finiteness.
Load only final768-D WavLM and CLAP512 into RAM; do not save derived caches.

The isolated runner reuses the existing fitter, losses, exporter and evaluator.
Only this process temporarily binds its model and compact last-layer batch reader;
shared source files are not edited and bindings restore on exit. Two source workers:
a F1→F2, b F3→F4. Cache allocation is serialized, requiring compact arrays+4GiB
allowance+12GiB availableRAM. CPU2/zero feature workers/1GiB tensorcap/2GiB GPU
operational allowance perworker+2GiBshared. Unknown compute jobs cause CPU waits.
Discarded actual-source finite-update/full-source reload preflight before each
fresh fit; selected ALL-source serialized checkpoint reload/exact canonical
exports/calibration before successful publication. Synthetic CPU checks are
not real-source GPU validation.

Outputs: `outputs/experiments/lacf_last_concat_bce/LC1_last_layer_concat/<fold>/1234/`.
Source proofs/logs: family `launch/a/` and `launch/b/`. After successful original
PID/startticks-bound controller/group/logger exits, a local CPU handoff copies
only missing/identical small outputs toSSH2, verifiesSHA256, prepares evaluation
and starts `lacf-last-concat-bce-eval`. No audio/cache transfer.

Evaluations: family `evaluations/LC1_last_layer_concat/<fold>/1234/`, four fold
workers. Every target requires fresh ALL-source GPU score-bitexact parity plus
source/checkpoint/config/cache/recipe/calibration and target producer/crop/revision/
canonical/payload gates. Explicit last-layer slicing in the target scorer matches
compact source batches. Report EER/AUROC and raw/separately labelled transductive
z1/5/10 APCER/BPCER/ACER,1000conditional class-stratified bootstrapseed2026;
fixed source calibration/model/normalization within resamples, excluding training
uncertainty. Equal-fold means are point estimates, not pooled metrics or mean CIs.

```bash
source activate.sh
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
PYTHONPATH="$PWD/src:$PWD" python -B -m scripts.experiments.lacf_last_concat_bce.train prepare
tmux new-session -d -s lacf-last-concat-bce \
'bash scripts/experiments/lacf_last_concat_bce/run.sh train'
```

The already configured local handoff owns evaluation preparation/launch; do not
duplicate it. No extra seeds/fits, automatic retry/resume/overwrite, precision
fallback, encoder execution, new caches/downloads, other job stop/resize, commit
or push. Preserve failed attempts and stop; never change targets to fit resources.
