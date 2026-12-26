# Random versus semantic anchors: main BCE-only LACF-MoE

Owner authorization,20December2026: use the MAIN three-expert **BCE-only** model,
not the JS-supervised candidate, and start the random-anchor comparison. The
preannounced scope uses three fixed random banks RA1/RA2/RA3 and all four full
source folds:12fresh fits, training seed1234, followed by12fixed target evaluations.
Reuse the existing completed semantic-anchor main model; no duplicate baseline
fit, historical result rewrite or target-driven anchor selection.

## The single intervention

For each bank, draw8x512 independent standard-normal FP32 coordinates using a
private CPU generator and normalize each row to unit length once. Predeclared
anchor seeds:202601,202602,202603. Freeze the draw, use it for BOTH WavLM and
CLAP concept scoring, and reuse the SAME draw across F1--F4. There is no CLAP
text encoder in this condition. These eight directions have no forensic labels;
the original3/5index partition is bookkeeping only and no loss supervises it.
No resampling, tuning, geometric filtering, orthogonalization or selecting a
successful random bank. Model/sampling/dropout RNGs are independent of bank RNG.

Both frozen audio encoders remain cached. All13 WavLM768-D layer states ->same
three layer-group residual experts/input-dependent router ->original768/512/512
adapter; CLAP uses the same double FP32 normalization of its512-D raw projection.
Both distributions have8entries at temperature0.07. The same full35-D relation
vector and35/64/16/1 classifier produce the spoof logit.967338trainable parameters,
identical fresh initial weights to main LACF except the fixed prototype buffer.
Detection BCE ONLY: semantic and bona-fide JS flags false and both weights0.
JS is still a classifier FEATURE, as in the main model; it is not a loss.

Same cache/views, batch132/accum1, domain-class replacement sampling, AdamW3e-4/
wd1e-4/constantLR/max30/patience5/source-macro-EER strict improvement/ties earlier,
BF16final scores/sensitiveFP32. Center+two fixed up-to10s train views; centered
common up-to10s dev/test. Short-view alias and extraction-drift limitations remain.

## Files and execution

New code exists only in `lacf_moe_random_anchors/` under experiments in src,
scripts and tests. Results: `outputs/experiments/lacf_moe_random_anchors/`.
Anchors: `anchors/RA1/prototypes.pt` and `bank.json`,etc; runtime pins artifact
and tensor-byte hashes. Fits: `RA1_random_bank_202601/f1/1234/`,etc. Fixed target
results: `evaluations/<bank_name>/<fold>/1234/`. No cache movement or recreation.

Two source workers,aF1->F2 andbF3->F4, reuse each fold's six source partitions
once for all three draws. Serialized cache allocation requires array RAM+4GiB
worker allowance+12GiB host reserve. Two CPU threads/zero featureworkers, existing
pinned transfers,1GiB CUDA tensorcap/2GiB operational GPU allowance each+2GiB
shared; unknown jobs wait and are never stopped/resized. Verify cache root,
canonical IDs/labels, all payload hashes, finiteness. A fresh ALL-source semantic
reference reload must match its saved scores before the new fits. Each new fit
first discards source warmup/timing weights and passes fresh-model full-dev reload;
selected serialized checkpoint then reproduces ALL source scores/metrics,
canonical exports and exact calibration. Failed checks stop without retry.

After successful ORIGINAL controller/group/logger exits and12verified source
fits, evaluation preparation binds every source/anchor/input/producer hash.
Four fold workers evaluate three banks sequentially. Every target requires a
fresh ALL-source GPU bit-exact reload and unchanged calibration, plus existing
target producer/crop/revision/canonical/payload checks. No encoders/audio/new
cache/downloads or scoring/input fallback. Raw and separately labelled
transductive z1/5/10 APCER/BPCER/ACER/EER/AUROC and1000conditional class-stratified
bootstrap intervals(seed2026) use the shared metric implementation. Different
models get their OWN source-calibrated numeric thresholds using the SAME rule.

Use the existing activated project environment and CUDA-hidden CPU tests first:

```bash
source activate.sh
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src:$PWD" python -B -m pytest -q tests/experiments/lacf_moe_random_anchors
PYTHONPATH="$PWD/src:$PWD" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -B -m scripts.experiments.lacf_moe_random_anchors.train prepare
tmux new-session -d -s lacf-moe-random-anchors 'bash scripts/experiments/lacf_moe_random_anchors/all.sh'
```

`all.sh` starts source training once, then prepares/starts fixed evaluation ONLY
after successful source exits. Existing attempts are never resumed/overwritten.
Preserve all other jobs and source guards. No Git commit/push or paper edit.

## Interpretation fixed before results

Report ALL three banks and all four folds alongside the preserved semantic
reference, including unfavorable or degenerate rows. Summaries average folds
equally. Across-bank spread is random-bank variability at ONE training seed,
not training-seed robustness; conditional score-bootstrap intervals also exclude
training/calibration variability. Never choose the best bank or a favorable
operating point. Semantic superiority is a hypothesis. Random and text banks
also differ in geometry, so a gap alone does not isolate meaning from geometry.
The comparison remains exploratory after prior target exposure. Missing or failed
folds are incomplete, never silently omitted from means.
