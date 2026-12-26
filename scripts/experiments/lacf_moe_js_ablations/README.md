# LACF-MoE relation ablations with bona-fide JS supervision

Owner authorization, 18 December 2026: retrain the relation-feature ablations on
all four **full source folds**, using existing 10-second cached features and
detection BCE + 0.10 bona-fide JS. Preserve original runs and main code. No inner
source rotations, target evaluation, new seeds or encoder execution are launched.

New code is exclusively under matching `lacf_moe_js_ablations/` directories in
`src/audio_deepfake_detection/experiments/`, `scripts/experiments/` and
`tests/experiments/`. Results are separate under
`outputs/experiments/lacf_moe_js_ablations/`.

| ID | Classifier features | Dimension | Trainable parameters | Action |
|---|---|---:|---:|---|
| R0 | Full original relation vector | 35 | 967,338 | Verify/reuse completed loss-study C2 |
| R1 | pW, pC | 16 | 966,084 | Fresh F1-F4 |
| R2 | pW, pC, H(pW), H(pC) | 18 | 966,216 | Fresh F1-F4 |
| R3 | pW, pC, JS(pW,pC) | 17 | 966,150 | Fresh F1-F4 |
| R4 | pW, pC, absolute difference, elementwise product | 32 | 967,140 | Fresh F1-F4 |

Every row computes both pW and pC and uses the SAME bona-fide JS training loss,
including R1/R2/R4 where JS is absent from the classifier input. Semantic BCE is
disabled. Short recordings have aliased fixed views, not extra physical crops.
Original prototypes, three WavLM layer experts, adapter and classifier tail are
identical at fresh initialization; changed input heads are constructed with
isolated RNG. The full R0 wrapper preserves the historical C2 state keys/math.

## Recipe

Seed1234; batch132/accum1; domain/class-balanced replacement draws, one source
recording count per epoch; AdamW3e-4/wd1e-4/constant LR; max30/patience5;
strict equal-domain source-dev macro EER/ties earlier. Keep BF16 final scalar
logits and FP32 sensitive operations. Cached center+two fixed random up-to10s
training views, centered source-dev views; all13 WavLM layers and CLAP512 used.
Frozen encoders are neither loaded nor executed. No waveform normalization or
feature standardization change. Reuse caches in their original location.

Fresh8warmup+16measured source updates and ALL-source-dev exact reload gate each
fit. Preflight weights are discarded. Final selected checkpoint is reloaded,
ALL source scores must match bit-for-bit, exports are read in canonical order,
calibration is independently reproduced, and completion hashes bind all artifacts.
Source/pretrained/cache guards stop on changes. No automatic retry/resume or
overwrite. New results remain exploratory after earlier target exposure.

## Two-host launch

- SSH2: F1 and F3 workers, four variants sequentially within each fold (8 fits).
- SSH1: F2 and F4 workers, four variants sequentially within each fold (8 fits).
- Each process verifies/loads only its six source partitions once. Approximate
  array RAM: F1 27GiB, F2 60GiB, F3 40GiB, F4 61GiB, plus runtime/metadata.
- CPU cache allocation is serialized per host; require arrays+4GiB worker
  allowance+12GiB free host reserve before loading. Fitting waits below12GiB
  available RAM or2GiB GPU headroom. Per-worker CUDA tensor allocator cap1GiB,
  2CPUthreads, zero feature workers and existing pinned host buffers.

On each actual execution host, read AGENTS.md and the latest handoff, verify no
unrelated jobs are changed, and run the focused CPU tests before preparation.
Use the project environment:

```bash
source activate.sh
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src:$PWD" python -B -m pytest -q tests/experiments/lacf_moe_js_ablations
```

Then on SSH2:

```bash
PYTHONPATH="$PWD/src:$PWD" python -B -m scripts.experiments.lacf_moe_js_ablations.train prepare --group ssh2
tmux new-session -d -s lacf-moe-js-ssh2 'bash scripts/experiments/lacf_moe_js_ablations/run.sh ssh2'
```

On SSH1, only after copying/checking these isolated code directories, verifying
all imported shared code matches SSH2 and checking the SAME cache completion,
config/execution and preserved C2 reference artifacts:

```bash
PYTHONPATH="$PWD/src:$PWD" python -B -m scripts.experiments.lacf_moe_js_ablations.train prepare --group ssh1
tmux new-session -d -s lacf-moe-js-ssh1 'bash scripts/experiments/lacf_moe_js_ablations/run.sh ssh1'
```

Preparation is host-bound; never copy an SSH2 launch/provenance into SSH1.
Code bundles do not include output folders/caches or credentials. Each existing
source reference is hash-verified and GPU-reloaded in its worker, not retrained.
No target cache is opened or target inference/evaluation queued.

Results: `outputs/experiments/lacf_moe_js_ablations/R1_anchor_pair/f1/1234/`, etc.
Logs: `launch/ssh2/f1.log`, `launch/ssh2/f3.log`, corresponding SSH1 paths.
Progress/proofs: `launch/<group>/<fold>/`; reference reuse is recorded there.
