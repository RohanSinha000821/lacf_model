# Matched-view live-audio LACF-MoE replication

Owner authorization: 21 December 2026. Four fresh full-source fits, seed42,
main three-expert LACF-MoE, detection BCE only, 967338 trainable parameters.
SSH1 runs F1 then F2; SSH2 F3 then F4. Source training/development only;
no target inference/evaluation queue or reuse of trained detector weights.

Reopen audio and recompute frozen/eval official WavLM Base+ and unfused CLAP
features on every visit. No retained feature banks, per-seed arrays or downloads.
Only the current head batch's detached features exist temporarily in RAM.
Training uses the SAME center/random0/random1 physical <=10s intervals as the
original cache (canonical-ID-keyed physical seed1234), with record and logical
view sampling generators42/43 exactly matching cached seed42 FeatureBatches.
Development uses centered native <=10s segments. Native WavLM lengths stay
unpadded; CLAP retains its original repeatpad policy. No changed augmentation.

Keep original anchors, three layer experts, adapter, head132/AdamW3e-4/wd1e-4/
constant LR/max30/patience5, strict source macro EER selection (ties earlier),
BF16 final scores/FP32 sensitive operations. Reload selected checkpoints and
re-encode ALL source dev before canonical exports/exact source calibration.
Every fit has a discarded finite actual-source update and bounded first/middle/
tail serialized-head score parity gate; CPU tests cannot establish GPU proof.

Two idle GPUs allow one process each, not two encoders per GPU. Initial gate
requires no other compute jobs, 28GiB free GPU and12GiB available host RAM;
allocator cap26GiB. CPU2, train16/dev8 workers, prefetch2/pinned buffers;
WavLM microbatch32 at equal native lengths and CLAP64. Probe actual source
memory/speed first. No automatic retry/resume/overwrite/fallback or Git publication.

```bash
source activate.sh
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
PYTHONPATH="$PWD/src:$PWD" pytest -q tests/experiments/lacf_moe_live_audio
# On each matching host, HOST=ssh1 or ssh2:
PYTHONPATH="$PWD/src:$PWD" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python -B -m scripts.experiments.lacf_moe_live_audio.train prepare --host "$HOST"
bash scripts/experiments/lacf_moe_live_audio/run.sh "$HOST" probe
# Inspect successful probe before authorized full source training:
bash scripts/experiments/lacf_moe_live_audio/run.sh "$HOST" run
```

Outputs: `outputs/experiments/lacf_moe_live_audio/<fold>/42/`, launch proofs/logs
under `launch/<host>/`. Existing cached runs remain immutable comparators.
The paired audit reads SHA-verified source cache rows ONLY as references:
first/middle/tail, all three train views and centered dev, matching native crop
identity and reporting max absolute/relativeL2/cosine feature differences.
Those features never enter fitting/development. Historical accelerated BF16
extraction used different batch cohorts, so raw-vs-cache bit equality is not
promised. Identical preprocessing/sampling isolates caching more closely;
finite precision can still produce divergent training trajectories. Compare
source results descriptively; no target-based selection or tuning is allowed.
