# Frozen WavLM Base evaluation queue

The owner authorizes sequential native P1 evaluation of completed seed1234
F1--F4 frozen Base checkpoints. `evaluate.py` waits for each producer-registered,
verified source completion and sufficient GPU/RAM. It never stops training.
Source-only checkpoint selection and original source calibration remain fixed.

Before each target: verify sparse checkpoint/config/code/pretrained hashes,
canonical source cache and CSVs, exact calibration and model identity. Reproduce
every selected source-development score, then check raw full-audio features and
scores for each source domain's first/tail recording and the longest recording
among that fold's sources. Repeat extraction must match bit-for-bit. These
bounded source checks cannot guarantee the maximum target input fits in memory.

Inputs: raw full recordings,16kHz, unpadded batch1, original frozen Base encoder
in eval mode; FP32 validity-mask means and layer mixing, actual BF16 classifier
logits and spoof-minus-bona-fide score. No Base+ cache reuse or normalization
change.8audio workers/prefetch2/pinned/nonblocking,2CPUthreads. Full13x768FP32
target features are saved once under
`outputs/frozen_features/wavlm_base_full_targets/<domain>/<split>/`.

Require16GiBfree GPU for the14GiB allocator budget, plus unused peak reservations
for running Base training workers and all pending workers. This accounts for
the scheduler starting another fold while evaluation runs.20GiB available RAM
plus pending-worker reserves. Recheck headroom after CPU artifact verification.
The CPU-only waiter does not allocate CUDA while waiting. No smaller inputs,
skipped recordings, batch/precision fallback or automatic retry on failure.

Results: `outputs/wavlm_wa_frozen_base/evaluations/<fold>/1234/`.
Queue records/logs/guards: sibling `launch/`; tmux `wavlm-base-frozen-eval`.
Exports include checkpoint-bound sources/target scores, untouched source
thresholds, raw and separately labelled transductive z-score APCER/BPCER/ACER
at source1/5/10%, EER, AUROC and1000class-stratified conditional bootstrap
intervals (seed2026). Historical checkpoints, calibration and results are kept.
Source/full-recording policy matches frozen Base training; no target tuning.

Existing training/cache sources are unchanged. This queue does not authorize
other models, new seeds, external evaluations, retries/resume/overwrite,
downloads or Git publication.
