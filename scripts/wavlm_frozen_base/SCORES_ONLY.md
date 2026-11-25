# Target feature retention from F2 onward

The owner requests no retained frozen WavLM Base evaluation feature caches from
F2 onward. F1 is already scoring, so its full pass and cache remain unchanged.
Source-development caches, training/checkpoints, source calibration and all
score/metric/CI outputs remain preserved.

`evaluate_scores_only.py` waits on CPU for verified F1 completion, checking the
checkpoint, source proof, complete score hashes, metric hash and F1 cache marker.
It then interrupts only the old evaluation scheduler before any F2 target pass,
records this owner-requested handoff and evaluates F2/F3/F4 sequentially.
Training and SAM evaluation are not stopped. No active runtime file is edited.
If a later-fold target attempt already exists, the handoff stops for review
without deleting or overwriting anything.

The old queue's eventual exit130/verified_completefalse is the expected
owner-requested fold-boundary interruption, not a failed F1 result. Its original
launch records remain intact. `launch_scores_only/handoff_complete.json` links
that exit to verified F1. A failed/incomplete F1 never unlocks continuation.

Scoring remains full native recordings,16kHz, unpadded batch1, pinned official
Base, BF16 encoder/classifier/score and FP32 mask pooling/mixing. The exact same
pooled features are computed temporarily in RAM/GPU; feature arrays and cache
metadata are not written for F2--F4. Only checkpoint-bound CSV scores and normal
evaluation artifacts persist. Metadata explicitly records
`target_features_retained: false`; no nonexistent feature-cache hash is claimed.

Reuse all original training/source/config/calibration/hash/weight verification,
fresh complete source scores and first/tail/long-source direct/cache parity.
Keep original resource reservations,14GiB tensor cap,16GiB free plus pending/
running training reserves,8audio workers/prefetch2/pinned/nonblocking/CPU2.
Retain raw/separate transductive z1/5/10 operating errors, EER/AUROC and
1,000 conditional stratified bootstrap intervals. No crop/skip/precision fallback,
automatic retry/resume, target tuning, downloads or publication.

Results remain `outputs/wavlm_wa_frozen_base/evaluations/<fold>/1234/`.
Continuation logs/guards/status/exit: sibling `launch_scores_only/`.
The original F1 logs and cache are at their existing paths.
