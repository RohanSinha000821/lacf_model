# Two-expert LACF-MoE, 10 seconds

Fresh F1 → F2 → F3 → F4, seed 1234. Uses the preserved 10-second source
feature bank: all 13 mask-pooled WavLM Base+ layers and the matched CLAP
projection, with a centered view and two fixed random training views.

Two residual experts cover R0–R5 and R6–R12. The recording-dependent
router mixes their outputs before the original 768→512→512 adapter,
shared original 3-bona-fide/5-spoof concept bank, 35-D relations and classifier.
865,897 parameters train. Encoders are neither loaded nor executed.

Batch 132, AdamW LR 3e-4, weight decay 1e-4, constant LR, detection BCE only,
BF16 forward/final scores with sensitive FP32 calculations, at most 30 epochs,
patience 5, domain/class-balanced replacement sampling. Checkpoint selection
uses strictly lowest equal-domain source macro EER, retaining earlier ties.

Implementation: `scripts/lacf_moe/train_two_experts_10s.py`; reuses the
existing two-expert model and verified cached-head fitter without changing
any existing trainer/model. Pinned host buffers and nonblocking transfers;
zero audio workers because inputs are already encoded, CPU threads 2.

Outputs: `outputs/lacf_moe/10s/two_experts/<fold>/1234/`.
Queue logs/status: sibling `launch/`; tmux `lacf-moe-2experts-10s`.
1 GiB allocator cap, 2 GiB operating allowance plus unused peak reservations
for existing Base training/evaluation and NSF jobs. Each fold verifies cache
payloads/canonical source membership, finite source updates and serialized
full-source reload before fresh fitting. Final selected-source scores must
reload bit-exactly; exports/calibration/completion are retained.

No target evaluation is launched. Existing jobs/results are preserved. Stop
on failure, without automatic retry/resume/overwrite or precision fallback.
Expert count, grouping and capacity change together; prior target exposure
means this remains an exploratory full-fold comparison.
