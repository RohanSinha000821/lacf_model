# Ten-second LACF layer-average control

Use the same model as the completed4s experiment. Replace only the original
LACF-MoE fusion with13learned global softmax layer weights. Keep the frozen
WavLM Base+/CLAP, original3+5concepts,768→512→512adapter,35-Drelation head,
temperature0.07, dropout0.2 and detection BCE only.661492trainables.

`train_10s.py` reuses the tested shared fitter through restored process-local
bindings. Main/SOTA/MoE/4s source files remain unchanged. All four full source
folds start fresh atseed1234. The10s cache is
`outputs/experiments/lacf_diagnostics/frozen_features/`: centered development,
centered plus two fixed random logical training views chosen uniformly per
recording draw. Short recordings can reuse the same physical interval.

Recipe: batch132/accum1/domain-class sampling with replacement/AdamW3e-4/
weight decay1e-4/constant LR/max30/patience5. Strict lowest source macro EER,
ties keep earlier. Actual BF16 logits, FP32-sensitive operations. Both encoders
are already cached and never loaded/executed. Source-only checks include cache
identity/canonical labels and payload hashes, discarded updates/full serialized
source reload, fresh final initialization, and selected full-source bit-exact
reload/export/calibration before completion. No scientific gate is relaxed.

One sequential worker retains common source partitions and releases excluded
ones. Source payload is approximately27/60/40/61GiB forF1/F2/F3/F4, plus metadata;
require added payload plus12GiB available RAM,2GiB free GPU and1GiB tensor cap,
2CPUthreads/0audio workers/pinned buffers/nonblocking transfers. Preserve SAM
and frozenBase caching/training. Failures stop without overwrite/retry/resume.

Training outputs: `outputs/experiments/lacf_layer_average/10s/<fold>/1234/`.
Launch/progress/logs: sibling `launch/`; tmux `lacf-layer-average-10s`.
This launch is training-only; no target evaluation or extraction is performed.

This matches the existing cached10s MoE input/view recipe. Comparing against4s
also changes training-view diversity; it is not a pure duration experiment.
Prior target exposure remains disclosed, and no observed target result is used
to change the fixed model or its source-only checkpoint selection.


## Sequential target evaluation

Separately authorized25November: `evaluate_10s.py` evaluatesF1->F2->F3->F4,
using existing matching10s dual-encoder targetfeatures. Beforeeach target it
verifies producer/checkpoint/config/cache/prototypes/canonicalsourceexports/
calibration andfresh full-source scoresbitexact. No encoder or cacheproducer
runs. Scores, sourcevalidation, manifests, raw/z1/5/10 errors,EER/AUROC and
1000conditionalbootstrap2026 go under10s/evaluations/<fold>/1234/. Source
training records and sourcecalibration remainunchanged.

Launch/status/logs:10s/evaluations/launch/,tmuxlacf-layer-average-10s-eval.
One1GiBtensor worker waitsfor2GiBfree plusotherBase/NSF unusedpeak reservations
andadditional source-devfeatures+12GiBRAMreserve. No parallelfold evaluation,
retry/resume/overwrite ornewtraining. Prior targetexposure remains disclosed.
