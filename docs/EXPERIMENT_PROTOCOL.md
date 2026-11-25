## WavLM-WA F4 last-block training authorized (16 November 2026)

Owner now requests starting the prepared fresh F4 seed1234 run. This overrides
preparation-only hold for this final fit only. Use scripts/wavlm/train_f4_last.sh
and the passed current source-validation record, pinned official local Base,
7,089,955trainables (block11+WA weights/classifier), unchanged batch96/4s/BF16/
Adam2e-5+5e-3/ExponentialLR.95/CE9:1/100max/patience5/16train4devworkers/prefetch2.
Train ASV5/CFAD/SpeechFake only; source macroEER selects, exact full-source
selected-score reload/export/calibration/completion gates final success.
14GiB allocator cap after16GiB livefree. Fresh official initialization; no
probe/other-fold weights, resume/retry/overwrite or automatic target evaluation.
Keep output outputs/wavlm_bs96/f4/1234/ and WavLM-WA name, explicitly disclosing
last-block F4 vs full-FT F1–F3 in all saved configs/reports. Preserve running
SSL F3 and both MoE C-loss queues/source guards. No other fit, target/external
access, recipe change, download, commit or push.

## WavLM-WA F4 last-block preparation only (16 November 2026)

Owner requests preparing F4 with only final WavLM Transformer block/backend
trainable, using the existing wavlm_bs96 family/f4/1234 path. Do NOT launch
final training. Source-only CPU and discarded bounded GPU memory/reload checks
are within preparation; no target access. Keep the existing seed1234,batch96,
4s train/full batch1dev,CE9:1,Adam2e-5encoder/5e-3backend,ExponentialLR.95,
max100/patience5,workers16/4/prefetch2/source macro EER/ties earlier recipe.
Pinned official local WavLM Base efa81aae7ff777e464159e0f877d54eac5b84f81;
train block11+13layerweights+classifier:7089955trainable/94383487total.
Prefix parameters frozen; forced frontend input gradients disabled, existing
stochastic prefix behavior retained. F1–F3 are full-FT; disclose F4's last-block
scope in config/checkpoint/completion/evaluation despite shared name/folder.

New wavlm_wa_last.py and source-only support/preparation/launch files extend
existing trainer via an explicit prepared F4-only option. Preserve all active
SSL/MoE guards/jobs. Future training requires matching proof and fresh official
initialization, selected-checkpoint full-source score bit-exact reload/export/
calibration/completion before any later separately authorized evaluation.
Measured batch96train reserved7.61GiB; full129.75s source reserved10.28GiB;
14GiB allocator cap after16GiB live free. Representative, not exhaustive length
bound. Preparation passed26CPU tests and real source stress/reload checks.
See scripts/wavlm/F4_LAST_BLOCK.md. No final fit/evaluation, download or push.

## LACF-MoE C1–C3 loss ablations authorized (16 November 2026)

Owner requests BCE plus semantic alone(C1), bona-fide JS alone(C2), and both(C3).
Reuse original weights0.25semantic/0.10BFJS and unchanged main THREE-expert
MoE/35-D relations/3+5prototypes/967338params. Current IDs are scoped to losses,
not old C-layer diagnostics. Reuse verified existing BCE-only reference asC0;
12fresh F1–F4 seed1234 source fits and their12fixed-checkpoint native P1
evaluations. Same cached features/views/initialization/RNG/sampling/batch132/
AdamW3e-4/wd1e-4/constant/BF16-sensitiveFP32/max30/patience5/source macroEER.
No architecture change, extra controls/seeds, loss-weight/target-guided tuning.

New loss_model.py/train_losses.py/verify_losses.py/evaluate_losses.py stay in
experiments/lacf_moe_ablations; existing main/core/SOTA source bytes stay fixed.
Explicit process-local registries reuse core fitter/preflight/scorer/export.
Loss-specific completion verifier retains strict artifact/canonical source and
calibration gates, checks actual objective and whole model config. Discard each
real-source GPU finite-update/full-source reload probe before fresh fit. Require
selected full-source bit-exact reload/export/exact calibration and producer's
verified queue-status completion before evaluation; fresh full source check before
verified matching cached target reuse. No encoders executed/downloaded. Preserve
BF16 logits,raw/separate transductive1/5/10errors/EER/AUROC/1000bootstrapseed2026.

Outputs under experiments/lacf_moe_ablations/losses/, evaluation siblings in its
evaluations/. Eachqueue1GiBcap/2CPUthreads/featureworkers0; train bank requires
75GiB available RAM/2GiB GPUfree. Preserve active SSL F3 and previous artifacts.
Stop on failure, no auto retry/resume/overwrite, external data or publication.
See scripts/experiments/lacf_moe_ablations/LOSSES.md for definitions and caveats.

## SSL-last F2 native evaluation authorized (16 November 2026)

Owner requests evaluation of completed ssl_gating_last F2 seed1234, selected
epoch7/source macro EER5.7544199%, final10. This supersedes the earlier F2
target hold for this fixed checkpoint only. New evaluate_last_f2.py preserves
guarded F1/F3/shared files and reuses the same source/config/parity/scoring
helpers. Require successful producer exit, checkpoint/config/source-score/
calibration hashes, canonical source labels/counts/exact calibration, and fresh
first/tail plus129.75475s SpeechFake source score parity before CFAD unseen.
Full unpadded batch1/BF16-sensitiveFP32,4workers/prefetch2/CPU2,8GiB cap after
10GiB live free; no precision/input fallback. Retain EER/AUROC and raw/separate
transductive z-score APCER/BPCER/ACER at1%,5%,10%,1000conditional bootstraps
seed2026. Append evaluation artifacts to F2/1234 with launch proofs in
outputs/ssl_gating_last/f2/evaluation/. Preserve running F3 and all other results.
Stop on failure without automatic retry/resume/overwrite, other-fold/model or
external evaluation, training changes, downloads, commit or push.

## Additional MoE ablations B1–B6 authorized (14 November 2026)

Owner requests completing the remaining predefined additional controls. Run
B1–B6 on F1–F4 seed1234:24 fresh cached-feature source fits and their verified
native P1 evaluations. This overrides earlier B-series holds only. Definitions,
parameter counts, process-local reuse bindings and commands are in
scripts/experiments/lacf_moe_ablations/ADDITIONAL.md. No new controls or seeds.
Keep original core scientific recipe, prototypes, views, score precision,
source selection/calibration and shared raw/separate transductive reporting.

New additional_model.py, train_additional.py and evaluate_additional.py leave
all guarded core/main/SOTA files unchanged. Reuse existing fitting/evaluation
functions through scoped model-registry bindings in NEW PROCESSES only; record
and test those bindings, never mutate another process or original output.
Separate outputs under experiments/lacf_moe_ablations/additional/.

Discard source-only preflight weights; fresh fits, exact selected full-source
reload/canonical calibration/completion gate advancement. Evaluate only after
producer's verified queue-status entry, binding that checkpoint/completion;
repeat fresh source checks before verified cached target access. No target
feedback selects a model/recipe. Preserve all extraction/BF16/seed caveats.
Each queue1GiB GPUcap/2CPUthreads/featureworkers0; source-bank load requires
75GiB availableRAM and2GiB GPUfree. Wait rather than interfere with jobs.
Core evaluations/SSL F2 remain running; SSL F3 stays stopped/resumable.
No automatic retry/resume/overwrite, encoder execution/download, external
sets, further architecture, commit or push. Stop and preserve failures.

## Original LACF F4 and MoE-ablation target evaluation (14 November 2026)

Owner authorizes native P1 evaluation of completed original cached LACF F4
and MoE-A1–A6 on F1–F4, seed1234 (24 evaluations). Reuse the already completed
main three-expert A0 evaluations; additional B1–B6 remain held. This supersedes
the earlier target hold only for these fixed checkpoints. No target-guided tuning.
Preserve active SSL-last F2; SSL-last F3 is stopped at owner request with its
recovery checkpoint intact and must not restart automatically.

New evaluators stay in scripts/experiments/lacf_cached/ and
scripts/experiments/lacf_moe_ablations/. Reuse verified matching existing target
features, including the historical F1 format, without encoder execution/downloads.
Before each target read, bind launch/checkpoint/completion/cache identities,
verify canonical source exports and exact calibration, and freshly reproduce
ALL selected source-development scores bit-exact. Keep original F4 head batch1
and last WavLM layer/all three training losses; ablations retain their exact
heads/batch132/detection-only recipe and original3+5 concepts. Do not rescore
old models in a different precision. BF16-sensitiveFP32/source thresholds,
raw and separately transductive z-score ALL1/5/10 APCER/BPCER/ACER,EER/AUROC,
1000 conditional bootstraps(seed2026). Preserve historical extraction drift,
BF16 rounding, target exposure and original-F4 recipe disclosures.

Two guarded queues may share GPU with SSL F2, each capped1GiB with2CPUthreads,
featureworkers0. Retain source-dev arrays only; do not duplicate audio/features.
Stop on any failure; no retry/resume/overwrite, additional training/ablations,
other target/external evaluation or automatic commit/push. Evaluation artifacts
are new siblings, preserving every original training record. Originals under
outputs/lacf10s_optimized_20261009/evaluations/f4/1234/; ablations under
outputs/experiments/lacf_moe_ablations/evaluations/<variant>/<fold>/1234/.

## Parallel resumable SSL-last F3 (14 November 2026)

Owner authorizes fresh seed1234 F3 alongside active F2, adding recovery only
through new isolated last-block entry point/module. Architecture and scientific
recipe match SSL-last: block23+backend15241090params,batch24/BF16-sensitiveFP32,
Adam3e-6/wd1e-4/constant,weightedCE+CKA1,20s random training/full batch1dev,
max10/patience3/strict source macro EER/ties earlier,domain-only sampling with
natural classes,workers8/4/prefetch2. SourcesASV2019/CFAD/SpeechFake only;
held-out ASV5 target remains unopened. F2's source/process/recipe is unchanged.

For safe sharing, measured F3 execution uses a13GiB allocator cap, standard
max_split_size_mb:128, deterministic GPU algorithms and cuBLAS workspace4096:8.
Source stress at24×20s/all24layers and exact actual optimizer/RNG update replay
plus native129.75475s source score reload passed. Earlier unsupported expandable
allocator and non-deterministic replay probes are retained. No precision/batch
or architecture reduction was used. Recovery assigns crop seeds per draw,
instead of per worker, keeping crop/sampling distributions and epoch size but
changing RNG assignment relative to F1/F2. Snapshot all weights/optimizer/RNG,
remaining draws/crops, epoch phase/loss totals and best/patience every15min and
phase/epoch boundaries. Explicit manual resume only; complete final source
reload/calibration remains mandatory. See [recovery guide](SSL_LAST_RECOVERY.md).
No target evaluation, other folds/seeds, downloads or automatic publication.

## SSL-last F2 training and F1 evaluation (13 November 2026)

Owner authorizes fresh `ssl_gating_last` F2 seed1234 with the exact F1 last-block
recipe, plus native P1 evaluation of completed F1 selected epoch10. Train F2 on
ASV2019/ASV5/SpeechFake source train, select on their source development macro
EER; CFAD target remains unopened. Keep only block23/backend trainable,
15241090parameters, batch24/BF16-FP32/Adam3e-6/wd1e-4/constant/CE+CKA1,
20s training/full batch1development,max10/patience3,workers8/4/prefetch2.
Validate source readiness/pinned local weights and discarded source GPU
stress/reload before fresh initialization. New `train_last_fold.py` preserves
the original guarded F1 trainer/shared math. No resume/retry/overwrite.

`evaluate_last.py` verifies F1 checkpoint/config/completion, canonical source
exports/frozen calibration, and fresh first/tail plus long source parity before
SpeechFake test. Reuse training's completed full source reload; do not repeat
all source encoder scoring. Retain full recordings/batch1/BF16-FP32 score
subtraction, all shared raw and separately transductive1/5/10% metrics and
1000conditionalbootstrap(seed2026). Training/evaluation CUDA allocator budgets
are19/8GiB (live free requirements21/10GiB),CPUthreads2each,evaluationworkers4.
Preserve active1GiB cached MoE queue and all its guarded source bytes.
No F2/other targets, other folds/seeds, new recipe selection or publication.

## Reduced LACF-MoE core ablations (13 November 2026)

Owner authorizes the reduced cached-feature source-training study with sequential
MoE-A0–A6 IDs; these do not replace the original plan's A0–A10 definitions.
A0 reuses the completed main three-expert reference after exact full-source
reload. A1 CLAP embedding-only; A2 MoE WavLM/CLAP embedding concat; A3 WavLM
anchor probabilities only; A4 plain13-layer averaging/full relations; A5 layer
MoE plus relation-fusion MoE; A6 same fusion experts with global learned weights.
Each fresh A1–A6 trains F1→F2→F3→F4 at seed1234 (24fits), matching the main
comparison. Additional B1–B6 remain definitions only; existing three-seed inner
diagnostic plans are not changed. Full definitions, parameter counts, capacity
caveats and proposed-ID mapping are in
[the ablation guide](../scripts/experiments/lacf_moe_ablations/README.md).

Keep both applicable encoders frozen/cached, original3+5prototypes/temperature,
fixed10s source views, domain/class sampler/epoch size,batch132/accum1,
AdamW3e-4/wd1e-4/constant,BF16-sensitiveFP32/reference-rounded logits,BCEonly,
max30/patience5 and strict macro source EER/ties earlier. A5/A6 add three
residual35→64→35 experts after the original35Drelations, before the unchanged
head; their routing/capacity contrast differs by175parameters. A0/A4 change
both layer processing and capacity; A0/A2 compare complete readout systems.

Validate source cache membership/payloads once; fit only the current fold's
three source domains. Discard each source-only preflight model and start final
weights fresh. Full fresh source reload/exact calibration/artifact checks gate
completion and advancement. Stop on failure, no retry/resume/overwrite. All new
files/outputs live in experiments/lacf_moe_ablations, preserving existing jobs,
source guards, artifacts and caches. No target evaluation, additional variants,
new seeds, downloads, feature regeneration or publication is queued. Any future
target evaluation retains all raw/separate transductive1/5/10% shared metrics;
the study remains exploratory after earlier target exposure. No target tuning.

## Adapted TF2 F1 native evaluation (owner request, 13 November 2026)

Owner authorizes evaluating the completed source-selected adapted full-F1 TF2
seed1234 on SpeechFake test. Queue behind its CURRENT final source reload/export
and actual producer exit_status.json; do not interrupt or repeat that full180194
source-audio verification. Require completion, canonical source IDs/labels/counts,
all score/checkpoint/config hashes, exact frozen calibration and pinned sparse
checkpoint reconstruction. A fresh evaluator first/tail source-batch bit-exact
check and actual22×10s source inference/memory check precede target access.
Bound the selected config/checkpoint identity at launch. If any gate fails,
stop without retries, changed precision/batch, skipping recordings or target access.

Use existing official local-only pinned bases plus ALL selected WavLM Q/V LoRA,
CLAP final-stage/projection and TF2 weights,20,049,185trainables in the trained
model. Both audio branches are recomputed; frozen-feature caches cannot stand
in for adapted encoders. Preserve native-unpadded WavLM grouping, centered common
up-to10s views/CLAP repeatpad,BF16-sensitiveFP32,batch22/workers4/prefetch2,source
thresholds and recovery provenance. Evaluation uses7GiB allocator cap only after
at least10GiB live free memory; preserve all other jobs. Report shared EER/AUROC,
raw and separate transductive z-score1/5/10% APCER/BPCER/ACER with1000conditional
bootstrap(seed2026); no target tuning. New evaluator through existing experiment
compatibility path scripts/experiments/token_fusion/evaluate_adapted.py; output
outputs/experiments/token_fusion/evaluations/tf2_adapted/f1/1234/. Sparse checkpoint
and original completion retain their actual names/format; do not fabricate a
standalone full-model checkpoint or training completion. No further training,
other folds/models, external evaluation, downloads or publication authorized.

## Four-expert live-memory scheduling correction (13 November 2026)

Owner points out free GPU memory while the four-expert queue is idle. Live
inspection confirms TF2 finished training at epoch17/patience5 and is verifying
its selected checkpoint, releasing optimizer memory: about8.6GiB is free while
SSL and the main MoE evaluation remain active. Replace ONLY the idle coordinator's
obsolete whole-encoder-process-exit wait with a live free-memory gate >=4GiB.
Preserve/terminate only that waiting coordinator (no children or started fits),
archive its launch records/source snapshot, then issue a fresh guarded F3→F4
continuation. No other process, source, model or recipe change. Existing trainer
retains1GiB allocator cap and source validation; evaluations retain their actual
completed-target-cache dependency and512MiB head cap. Preserve all F1/F2 runs,
calibration fix and failed history. New source/header fingerprints must explicitly
record this scheduler-only revision; do not weaken active job source guards or
create a fake producer completion. This supersedes the preceding whole-process
wait only. No resume/overwrite/retry of any fitted model, target tuning or push.

## Four-expert missing-fold completion (12 November 2026)

Owner explicitly requests fixing the stopped four-expert queue and completing
its missing folds without disturbing active processes. The failure was only
canonical CSV reduction order at F2 calibration; the reviewed sorted-ID fix
passes exact existing F1/F2 calibration and preserves all weights/results. Keep
F1/F2 and failed historical launch records unchanged. A fresh launch_f3_f4
runs the UNCHANGED trainer with --folds f3 f4, fresh seed1234 models, existing
four-expert cached-feature recipe and per-fold finite-update/full-source reload/
export/calibration gates. Do not resume/retrain F1/F2 or relax equality.

Only ~2GiB GPU headroom exists during active three-expert encoder evaluation.
The new continuation waits for existing four-expert F2 evaluation to succeed
and the heavy main evaluation process to exit before fresh cached F3→F4 fits.
No active job/source edit, stop, signal or priority change. Then evaluate F3→F4
using completed main-evaluation target caches, hash/crop/revision verification,
fresh full four-expert source reload and frozen source calibration. Preserve
shared raw/transductive1%,5%,10%,1000bootstrap(seed2026), no target tuning. Training
uses existing1GiB allocator cap; cached head evaluation512MiB. New coordinator
scripts/experiments/layer_fusion/complete_four_experts.py; records under training
and evaluation families' launch_f3_f4/. Missing/failed producer evidence stops
the dependent stage; no automatic retry, overwrite, recipe change or publication.
All work stays under experiments. This supersedes the previous F3/F4 training
hold for this explicit continuation only; external sets/other models stay held.

## Four-expert completed-fold evaluation continuation (12 November 2026)

Owner requests evaluation of the four-expert experiment across all completed
folds. Live inspection confirms ONLY F1/F2 trained: the old queue failed at F2
calibration verification before F3/F4. The reviewed sorted-ID verifier fix exists;
no F3/F4 four-expert training has subsequently run. Preserve F1's completed
metrics and failed historical queue records. Start F2 only in a fresh guarded
launch, using the main three-expert evaluation's completed CFAD frozen target
feature cache after its producer completion/crop/revision/hash checks. Run full
fresh four-expert source-score reload and exact calibration checks before target
scoring. Keep original four-expert model/thresholds/BF16-FP32/head132 and shared
raw/transductive1%,5%,10% metrics/1000bootstrap(seed2026). No encoder reload,
new training, F3/F4 placeholder results, automatic retries/overwrites, design
changes or publication. The cached head uses a512MiB allocator cap; preserve
active three-expert evaluation, SSL-last and TF2 source guards. New entry point:
scripts/experiments/layer_fusion/evaluate_four_experts_cached.py. Launch records:
outputs/experiments/layer_fusion/evaluations/lacf_layer_moe4/launch_cached_f2/.
F3/F4 evaluation remains blocked on absent training; report this explicitly.

## Main three-expert LACF-MoE evaluation (12 November 2026)

Owner explicitly authorizes native P1 evaluation of the completed main THREE-expert
LACF-MoE F1–F4, seed1234. This overrides older target holds for these four fixed
checkpoints only, including F4. Verify all source completions, checkpoint hashes,
canonical source calibration and execution guards. Preserve and link the completed
original F1 evaluation; fresh F2→F3→F4 evaluations require full bit-exact cached
source reload before target access. Reuse the existing source-validated batch32
WavLM/batch64 CLAP BF16 extractor, centered up-to10s/native-unpadded views and
head batch132. A source-only maximum-input encoder/memory check precedes each
new target extraction; stop on failure without precision/batch fallback, retry,
overwrite or any job interruption. Keep a7GiB allocator budget alongside preserved
SSL-last/TF2; verify live headroom. Retain target frozen features for reuse.
Report shared EER/AUROC, raw and separately transductive z-score APCER/BPCER/ACER
at ALL source1%,5%,10% settings with1000 conditional bootstrap resamples(seed2026).
No architecture/concept/loss/calibration changes, target tuning, external-set
access, ablations, further training or automatic publication. Main evaluator and
outputs: scripts/lacf_moe/evaluate.py and outputs/lacf_moe/evaluations/. Earlier
four-expert queues remain stopped and their artifacts unchanged. This remains
exploratory after prior target exposure, not independent method selection.

## SSL-gating last-block F1 (owner decision, 11 November 2026)

Run family `ssl_gating_last` trains only XLS-R Transformer block23 plus the full
gating backend; frontend/blocks0–22 stay frozen. Retain earlier partial-variant
batch24/BF16-FP32,Adam3e-6/wd1e-4/constantLR,weightedCE+CKA1,20s random training
cap/full-recording batch-one dev,max10/patience3/source macro EER,ties earlier,
seed1234,workers8/4,prefetch2 and stochastic prefix train execution. This is
another owner-approved adaptation of the full-fine-tuning paper, not an exact
paper reproduction or replacement of completed full/top4 results. Fresh pinned
official XLS-R and fresh backend; source checks discard their updates. F1 only,
no target evaluation or automatic later folds. Preserve parallel TF2/LACF-MoE.

## Main three-expert LACF-MoE (owner decision, 11 November 2026)

Use `src/audio_deepfake_detection/lacf_moe/`, `scripts/lacf_moe/`,
`tests/lacf_moe/` and `outputs/lacf_moe/` for the main working model. Preserve
the completed original F1 model and train fresh F2→F3→F4, seed1234 only, using
the same cached frozen13-layer WavLM/CLAP views. Original three experts cover
R0–R3,R4–R7,R8–R12 with recording-dependent routing; original3+5 concepts,
temperature0.07,adapter/full35-D head and detection BCE only:967338trainables.
Batch132/accum1,AdamW3e-4/wd1e-4/constantLR,BF16 with sensitiveFP32,max30/
patience5,domain/class replacement sampling,strict equal-domain source-dev EER
selection/ties earlier remain fixed. Each fold starts fresh; source score reload,
canonical exports and exact sorted-ID calibration verification gate advancement.

Cache policy is identical to original MoE F1: centered plus two fixed random
up-to10s training views and centered development, native unpadded encoders.
Full F1 reload must verify the main-folder model before using its preserved
result. This is distinct from original live-crop LACF and the four-expert control.
No new target evaluation or future ablation queue is authorized by this training
request. The main direction remains exploratory after prior target exposure;
evaluation results cannot establish independent method selection. See
[the main-model guide](../scripts/lacf_moe/README.md).

## Four-expert LACF F1–F4 extension (owner decision, 11 November 2026)

## Four-expert LACF evaluation authorized (11 November 2026)

Owner requests evaluation of all four-expert folds if training is complete.
Evaluate seed1234 F1–F4 sequentially only after each selected checkpoint,
completion, canonical source scores/calibration and full fresh source reload
verify. F1 may reuse the preserved all-layer SpeechFake features; remaining
folds extract centered up-to10s native-unpadded WavLM13-layer and CLAP features
with the existing batch32/64 BF16 extractor after a source-only maximum-input
check. Preserve/cache the resulting features. Keep the four-expert architecture,
original3+5 prototypes,detectionBCE-only recipe and source thresholds fixed.
Use shared raw and separately transductive z-score metrics, all1/5/10% settings
and1000 conditional bootstrap resamples(seed2026). This overrides previous
four-expert target holds only; no redesign, target-guided selection, other
models/external evaluations, retries, overwrites, publication or training changes.
Implementation and outputs remain in experiments. Preserve active TF2/primary
LACFF4/MoE4 training and source guards. Exact archived F1 trainer plus reviewed
fold-only extension reconcile its historical trainer hash; all model/scorer
hashes must still match. Stop the evaluation queue on any failure.

Preserve the completed four-expert fullF1 seed1234 source-selected fit and run
fresh F2→F3→F4 with the same four groups/router, original text bank and detection
BCE-only cached-feature recipe. Each fold uses only its canonical source train/dev
for fitting, selection and calibration; verify per-fold source updates/reload and
completion before advancing. This is the same exploratory four-expert family,
not additional seeds, original LACF or inner-source rotations. Targets remain held.
See [the layer-fusion guide](LAYER_FUSION_EXPERIMENTS.md).

## Cached primary LACF F4 (owner decision, 11 November 2026)

F4 now uses the existing source-only frozen-feature cache with the original
last-layer LACF backend, original3+5 concept bank and all three losses. Seed1234,
batch132, optimizer/precision/selection remain unchanged. Centered+two fixed random
native-unpadded training views replace fresh random padded training inputs; retain
batch-one centered source-development head scoring. This is a disclosed F4
execution/recipe difference from original F1–F3, not identical reproduction.
The owner retains the main LACF name/output family. Preserve the stopped live F4
attempt separately; start fresh after source/cache/update/reload gates. See
[the cached-F4 guide](../scripts/experiments/lacf_cached/README.md). No target
evaluation or later MoE launch follows from this training authorization.

## Frozen cached-CLAP TF2 F1 priority (9 November 2026)

Owner stops partial SSL F2, preserving its snapshot/logs, and authorizes a fresh
full-F1 seed1234 run of the prepared frozen-CLAP TF2 comparison after actual
source GPU/crop-parity/reload/headroom checks. Preserve the separately running
adapted-CLAP TF2 reference and its shutdown-recovery provenance. Keep F1's
ASV2019/ASV5/CFAD source train/dev,three fixed up-to10s training views,centered
dev,domain/class sampling,all12 Q/V rank8-alpha16 LoRA plus unchanged TF2,
detectionBCE,BF16-FP32,AdamW1e-4 LoRA/3e-4 TF2,wd1e-4,constantLR,effective132,
max30/patience5/strict equal-domain macro source EER. Fully frozen CLAP audio
projections come from the exact-view source cache; CLAP never executes in
training. WavLM must run live. Keep this experiment under experiments, with
fresh pinned base+head and no probe initialization. No target evaluation,other
folds/seeds,resume,retry,overwrite or publication. C4 remains prepared/held.

## Partial SSL F2 launch authorization (9 November 2026)

Owner requests fresh seed1234 F2 in `ssl_gating_20s_top4_bf16`, matching the
approved partial F3/F4 recipe below. Train ASV2019 LA,ASV5,SpeechFake train;
their full dev sets select/calibrate by strict equal-domain macro EER. Retain
batch24/BF16-FP32,last4 encoder blocks plus gating backend, Adam3e-6/wd1e-4,
constantLR,CE+CKA,20s training/full-recording batch-one dev,max10/patience3,
8train/4dev workers,prefetch2,CPUthreads2,19GiB cap. Source readiness and a
bounded source GPU/reload check precede fresh official-base initialization.
Keep original full-FT F2 separate. This launch authorizes no new target
evaluation or target-guided choice; preserve TF2 and hold the prepared C4 run.
No resume,retry,overwrite,other seeds/folds or automatic publication.

# Cross-domain experiment protocol (v4)

## Partial SSL F3 native P1 evaluation (owner request, 2026-11-09)

Evaluate only completed partial/BF16 F3 seed1234 on ASV5 eval, retaining the
source-selected epoch9 checkpoint and the original full-recording batch-one
scoring recipe. Verify completion/checkpoint/configuration/source-code hashes,
training's full fresh-reload source CSV/calibration hashes, canonical source
membership and frozen calibration, then bounded fresh source score parity.
Reuse those preserved source exports; do not overwrite or rescore them using
the original FP32 exporter. The separate `scripts/ssl_gating/evaluate_partial.py`
uses the same partial model and BF16/FP32 score function as source development.
Use the local cache,8workers/prefetch2/CPUthreads2/19GiB allocator cap; full
recordings remain mandatory on failure. Report shared EER/AUROC and source
1/5/10percent APCER operating points with raw and separately labelled
transductive transfer and1000 conditional bootstrap resamples(seed2026).
Keep family results separate from full fine-tuning. No other evaluation,
retraining, target-guided recipe changes, retry/resume or publication.
Later same-day owner reply authorizes one corrected F3 restart after the first
process failed at configuration JSON identity validation before target access.
Retain equivalent JSON-key normalization and exact source hashes/calibration;
no scientific recipe change or additional automatic retry is authorized.
Following the later9November reboot, the owner authorizes a fresh SSH1 F3
evaluation restart. Archive the interrupted partial target CSV/manifest/source
validation with hashes; retain all checkpoint/source exports and prior logs.
The identical tested exporter repeats source gates and scores the full target
from the beginning, without partial recovery or a scientific recipe change.
This authorizes this one restart only, leaving SSH2 work unchanged.

## Partial SSL F4 evaluation authorized (2026-11-09)

Evaluate the completed `ssl_gating_20s_top4_bf16` F4 seed1234 checkpoint only,
selectedepoch3/finalepoch6. The new `scripts/ssl_gating/evaluate_partial.py`
preserves BF16 autocast with FP32 pooling and score subtraction, full unpadded
batch-one recordings, source score orientation and the shared P1 evaluator.
The initial SSH2 exporter used a small BF16 adapter around the shared
exporter, without modifying active original-SSL F2 or TF2 runtime files. The
11November consolidation uses the existing `partial_scores` path directly
with the same full-recording/BF16-FP32 contract; original results and their
evaluator hashes are preserved. Verify checkpoint/
config/training-code identity, canonical source CSV hashes and exact source
macro/calibration reproduction; verify bounded fresh source scores bit-exact
before target access. Training already performed full-source fresh-checkpoint
reload, so the hash-bound source exports may be reused rather than re-encoded.
Keep raw and separately labelled transductive transfer and1000 conditional
bootstrap replicates/seed2026. No target determines thresholds or design.

Only after these gates may ASV2019 LA eval be scored. Source-only preflight
checked six boundary records plus one129.75475s recording, all exact against
saved training exports. This is bounded scoring/memory validation, not a new
all-audio checksum audit. Batch1/4workers/prefetch2/CPUthreads2/6GiB allocator
cap protects the preserved TF2 and original F2 evaluation. Preserve BF16 and
original cuDNN TF32true/CUDA-matmul TF32false; stop on failure without cropping,
skipping, automatic retry, precision fallback or overwriting results. Keep the
partial family separate from full-FT SSL. No other evaluation or publication.

## Completed-epoch TF2 restart after shutdown (2026-11-09)

The owner requests restarting the interrupted SSH2 jobs. TF2 full F1 uses
`--continue-from <interrupted run>` into a new output directory. Restore latest
completed epoch10 trainable weights and AdamW state, retain selected epoch6,
patience4/5 and maximum logical epoch30; repeat unsaved epoch11. Parent recipe,
source/base/code identities, checkpoint bindings and completed history must
agree; optimizer groups cannot change. RNG/sampler/worker streams restart, so
this is completed-epoch recovery, not exact uninterrupted or mid-epoch resume.
All existing architecture/input/precision/LR/batch/loading/selection settings
and final selected-checkpoint full-source reload/calibration gates remain.
The earlier weights-only recovery remains a distinct supported operation.
Preserve both interrupted runs and disclose the trajectory limitation.

SSL partial F4 is already complete and is not retrained. Original SSL F2
evaluation may reuse registered complete source scores, preserving partial files
and original training numerical defaults. Its source-EER tolerance is unchanged;
CFAD target access remains gated. No automatic retries, other fits, target
evaluations, frozen-CLAP launch, download or publication are authorized.

## Later SSL top-four/BF16 adaptation approved (2026-11-05)

The owner now approves the faster SSL variant and fresh F4 training, overriding
the earlier same-day SSL-suggestions-only hold. Keep it separate from full-FT
`ssl_gating_20s` as `ssl_gating_20s_top4_bf16`; future folds must use the same
declared variant for a matched summary. Only F4 seed1234 is launched now;
other folds/seeds and all target evaluation remain separately authorized work.

Later owner request, 5November: launch fresh F3 seed1234 on SSH1 with this
identical partial/BF16 recipe. Train on ASV2019 LA, CFAD and SpeechFake train;
their three full development sets select and calibrate source-only. Preserve
the interrupted full-FT F3 separately; ASV5 eval remains unopened. This adds
only F3 training authorization, without resume, automatic retries, other fits
or target evaluation. F4 on SSH2 continues independently.

Freeze all XLS-R frontend weights and Transformer blocks0–19; train blocks20–23
and the complete original gating backend (53,029,762 trainable of318,083,586
total parameters). Preserve all25 hidden representations and original training
SpecAugment/dropout/layerdrop; frozen weights do not mean deterministic frozen
features. Disable HF's forced convolution-input gradients so no backward graph
is retained through the frozen prefix. Use BF16 autocast with FP32 attentive
pooling, CE, CKA and score subtraction. Preserve training-only up-to20s after
16kHz resampling, dynamic training padding and full unpadded batch-one dev.
Keep domain-uniform/natural-class replacement sampling, CE[0.9,0.1]+CKA1,
Adam3e-6/wd1e-4/constantLR, max10/patience3 and strict equal-domain macro source
EER/ties earlier. No automatic LR scaling or scientific selection on targets.

Bounded source execution tests select batch24/accum1/effective24,8train/4dev
workers,prefetch2,CPUthreads2 and19GiB allocator cap. Batch32 exceeded the cap;
its failed probe is preserved. Batch24's all24-block20s stress peaked at
11.94GiB allocated/16.03GiB reserved; mixed real batches reached17.55GiB
reserved. Short real-source worker timings were22.55audio/s with8 workers and
19.81 with16; these are not full-epoch guarantees. A native129.75s source input
and strict fresh checkpoint reconstruction matched exactly; no target was read.
Batch changes alter weighted CE/CKA batch statistics, so this is a disclosed
compute-budget adaptation, not an exact paper reproduction or a pure freezing
ablation. Full-FT F1–F3 must not be pooled with partial-FT F4 as one recipe.

Keep original baseline files and interrupted outputs intact; TF2 guards those
files. New model/trainer live in `sota/ssl_gating_partial.py` and
`scripts/ssl_gating/train_partial.py`. Initialize fresh from the pinned official
XLS-R plus fresh backend; discard all probe updates. Save atomic intermediate
model/optimizer snapshots every15minutes and after each training phase; these
are not completion and do not implement exact mid-epoch worker/RNG resume.
Epoch best/last and final full-source fresh-reload/calibration remain mandatory.
No automatic retry, overwrite, target evaluation, other fold, commit or push.

## TF2 weights-only shutdown recovery (2026-11-05)

Following the5November system shutdown, the owner requests restarting TF2
while discussing SSL speed options only. The preserved TF2 full-F1 checkpoint
contains selected epoch4 weights/source metrics, not optimizer/RNG state;
there is no exact continuation from interrupted epoch8. Start a separate,
explicitly labelled recovery run with `--recover-from <parent>/best_adaptation.pt`.
Verify the parent checkpoint/config binding, pinned bases, model/data code,
canonical source identities and unchanged scientific/execution recipe.

Load all saved trainable LoRA/CLAP/TF2 weights on the same pinned frozen bases.
Use a fresh AdamW optimizer and restarted seed1234 RNG/sampler; preserve all
LRs, weight decay, BF16/FP32, physical22/accum6/effective132, workers8train/4dev,
10GiB allocator guard and the original source input/sampling policy. Logical
training restarts at epoch5, with maximum logical epoch30. Retain inherited
epoch4 as the initial best; strict improvement/ties earlier remains unchanged.
Restart patience at0 because training rewinds to epoch4; old epochs5–7 and
partial8 remain preserved historical work, not restored optimizer steps.
Recovery may follow a different trajectory and must be reported as such.

Keep the original directory untouched. Save latest completed-epoch weights and
optimizer state separately from best; this does not implement exact RNG/worker
resume or mid-epoch recovery. If the inherited best remains selected, reproduce
its full source scores before the normal fresh-base full-score parity/export/
calibration gate. No completion claim before that gate. Preserve failures with
no automatic retry. This authorization does not restart SSL, alter its recipe,
open targets, schedule another fit or authorize commit/push.

## SSL F2 native evaluation and F4 training (2026-11-03)

The owner explicitly authorizes completed SSL-gating20s F2 seed1234 native P1
evaluation on SSH2, plus fresh F4 seed1234 training. This supersedes the earlier
SSL F2 evaluation and F4 training holds only. F2's selected checkpoint must
reproduce all ASV2019, ASV5 and SpeechFake source-development EERs/calibration
before CFAD unseen test is opened. Preserve full-recording batch1/FP32 scoring,
spoof-score direction, frozen source thresholds, raw and separately labelled
transductive branches and1000 conditional bootstrap resamples (seed2026).

F4 trains on ASV5, CFAD and SpeechFake train/dev only. Retain the approved
version2 recipe: seed1234, batch5/accum1/FP32, random training-only20s crops
after16kHz resampling, full-recording batch-one development, domain-balanced
replacement sampling with natural classes, weightedCE+CKA, Adam3e-6/wd1e-4,
constantLR, maximum10/patience3 and strict equal-domain macro source-dev EER
selection with ties earlier. Use fresh pinned official XLS-R300M and a fresh
backend, workers16train/4dev, prefetch2, CPUthreads2 and19GiB allocator guard.
No resume, fold/pilot initialization, overwrite or automatic retry.

Preserve the active full-F1 TF2 run and all guarded source bytes. Check resource
headroom using source inputs only; sequence evaluation then training if safe
concurrent execution cannot be established. Evaluation memory limits must not
change full inputs, batch1 or FP32. Actual launch order, limits and evidence
belong in the local handoff and launcher records. No F4 target/external
evaluation, automatic other folds/seeds, commit or push is authorized.

Later same-day owner clarification: launch F4 training directly; defer F2
evaluation rather than waiting for it. No F2 evaluation is queued automatically
after F4. Preserve TF2 and the unchanged F4 recipe above.

## Full F1 TF2 adaptation owner correction (2026-11-01)

The owner stopped the two-source pilot and explicitly requested/reconfirmed
fresh full F1 training. This latest scope supersedes the 31 October inner pilot
for this run only. Train ASV2019 + ASV5 + CFAD (246,137 canonical source train
recordings); score all three source development sets (180,194 total) separately.
Strict equal-domain macro EER selects; ties retain earlier, maximum30/patience5.
Preserve seed1234, rank8/alpha16 Q/V LoRA in all12 WavLM blocks, CLAP final audio
stage/projection adaptation, existing TF2 BCE head and approved optimizer/precision.
Physical22/accum6/effective132, 8train/4dev workers/prefetch2, CPUthreads2,
10GiB allocator cap protect SSLF2. Use `--mode train --full-f1` without an inner
held source. Start fresh from official bases and TF2 initialization, never pilot
weights. Stopped pilot checkpoints/logs are retained as a separate diagnostic.

Checkpoint completion requires exact fresh-base reload of all three complete
source dev score vectors, canonical exports and source-only calibration.
SpeechFake remains excluded from training, development, selection and calibration;
this launch does not authorize target evaluation or any automatic next run.
Full-source development results are not inner-held-domain estimates. The method
remains exploratory after earlier target exposure; this scope correction changes
no architecture/LR/loss from the approved TF2 adaptation. No commit or push.

## Exploratory TF2 encoder adaptation authorized (2026-10-31)


Later same-day owner authorization: launch one fresh seed1234 F1 inner-source
pilot for `wavlm_lora_clap` only. Train on ASV5+CFAD train; ASV2019 development
selects the checkpoint. Retain physical22/accum6/effective132, 8train/4dev
workers/prefetch2 and10GiB allocator guard while preserving SSLF2. Approved
model/LR/precision/max30/patience5 settings below are unchanged. This lifts the
launch hold for one fit only; the complete comparison remains unscheduled.
No target evaluation, resume, retry, output overwrite or automatic publication.
Actual launch/progress is recorded in the local handoff, not inferred from this
authorization. Full selected-checkpoint source reload is still a completion gate.

This is separate from primary LACF, the C/D diagnostics and original A10.
The owner approves implementation and measured source-only timing first;
do not launch the long queue automatically. Preserve active SSL F2 and all
F4/external/new-target holds. Earlier all-three-source TF0–TF3 F1 results and
SpeechFake comparisons are exploratory, not inner-source model-selection
results or authorization for additional target-guided tuning.

Reference: fresh TF2 with frozen official encoders and existing centered plus
two fixed-random source-train feature views. Adaptation condition 1: rank-8
Q/V LoRA in all twelve WavLM Base+ blocks, alpha16, zero dropout; original
weights frozen. Condition 2 adds unfused CLAP audio stage3 (the final of four)
and audio projection; CLAP terminal encoder normalization, earlier stages and
text stay frozen. Both encoders execute in eval mode, retaining gradients only
for enabled weights; TF2 executes in train mode during fitting. Effective
weight parametrizations are necessary because WavLM's functional attention
reads `.weight` directly instead of calling projection `forward()`.

Retain TF2's thirteen 768-D pooled layer vectors, shared768→512→512 adapter,
one512-D CLAP audio token, layer/type IDs, CLS, two pre-LN512-D/8-head/1024-FF
fusion blocks and512→64→16→1 detection head. Detection BCE only; no semantic,
JS or active text-prototype pathway. Trainable counts: frozen reference4,907,745;
WavLM LoRA294,912 plus TF2=5,202,657; adding CLAP14,846,528 gives20,049,185.
These counts do not describe full encoder forward/backward computation.

AdamW: TF2 LR3e-4, LoRA LR1e-4, adapted CLAP LR1e-5, all wd1e-4,
constant LR, BF16 mixed with FP32 normalization, TF2 attention and loss, no TF32.
Maximum30epochs/patience5; strict inner-held source-dev EER, ties keep earlier;
report EER and AUROC. Effective batch132 via sample-weighted accumulation;
physical batch must divide132 and be measured before a later launch.
Do not change the input duration or skip examples to fit memory.

Prospective F1 comparison: train on two of ASV2019/ASV5/CFAD and validate on
third's development set, for each rotation and seed1234/1235/1236. This is nine
fresh frozen references plus eighteen encoder-adaptation fits, not a training
queue authorized by this implementation task. Never initialize from an
all-three-source TF2 checkpoint or a pilot. Adaptation reads the identical
fixed physical up-to10s crop law and independently resamples16/48kHz. Slice
transport padding before WavLM; retain validity-aware pooling and CLAP repeatpad.
Cache rounding/execution differs from online encoding and must be disclosed.

`python -m scripts.token_fusion.train_adaptation --mode probe` performs bounded
source-only timing and sparse-state reload checks, discards pilot weights and
never starts final fitting. `--mode train` is a separate future explicit launch;
there is no resume, automatic retry or output overwrite. Sparse checkpoints
store all enabled weights and bind pinned official base revisions/configuration;
completion requires fresh-base reload and identical full held-source scores.
Official weights remain local-only. Timing is not a completed scientific run.

## Multi-layer readout controls D1/D2 authorized (2026-10-24)

The owner authorizes implementation and launch in the existing `layer_fusion/`
package after synthetic CPU and bounded source GPU/reload checks. D1 uses C2's
learned13-layer mixture and normalized768→512→512 adapter, then the unchanged
eight-anchor softmax at0.07 and an8→64→16→1 head. D2 uses the same normalized
512-D adapter embedding directly with a512→64→16→1 head. Both heads retain
pre-linear LayerNorm/GELU/dropout0.2. Both disable CLAP audio and semantic/BF
losses; detection BCE only. D1 retains frozen CLAP text prototypes; D2 has no
anchor buffer. These are new controls, not replacements for primary LACF.

Preserve the C-series source cache/views, inner F1–F3 rotations, seeds1234/1235/1236,
batch132/accum1, AdamW3e-4/wd1e-4/constantLR, maximum30/patience5 and BF16/FP32.
This gives54fresh fits, with strict inner-held-dev EER selection and exact
selected-score reload/export before advancement. Match fresh C2 adapter,
zero-initialized mixture logits, classifier64→16→1 tail and subsequent dropout
RNG. First head blocks necessarily differ:659710/692974trainable parameters;
these are not capacity-identical controls. Mixture coefficients adapt separately
with each backend; only the starting rule and sampled views are matched.

Use `--comparison readouts` and a fresh output under `outputs/layer_fusion/`.
Preserve completed C0–C4 and active SSLF2. Validate cache payloads once, then use
the existing vectorized source-feature path without audio workers or encoder
passes. No global winner is selected automatically; no F4 selection-policy
change, new target/external access, fine-tuning or later experiment is authorized.
ASV2019 source use in F1–F3 remains disclosed method-development exposure.
See [the comparison guide](LAYER_FUSION_EXPERIMENTS.md) for interpretation limits.

## SSL-gating20s F2 launch authorized on SSH2 (2026-10-22)

The owner now explicitly requests fresh F2seed1234 using the existing prepared
source-readiness evidence and pinned XLS-R weights. Retain the version2 recipe
below, including training-only20s crops, full-recording dev/test, batch5/FP32,
Adam3e-6/wd1e-4/constantLR, CE+CKA, maximum10/patience3,16train/4dev workers,
prefetch2 and19GiB allocator cap. This adds F2 launch permission only; it does
not queue F3/F4, extra seeds or target evaluation. Preserve C0–C4 and AASIST
F4 evaluation. Fresh initialization from the official pretrained frontend and
new backend only; no timing/oldfold checkpoint, resume or automatic retry.
Source-only strict macro EER selection remains unchanged. Failed probes and
historical uncapped runs stay preserved; stop on failure without changing the
recipe. Launch status/resources/evidence remain in the ignored local handoff.

## SSL-gating20s training authorized (2026-10-22)

The owner adopts a predetermined source-feasibility adaptation: training-only
random contiguous crops up to20seconds, after mono decoding and16kHz resampling.
For inputs longer than320000samples, choose the start uniformly over all valid
sample positions on each draw, including the final start; retain shorter inputs
unchanged. Existing worker/sampler seeds govern random draws. Pad each training
batch to its actual post-crop maximum. Preserve batch5, FP32, Adam3e-6/wd1e-4,
constantLR, weightedCE+CKA, maximum10/patience3, domain-uniform natural classes,
noRawBoost and configured internal masking/dropout/layerdrop. Dev/test and source
threshold calibration remain full-recording batch1. No new masking/bucketing.

Record adaptation_version2 and family `ssl_gating_20s`; preserve failed uncapped
`ssl_gating` artifacts. This is an explicit training-duration adaptation, not
an exact paper reproduction or a matched-duration mechanism experiment. It was
chosen from source duration/memory evidence, not development EER or target
performance; retain both recipe versions and failed feasibility records.
No cap/precision/batch alternatives are selected by performance in this change.

The owner authorizes source-only checks followed by fresh F1seed1234 on SSH1,
and SSH2 code/weight/source readiness for later folds only. No other folds/seeds
or target evaluations are automatically launched. Existing three-seed family
plan remains unchanged; only this initial seed1234 run is scheduled. Source
GPU checks passed12batch5×20s updates, including all24layers, at15.74GiB allocated
and17.78GiB reserved under19GiB allocator cap. Nine full source-dev examples,
including60.013s, passed exact fresh reload; this is bounded validation, not full
source-development calibration or an exhaustive worst-case memory guarantee.
No activation checkpointing was needed/applied. Full source scoring and strict
selection continue during training; final target access still needs separate
authorization and reproduced full source calibration. Fail visibly on OOM;
never crop dev/test or alter the recipe automatically. Preserve concurrent jobs.


## SSL-gating20s F3 training authorized (2026-10-29)

The owner separately authorizes fresh F3 seed1234 training on SSH1. Preserve the
version2 recipe above: batch5/FP32, random training-only crops up to20s, full
recording batch-one source development, Adam3e-6/wd1e-4, constantLR, weighted
CE+CKA, maximum10/patience3 and strict macro source-dev EER selection. Retain
16train/4dev workers, prefetch2, CPUthreads2 and the19GiB allocator guard.
Verify unchanged validated runtime and canonical source/cache identities;
reuse the documented bounded source GPU/reload evidence. F3 uses ASV2019 LA,
CFAD and SpeechFake source train/dev only. ASVspoof5 eval remains unopened.
Start from the pinned original XLS-R300M and a fresh backend, preserving all
prior runs. No target evaluation, automatic other folds/seeds, resume or retry
is authorized. The documented family seed plan is unchanged.

## SSL-gating20s F1 native evaluation authorized (2026-10-29)

The owner also authorizes completed F1 seed1234 native P1 evaluation alongside
the preserved F3 trainer. Verify the selected epoch3/checkpoint and reproduce
all180194 source-dev scores and their macro EER/calibration before opening
SpeechFake test. Preserve full recordings, batch1/FP32, the original labels and
score direction, source-calibrated1/5/10percent APCER operating points, raw and
separately labelled transductive z-score transfer and conditional95percent
bootstrap intervals (1000resamples, seed2026). Use the local audio cache.

Operational settings are8workers/prefetch2/CPUthreads2; the evaluation launcher
sets a12GiB allocator guard to protect concurrent F3 training. This resource
guard does not change inputs or scores; stop on memory failure without
cropping, skipping, automatic retries or changes to the trainer. Full source
calibration remains the target-access gate. No other fold evaluation, P2-P4,
retraining or target-guided scientific change is authorized by this request.
## Completed AASIST F4 native evaluation authorized (2026-10-22)

The owner now explicitly requests evaluating completed AASIST F4 seed1234.
This is a narrow exception to the earlier F4 hold for this already selected
baseline; it does not authorize LACF/layer-fusion F4 or external evaluation.
Verify completion/checkpoint identity and all training source hashes, then
freshly reload and rescore the three canonical source dev domains. The existing
evaluator must reproduce the recorded macro EER before opening ASV2019 LA eval.
Retain FP32, batch-one first64600-sample/repeat-short scoring, higher-is-spoof
scores, source-only thresholds and both raw/transductive branches with the
prespecified1000-resample seed2026 conditional bootstrap. Use8loader workers,
prefetch2 and CPUthreads2; preserve the concurrent C0–C4 queue. No precision,
input, architecture or scientific recipe change. The target cache's destination
presence/size verification and owner-waived full destination checksums remain
as documented; do not claim a new content-checksum pass. No target-guided model
selection/tuning, retraining, other evaluation, automatic commit or push.

## C0–C4 launch authorized after review (2026-10-22)

The owner now authorizes small review corrections and the fresh frozen C0–C4
source-only queue, after full cache validation and bounded GPU/reload preflight.
Preserve active AASIST F4 and all scientific settings; sharing the small cached
heads is authorized. Document raw-layer scaling, unequal expert-group averaging
and ASV2019 method-development exposure separately from untouched F4 eval data.
Report every condition; do not automatically select a global winner or open
F4/external targets. No fine-tuning, SSL-gating launch with missing prerequisites,
automatic commit or push. The older implementation-only status below is historical.

## Separate frozen C0–C4 implementation (owner request, 2026-10-22)

The later owner request authorizes implementing, but not launching, the frozen
layer-fusion comparison described in [LAYER_FUSION_EXPERIMENTS.md](LAYER_FUSION_EXPERIMENTS.md).
This supersedes the earlier redesign restriction only for this separate code.
C0 last layer, C1 uniform average, C2 global13-layer mixture, C3 three residual
experts/global routing and C4 the same experts/input-dependent routing all retain
CLAP, the exact anchors, adapter and full35-D relation backend. Detection BCE
is the sole loss; semantic/BF weights are explicitly zero. Primary three-loss
LACF and all completed results remain intact. C3/C4 are near capacity-matched,
with 963,498/967,338 trainable parameters, not exactly equal.

The fixed prospective queue uses F1–F3's existing source sets, three inner
rotations and seeds1234/1235/1236:135 fresh fits. Preserve batch132/accum1,
AdamW3e-4/wd1e-4/constantLR, maximum30/patience5 and BF16/sensitiveFP32.
Canonical source cache validation happens once; loaders use vectorized CPU
feature gathers, no waveform workers. Source-only GPU timing and selected-score
reload remain launch-time requirements, not completed validation. New results
must be reported before partial fine-tuning or later decisions. No F4/external
or new target access, GPU work, training, downloads or publication is authorized
by implementation. Existing active AASIST F4 is preserved.

## Step4 source-only relation/loss diagnostics authorized (2026-10-19)

The owner authorizes A4–A9 after sharing Step3 results, alongside a detailed
Steps1–3 report. Preserve active AASIST F4 and all target/external holds.
Use the unchanged primary last-layer WavLM adapter, original concepts/templates,
temperature0.07, normalization, relation head and applicable loss weights.
Do not substitute Step3's learned layer mixture into these prescribed controls.
Fixed text prototype buffers must match the preserved F1/F2 identities; no old
learned parameter initializes any diagnostic fit. Cached CLAP raw projections
receive the same two FP32 normalizations as the original API/primary pipeline.

| Variant | Feature groups | Dimension | Semantic / BF loss weights |
|---|---|---:|---|
| A4 | p_C | 8 | 0 / 0 (no WavLM adapter) |
| A5 | p_W | 8 | 0.25 / 0 |
| A6 | p_W, p_C | 16 | 0.25 / 0 |
| A7 | A6, difference, agreement | 32 | 0.25 / 0 |
| A8 | A7, JS, both entropies | 35 | 0.25 / 0 |
| A9 | Full relation vector | 35 | 0.25 / 0.10 |
| A9_no_sem | Full relation vector | 35 | 0 / 0.10 |
| A9_no_bf | Identical to A8; report its result as an alias | 35 | 0.25 / 0 |

All use detection BCE. Undefined view-specific losses are disabled, rather than
inventing a missing distribution. A4 omits the unused adapter; head input size
changes with the prescribed feature dimension, with resulting parameter counts
recorded. A9 retains661479trainable parameters. There are189unique fits:
7configurations × F1–F3 × 3inner rotations × seeds1234/1235/1236. Alias rows are
not independent repetitions or additional evidence. Report each seed's equal
inner-domain macro EER/AUROC, then mean/sample SD across the three seeds.

Reuse the Step3 source-only fit/reload/export loop and batch132, AdamW3e-4,
wd1e-4, constantLR, maximum30epochs/patience5, BF16 with FP32 sensitive math,
balanced utterance sampling and one uniform logical cached view per draw.
Load only last-layer WavLM into RAM, while still verifying original all-layer
payload hashes, shape/manifest chains and canonical source identities once.
The cache and its declared BF16 batching differences remain unchanged. These
fixed-view inner-source diagnostics do not reproduce the original full-domain,
continuous-random-crop training trajectory. No claim of identical primary EER.

Entry: `python -u -m scripts.lacf.train_ablations --output outputs/lacf_ablations_step4`.
Fresh output only; source-only timing states are discarded for final fits.
Each selected checkpoint must pass exact source reload/export checks; a failure
stops the queue, and source code changes after launch stop the next fit.
No training resume, automatic retry, later redesign, FT4 or target scoring.

## AASIST execution-only optimization (2026-10-18)

The owner requests faster SSH2 execution with a consistent scientific recipe.
Use source train/dev only for bounded performance and numerical checks; preserve
active LACF probes and all held-out-data restrictions. Keep seed1234, batch24,
FP32, Adam1e-4/wd1e-4, per-update cosine floor5e-6, the existing crops/sampler,
weighted CE, maximum100epochs/patience5 and strict macro source-dev EER selection.

After the source-only checks and timing report, the owner explicitly authorized
fresh AASIST F4 training on SSH2: seed1234, 16train/8dev workers, prefetch2,
CPUthreads2 and cached sinc filters. Preserve active LACF probes. Timing states
and other folds' weights cannot initialize this run; refuse existing outputs.
This changes the AASIST F4 training hold only. F4 targets/external evaluation,
other F4 model launches and later diagnostic stages remain held.

The adapter reverses its two output columns on-device without a Python-list
index. Train-time source-development inference remains batch one and collects
FP32 spoof scores before CPU transfer every256batches, flushing the final group.
Both choices are recorded in run configuration. Verify original/optimized
source logits, losses, gradients and model updates, and source-score order/EER.
No old checkpoint or target score is replaced. Worker/prefetch selection uses
actual source-loader/forward/backward/optimizer timing, with cache/order and
concurrent-job limitations disclosed; short timing states never initialize a
final run. Allocated GPU memory alone is not a throughput measurement.

## Owner-staged information-loss investigation (2026-10-14)

The owner requests diagnostics before redesign, with results shared after each
step before proceeding. Step 1 is authorized now: preserved LACF F1/F2 source
development and already-evaluated F1/F2 targets only, and learned weights from
completed WavLM-WA F1–F3 checkpoints. This is descriptive checkpoint diagnosis,
not new training, calibration, a changed score recipe or target-based tuning.
Keep the existing LACF F3 evaluation running and report its completed result.
GPU Step 1 inference waits for that evaluation to finish rather than competing
with it. CPU checkpoint/prototype/layer-weight inspection may proceed now.

WavLM F4 training remains held by the owner's latest instruction. F4 and external
sets (ASVspoof 2021 DF, MLAAD/M-AILABS and PartialSpoof) must not be inspected or
evaluated until a final model is frozen. Later design selection must use inner
leave-one-source-out splits: two source domains for fitting, third source domain
for validation, rotated within each fold. F1/F2/F3 target results cannot select
new design choices. Steps 2–4 are subsequent stages, not an automatic queue.

Future trained configurations from Step 3 use owner-specified seeds 1234, 1235
and 1236; existing seed-1234 primary runs/results are unchanged.

Later owner authorization, 15 October: Step 1 results have been shared and Step 2
may proceed. Cache the source train/dev union for F1–F3, using canonical readers;
no test/eval or external recordings are read. Each training recording has the
centred view and two fixed random views; development has the centred view only.
All views use one native physical interval up to 10 s, independently resampled
to 16/48 kHz. Crop seed 1234 and canonical domain/split/ID identify the fixed
random offsets independently of loader workers and future fitting seeds. Identical
crop intervals share stored rows, retaining their logical view aliases. This fixed
crop diagnostic differs from the primary continuous random-crop training policy.

Store FP32 validity-mask-pooled projected frontend plus twelve Transformer
outputs, consistent with WavLM-WA's 13-representation definition; Hugging Face
`hidden_states[0]` is not substituted for the frontend. Store the raw 512-D CLAP
audio projection before its API's internal normalization. The encoders remain
foundation-pretrained, frozen/eval, BF16 with sensitive calculations FP32; no
completed fold's adapter, classifier or learned layer weights enter this cache.
Native WavLM inputs are never padded to form a mixed-length encoder batch.
Bounded source parity/speed checks precede extraction. Initially, 15 October,
batch-one arithmetic was retained when batching changed BF16 feature values.
Later owner speed request, 16 October: accelerate this new diagnostic cache
through equal-length WavLM batches using the existing full forward and independent
CLAP batches of fixed-size processed mel inputs. Retain BF16/FP32 calculations
and measure/report rounding differences; do not require bit-exact batch-one values
for the accelerated segment. Existing primary/checkpoint scorers and Step 1 retain
their original numerical policies. No deeper split of the WavLM forward is used.

Preserve completed cache shards and their original config. An explicit
`--continue-cache` verifies completed manifest chains and interrupted-split
payload hashes, canonical identities and fixed-crop aliases before extracting
missing records only. The accelerated segment has separate code/benchmark/batch
provenance; each new shard binds its execution record. Storage grouping-window
size can change without changing physical crops, examples or encoder architecture.
Do not describe the resulting mixed execution history as globally bit-exact to
batch-one inference. This feature extraction continuation is distinct from
model-training resume, which remains unimplemented. Local cache completion
requires every canonical record and logical view, finite arrays and shard hashes.
The cache is extracted once and reused across all fitting seeds/configurations.

Actual CLAP `repeatpad` repeats complete copies of a short waveform, then
zero-pads the remainder to 480,000 samples. Its configured `rand_trunc` is not
invoked for common physical views already at most 10 s. Do not replace this
with pure zero-padding or change the existing trained input recipe.

The owner approved reusing the existing settings for Steps 3–4: AdamW LR 0.0003,
weight decay 0.0001, constant LR, batch 132, maximum 30 epochs/patience 5, and
the existing 64→16 MLP hidden layers. Initialize trainable components freshly
for every inner split and seed 1234/1235/1236. Select checkpoints strictly by
inner-held source-dev EER (ties retain earlier), report EER/AUROC and equal-domain
macro summaries, and keep the original domain/class-balanced utterance sampling.
Share Step 2 results before moving to fitting; unresolved consequential probe or
ablation specifications must be settled before the affected configuration runs.

### Step 3 source-only probes authorized 18 October

Step 2 completed and its results were shared before the owner requested Step 3.
Cover F1–F3 only. For each outer fold, rotate the third source domain as the
inner validation domain: fit on the other two official source train partitions,
select on the held-in-source official development partition. Other development
partitions and the outer excluded domain do not select that fit. F4 and external
holds remain. There is no new target scoring or use of prior target metrics.

Four inputs each receive logistic and small-MLP heads: raw pooled last-layer
WavLM (768); learned softmax mixture of all 13 pooled WavLM representations (768);
CLAP's L2-normalized projected embedding (512); and weighted WavLM concatenated
with normalized CLAP (1280). This uses native WavLM pooled features without an
anchor adapter or new feature standardization. CLAP normalization follows the
existing model's embedding policy. Thirteen mixing scalars start at zero/uniform
and train jointly with the head for weighted/concat probes; therefore their
logistic head is linear in a learned mixture rather than a fixed layer vector.
Pooling before scalar layer mixing is equivalent to mixing before masked pooling
because all layers share the same validity mask. Cache R0 remains the projected
frontend, not Hugging Face hidden_states[0].

The logistic head is one linear layer. The MLP reuses the existing pre-linear
LayerNorm, 64→16 hidden dimensions, GELU/dropout0.2 and scalar spoof-logit order.
Use detection BCE only: these probes do not produce anchor probabilities, so
semantic-group/BF-JS losses are inapplicable. The primary model and its losses
are unchanged. Every fit uses newly initialized heads/mixing weights, never a
completed LACF/WavLM checkpoint or timing-trained state. No encoder is loaded.

Retain AdamW LR0.0003, weight decay0.0001, constant LR, physical/effective batch132,
accumulation1, BF16 operations with FP32 mixing/normalization/loss, maximum30epochs
and patience5. Strictly lower inner source-dev EER selects; ties keep the earlier
checkpoint. Source train sampling uses the existing inverse domain/class bucket
weights and replacement, with epoch draws equal to the number of utterances in
the two fit domains. Select one of the three logical fixed training views uniformly
per sampled utterance; identical crop aliases do not alter probability or triple
epoch visits. Validation uses the centered view only. This remains a fixed-view
diagnostic study, distinct from the primary continuous-random-crop training.

Verify canonical IDs/labels, complete manifest chains, all payload SHA256 and
array dimensions once when loading CPU-resident source features; vectorized
batch gathers avoid per-example disk/audio reads. The shared source union is
reused, but each fit routes only its two train domains and one inner dev domain.
Fresh selected-checkpoint reload must reproduce source logits/metrics exactly;
shared CSV writing/reading checks IDs/labels and spoof direction before completion.
Existing run directories are refused, and a failure stops the sequential queue.
No model-training resume or automatic failure restart is implemented.

There are 216 fits: 3 outer folds × 3 inner rotations × 3 seeds × 4 inputs ×
2 heads. For each outer/input/head/seed, average the three inner-domain EERs
and AUROCs equally; then report mean and sample SD (ddof1) across seeds1234/1235/1236.
These are inner source diagnostics, not target results or confidence intervals.
Bounded timing uses eight warmup and64 measured updates per fixed input/head
plus source-dev scoring/checkpoint round trips; timing states are preserved as
timing-only and discarded for final initialization. They are not completed
scientific recipe candidates. No optimizer/batch/architecture search is performed.
Share Step 3 results and stop before Step 4.

The existing eight anchors comprise three bona-fide and five spoof concepts.
Step 1 therefore reports both masses, using uniform references 3/8 and 5/8,
respectively; no concepts, group indices, templates, temperature, losses or
normalization are changed to fit the advisory message's 3/8 spoof-mass wording.
JS divergence is reported in natural-log units (nats). Source summaries include
per-domain values and explicitly distinguished pooled/equal-domain summaries.
Native batch-one BF16/FP32 inference is retained, and all recomputed classifier
logits must match preserved score CSVs before diagnostic completion. Partial or
failed diagnostics are preserved; no automatic retries or training resume.

## Owner-authorized native LACF F3 evaluation (2026-10-14)

The owner authorizes native P1 evaluation of the completed seed-1234 F3 LACF
checkpoint on ASVspoof 5 Track 1 eval. Training finished at epoch 13; source-only
selection chose epoch 8, macro source-dev EER 8.258790%, and selected-checkpoint
reload passed. This supersedes earlier F3 target holds only. F4 remains held;
no new training, FT4, ablations, duration controls or P2–P4 are authorized.

Use 32 data-loader workers, the available CPU count, prefetch 2 and the unchanged
batch-one native scorer: a centered common physical interval up to 10 seconds,
16/48 kHz views, frozen encoders, BF16 mixed precision with FP32 sensitive
calculations, scalar spoof logit and source-only calibration. All 680,774
canonical ASVspoof 5 eval recordings must be scored without skipping or changing
input duration to recover failures. Worker count does not authorize larger
encoder batches or numerical/input-policy changes.

Before target access, reproduce complete source CSVs/EER from the existing
verified feature caches and run bounded direct-audio/cache/exported-score parity
using the selected checkpoint and 32 workers. Reuse the existing deterministic
sample policy; a source-only certificate records actual checked counts, hashes,
calibration and validation scope. No repeated full source-audio encode or
padding-sensitivity experiment is required. Preserve F1/F2 certificates and their
writer bytes. Target scores/metrics are written only after the production gate
passes; report both raw and transductive branches and the existing 1,000
conditional bootstrap resamples (seed 2026).

Run records use the existing local evaluation/preparation folders, with F3
launch/evaluation logs under `docs/local/lacf_native_eval_20261012/` and outputs
under `outputs/lacf10s_optimized_20261009/f3/1234/`. The pipeline runs in tmux,
stops on failures, preserves partial work, does not retry automatically and
never advances to F4. Target-copy destination content checksums remain omitted
under the existing owner decision; do not describe that as a passed destination
checksum scan. Evaluation launch is not evaluation completion.

## Owner-authorized LACF F3 launch and loading update (2026-10-13)

Start fresh native 10 s, seed-1234 F3 only; F4 remains held. This supersedes
older F3 scheduling holds, not target-isolation rules. Preserve the primary
architecture, frozen encoders, 661,479 trainable parameters, BF16/FP32 policy,
physical/effective batch 132, accumulation 1, AdamW LR 0.0003/weight decay
0.0001, constant LR, maximum 30 epochs/patience 5 and source-only macro EER
selection/reload. No resume, target evaluation or model revision is authorized.

Bounded F3 source-only forward/backward/optimizer probes compared 2, 16 and 32
workers. Longer 120-step probes discarded 64 warmup steps: 16 workers measured
111.67 recordings/s and 32 measured 116.63; both had less than 0.1% loader wait.
Select 16 training workers, retain 4 development workers and prefetch 2. The
small throughput difference does not justify doubling worker count. These are
short operational measurements, not full-epoch speed guarantees or complete
scientific recipe candidates. Selection uses no target results.

F1/F2 used 2 training workers; changing workers can change random-crop RNG
assignment, so do not claim identical trajectories across loader settings.
The sampler, crop distribution, scientific settings and input/scoring policy
remain unchanged. Reuse the verified centered source-development features;
random training crops continue through both frozen encoders. Review the new
evaluation-only provenance entry separately while preserving all original
training-file hashes and the prior freeze. Local measurements, reviewed freeze
and launch evidence live in `docs/local/lacf_f3_launch_20261013/`. No repeated
full-cache scan or multi-hour encoder validation is implied by that metadata
addition. F3's selected checkpoint still requires full-source reload verification
before its completion marker; no automatic F4 advancement is authorized.

## Planned LACF F2 boundary and preliminary comparison (2026-10-12)

Latest owner clarification: this is a shared plan, not an instruction to implement
the exporter or start evaluation now. The owner will arrange the WavLM artifact
copy from SSH1. The queue advancement hold was already applied; F2 continues
normally and F3/F4 remain held. Actual evaluation execution needs a later owner
instruction. The proposed independent-run policy below describes the plan,
not current authorization to open targets.

Finish the current optimized native-10 s, seed-1234 LACF F2 run using its
unchanged source-only selection, patience and selected-checkpoint reload.
Hold automatic advancement to F3/F4. After F2 completes and both runs are
verified, the proposed next step is native P1 evaluation of the frozen LACF F1/F2
checkpoints before the wider comparison is complete. Compare matching completed
WavLM batch-96, seed-1234 folds: F1 on SpeechFake test and F2 on CFAD clean unseen
test. If subsequently instructed, this would revise the earlier target-access
timing for these two completed-run evaluations only. It does not authorize FT4,
ablations, external tests, duration controls or further training changes.

Keep canonical membership, spoof-score direction, source-only raw and normalized
threshold calibration, prespecified transductive reporting and confidence
intervals. Native LACF uses the centered common interval of at most 10 s fixed
below; native WavLM retains full-utterance development/test preprocessing.
Disclose those input and encoder-training differences: this compares complete
systems, not an isolated test of freezing or duration. Do not choose evaluation
crops/settings using test scores or use historical WavLM F1 numbers as a
substitute for the matching current baseline runs.

Freeze each evaluated checkpoint/configuration and record independent-run
evaluation authorization without claiming a comparison-wide freeze. Native
LACF score export still requires implementation and synthetic/source validation
before target inference; authorization alone does not establish readiness.
Report separate fold results and identify any F1/F2 average as preliminary,
not a completed four-fold result. Test feedback may describe the frozen models;
changes prompted by it are exploratory, cannot silently replace principal rows,
and require independent confirmatory data for new generalization claims.

## Owner-approved independent-fold evaluation (2026-10-06)

The owner explicitly authorizes evaluating completed WavLM batch-96 F1/F2/F3
independently now, then adding F4 after it is trained. This supersedes the
comparison-wide target-access barrier below for these completed-run evaluations;
it does not claim that the other models' recipes or LACF are already frozen.
Use `--confirm-run-frozen`, record the independent-run policy in reports, and
leave `comparison_wide_freeze_confirmed_by_operator=false`. The legacy
`--confirm-protocol-frozen` remains available only when that wider freeze has
actually been completed.

Retain completed-checkpoint/configuration verification, exact source-dev
membership, source macro-EER reload checks and source-only threshold calibration
before opening the target. Target results must not tune WavLM, LACF, other
baselines, prompts, recipes or ablations. Later target-informed changes are
exploratory, not replacements for principal comparison rows. Disclose this
evaluation timing; do not retroactively claim a comparison-wide pre-target
freeze. Future model evaluation decisions must retain these safeguards.

Current launch is native P1 only, F1→F2→F3 at seed 1234: batch-one BF16,
8 workers, prefetch 2, and 1,000 bootstrap resamples (seed 2026). The short
source-only benchmark found under 0.4% loader waiting, so increasing workers is
not supported by evidence. The initial 8 GiB allocator ceiling caused an OOM
on a 124-second full recording despite free physical GPU memory. The owner's
2026-10-06 follow-up removes that ceiling: evaluation now uses available GPU
memory without a configured allocator limit. This is an execution-memory fix,
not a target-performance-driven model or input change. Shared GPU use can still
cause a genuine OOM; any scoring failure stops the queue without cropping,
skipping audio or changing scores.

Interrupted CSV exports are now append-only and have checkpoint-, ordered
membership-, model-code- and input-policy-bound recovery journals. Completed
source CSVs retain their existing manifest checksums. An exception flushes and
registers the valid prefix; the next launch verifies it and scores only the
remaining records. Changed hashes/identities or uncommitted tails after a forced
kill fail closed and are preserved for inspection. The original F1 temporary
export predates journals: its 163,299 ordered rows were checked against canonical
SpeechFake membership and explicitly adopted from the known failed launch.
This one-time adoption records the existing file hash/count, not a claim that
the old exporter had already registered a historical partial-file checksum.

Each fold retains separate immutable `metrics.json`, registered score CSVs,
checkpoint identity and `evaluation.log`. After F1/F2/F3, write
`partial_summary_f1_f2_f3.json`, with `publication_summary=false`, missing F4,
no four-fold mean and no across-seed SD. Once F4 finishes, score F4 only using
the same settings and aggregate existing F1–F4 reports into `summary.json`.
Do not rerun, overwrite or pool earlier target datasets. Partial and complete
summaries are distinct artifacts. P2 external prerequisites and P3/P4 analyses
remain separate from this native P1 queue.

Status updated 2026-10-02: fairness safeguards strengthened with project-owner approval before recorded target evaluation. The fresh batch-64 WavLM F1 seed-1234 run finished through early stopping at epoch 17; its best source-selected checkpoint is epoch 12. Earlier interrupted batch-96/128 runs remain pilots, not valid continuations of the batch-64 recipe. No target score CSV, target metrics report, or score manifest was found in project outputs at this update. The latest explicit project decision takes precedence over older planning documents.

Latest explicit batch decision on 2026-10-02: use **batch 96** for the new WavLM study family `wavlm_bs96`, keeping optimizer, learning rates, scheduler, weights, patience, precision, and loader settings unchanged. One synthetic full-length batch-96 forward/backward/Adam step passed with finite loss and 27.78 GiB peak reserved CUDA memory. This establishes memory feasibility, not target performance or guaranteed GPU saturation. Queue F2, F3, F4 sequentially at seed 1234. Preserve the completed batch-64 F1 under `outputs/wavlm/f1/1234/` as a separate source-only recipe/pilot record. **F1 must be retrained at batch 96 before the four-fold batch-96 publication summary**; do not mix its old checkpoint into that family. Changing batch before any recorded target result is a declared project decision; no target informed it.

Latest explicit seed decision, 2026-10-05: due to training time, **WavLM uses seed 1234 only** across the four batch-96 folds. Seeds 2345/3456 will not be trained for this model. Report this compute-budget limitation explicitly: no across-seed standard deviation or claim of seed robustness is available. Retain the shared target metrics and fixed-model target-bootstrap intervals, which do not estimate training randomness. Other models retain the three-seed plan unless the owner changes them separately. This decision does not waive the comparison-wide target freeze, complete an interrupted fold, or authorize mixing batch-64 and batch-96 checkpoints.

**Owner AASIST seed decision, 2026-10-06:** family `aasist` uses **1234 only**
across all four folds; do not schedule 2345/3456 for AASIST. This supersedes its
earlier three-seed plan while preserving the architecture and training recipe.
A single-seed study is valid with explicit disclosure, but does not reproduce
the AASIST paper's three-run average or measure seed stability. Report point
estimates and conditional target-bootstrap intervals; across-seed SD is
unavailable (`null`). Other models' seed plans remain unchanged unless separately
changed by the owner. This decision authorizes no GPU pilot or training launch
and does not waive source-only selection or the comparison-wide evaluation gate.

## Research question and comparison set

Measure how detectors trained on three source datasets transfer to a fourth, unseen dataset. The main comparison set is WavLM-WA, AASIST, multi-level SSL feature gating, SAM-AASIST, LHCC, and LACF. SAM-AASIST names the optimizer and its underlying network; SAM alone is not a model. LACF-10s is the main proposed method. A separate matched-four-second evaluation compares WavLM-WA and LACF-4s; native WavLM-WA full-utterance evaluation is not a four-second test-time control. RawNet2 and other candidates belong in an extension table only if they are subsequently given the same protocol.

All trainable methods use the same source-domain membership, held-out targets, label convention, score orientation, checkpoint criterion, and final evaluator. Each method retains the waveform duration, architecture, and preprocessing needed to reproduce its method. Batch size and learning rate are model-specific because the models have different memory footprints, optimizers, and pretrained components; the numerical recipe is fixed for each model across all folds and seeds before target results are inspected.

## Data and target isolation

Use the official dataset-specific readers in `src/audio_deepfake_detection/data.py`. Raw datasets under `/mnt/salt/datasets/audio-deepfake` are read-only. The disposable `/mnt/drive/audio-deepfake-cache` mirrors protocol-selected original audio and must preserve the readers' membership and file formats. Never use a fixed cached crop or cached target labels for training.

| Fold | Source train and development domains | Final held-out target |
| --- | --- | --- |
| F1 | ASVspoof 2019 LA, ASVspoof 5 Track 1, CFAD clean | SpeechFake `test_all` |
| F2 | ASVspoof 2019 LA, ASVspoof 5 Track 1, SpeechFake | CFAD clean unseen test; seen test reported separately |
| F3 | ASVspoof 2019 LA, CFAD clean, SpeechFake | ASVspoof 5 Track 1 evaluation |
| F4 | ASVspoof 5 Track 1, CFAD clean, SpeechFake | ASVspoof 2019 LA evaluation |

Use only each source's official train split for optimization and official development split for model selection and threshold calibration. ASVspoof 5 development data are excluded entirely in F3. Do not use any target train, development, or evaluation label to choose a model, seed, prompt, loss weight, hyperparameter, checkpoint, or threshold. Target evaluation data are opened only after the run's checkpoint and configuration are frozen. External ASVspoof 2021 DF, PartialSpoof, and MLAAD/M-AILABS tests follow after the four-fold study is fixed.

Labels are `0 = bona fide` and `1 = spoof`. Every model emits one raw score for which **larger means more spoof-like**. Two-logit models return `spoof_logit - bona_fide_logit`; one-logit models return their spoof logit. A sample is predicted spoof when `score >= threshold`.

Target isolation applies across methods: target scores, metrics, errors, listening examples, or unlabeled distributions from one detector must not guide another detector's architecture, recipe, prompts, or ablations. The sole authorized use of unlabeled target score statistics is the frozen transductive evaluation branch. The 2026-10-06 owner-approved completed-fold policy above supersedes the comparison-wide precondition for the authorized WavLM runs, retaining target isolation. Official source train/dev use in another prespecified fold remains permitted; it does not authorize adapting recipes to held-out evaluation results.

## Training and selection rules shared by all models

- Run source-only feasibility pilots under the comparable tuning-effort policy below, then freeze each recipe before its final fold/seed runs. A pilot may establish batch feasibility and complete source-development evaluation. Record each adaptation and its source-only reason. Never revise recipes in response to any method's target results.
- Final runs use seeds **1234, 2345, and 3456**, except the owner's declared compute-budget exceptions: **1234 only** for families `wavlm_bs96`, `aasist` and the initial `lacf`/`lacf4s` studies. Disclose unequal replication when comparing models; do not treat their target-bootstrap intervals as across-seed uncertainty. Seed Python, NumPy, PyTorch, CUDA, sampler, and DataLoader workers. Record library/CUDA versions, accelerator, code revision, and complete run configuration. Deterministic algorithms are best effort; record any nondeterministic operation rather than silently changing model behavior.
- One epoch makes as many replacement draws as there are source-training records in that fold. For the standard baseline sampler, choose a source domain uniformly, then an utterance uniformly within that domain; retain each domain's natural class ratio. Use the same sampler for all standard baselines unless the reproduced method requires a different one. LACF uses a declared domain-and-class-balanced sampler: choose domain uniformly, class uniformly, then utterance uniformly. Its A0–A10 ablations use this same sampler. Report the sampling difference when comparing LACF with a standard baseline.
- Use the model-specific batch and optimizer recipe below. Batch means examples per optimizer device; effective batch is batch times gradient accumulation. For accumulation, divide each microbatch loss by the actual number of microbatches in that optimizer step. Do not silently change batch, accumulation, loss weights, learning-rate schedule, input duration, or augmentation between folds.
- For WavLM on the 32-core H200-35C host, use 16 training workers, 4 workers per source-development loader, prefetch factor 2 per worker, pinned host memory, and persistent workers. These settings followed an early, pre-checkpoint F1 loader pilot that showed I/O wait with 8 workers. Other models start with source-only throughput pilots. Evaluation batch size is 1 for full-utterance or variable-length input. Fixed-length models may use a larger evaluation batch only after verifying that every per-utterance score matches the batch-1 result within a documented numerical tolerance. Loader throughput changes do not alter the sampler or model recipe.
- Evaluate each source development domain separately after every epoch. Select the checkpoint with the lowest **unweighted mean of the three source-development EERs**. Improvement requires a strictly lower macro EER; ties retain the earlier checkpoint. Early stopping uses only that macro EER. Save both best and last checkpoints. Never select on pooled source EER or target EER.
- Use mixed precision only where specified and verified for the model. Record the precision and any allocator setting. A CUDA out-of-memory error is a failed pilot, not a reason to change only one fold's recipe.

## Prespecified model recipes

Published-method starting values below were checked against the five supplied papers and, where available, the authors' released configurations; these take precedence over the earlier `SOTA_Model_details.pdf` summary. LACF starting values come from the supplied implementation plan and updated pipeline. Values marked **study choice** were not established by the original authors and must be fixed after a source-only feasibility pilot. This table is a prespecified starting recipe, not a claim that every value was reported by the authors. Batch 128 is not the main-study default for any of these baselines; it may only be evaluated as a separately named batch-size sensitivity experiment.

| Model | Train input; evaluation input | Batch × accumulation | Optimizer and initial LR | Schedule; maximum epochs; early-stop patience | Loss and other fixed settings |
| --- | --- | --- | --- | --- | --- |
| WavLM-WA | random 4 s at 16 kHz; full utterance | **96 × 1 (latest project decision; paper used 32; earlier batch-64 F1 kept separately)** | Adam; WavLM `2e-5`, layer weights/classifier `5e-3` | exponential `gamma=0.95`; 100; 5 (**study choice; paper patience 50**) | weighted CE for `[bona fide, spoof] = [9, 1]`; BF16; 13 learned representation weights. Current script omits the paper's MUSAN/RIR and codec augmentation, initial-weight regularization, and layer-wise LR decay; do not call it an exact reproduction until these are implemented and verified. |
| AASIST | random 64,600-sample train crop after 16 kHz resampling; first 64,600 samples for dev/test; repeat short audio | **24 × 1** | Adam `1e-4`, weight decay `1e-4`; FP32 | per-update cosine to `5e-6`; 100; 5 (**study-choice patience**) | weighted CE, reorder original class weights to `[0.9, 0.1]` and logits to bona-fide/spoof order; official architecture. Frequency masking off per released config; no RawBoost; no SWA under shared single-best source-only checkpoint policy. |
| SSL feature gating, version2 | random up-to20s at16kHz, dynamic right-zero-padding in training; unpadded full utterance in dev/test | **5 × 1** | Adam `3e-6`, weight decay `1e-4`; FP32, full frontend fine-tuning | constant LR per released optimizer; 10; 3 | XLS-R300M,25states,128-D SwiGLU,four MultiConv blocks,four-head pooling; weightedCE `[0.9,0.1]` plus differentiableCKA,coefficient1. NoRawBoost; layout/CKA repairs. Owner22October training-cap adaptation; retain full dev/test. |
| SAM-AASIST | AASIST's 64,600-sample policy | **24 × 1** | SAM with Adam base optimizer at `1e-4` | cosine to `5e-6`; 100; 5 (**study-choice patience**) | `rho=0.05`, weight decay `1e-4`, **RawBoost off (owner 2026-11-09; released algorithm0)**; weighted CE `[0.9, 0.1]`. Released config includes an In-The-Wild validation split: replace it with source-only development splits in every LODO fold. |
| LHCC | exactly 64,600 samples at 16 kHz, truncated/repeated | **8 × 1** | Adam `1e-6`, weight decay `1e-4` | schedule not reported; 10; 2 | XLS-R 300M low/high-level features, AFM, DCM, weighted BCE and RawBoost. Numeric class weights are not reported. Paper uses bona fide=1/spoof=0 and `1 - p_bona_fide` as spoof score; map labels and scores explicitly. |
| LACF-10s frozen | one common physical interval, at most 10 s; resample it separately to WavLM 16 kHz and CLAP 48 kHz | configurable; default 4 × 8, effective 32 pending source-only pilot | AdamW `3e-4` for adapter/classifier, weight decay `1e-4`; no automatic LR scaling | constant LR (owner-approved); 30; 5 | BF16 mixed precision with FP32 sensitive calculations; 661,479 trainable adapter/head parameters; seed 1234 only; `BCEWithLogits + 0.25 semantic BCE + 0.10 bona-fide JS`; freeze WavLM and CLAP; eight fixed anchors and temperature `0.07`. |
| LACF-4s frozen | same 4 s physical interval at 16/48 kHz | configurable, same effective batch as LACF-10s (old 8 × 4 assumption superseded) | same as LACF-10s | same as LACF-10s | same as LACF-10s; only input duration and feasible microbatch differ. |

For optional LACF-FT4, initialize from the corresponding frozen model, unfreeze only the top four WavLM Transformer blocks at `1e-5`, keep CLAP frozen, and retain the adapter/classifier LR unless a source-only pilot establishes a different fixed value. Report frozen and FT4 results separately. For optional SAM variants other than SAM-AASIST, create a separate named recipe and result row.

AASIST implementation status, 2026-10-04: the unmodified authors' network at commit `a04c9863f63d44471dde8a6abcb3b082b07cd1d1` is vendored with its MIT license, using random initialization rather than released trained weights. The LODO adapter corrects the upstream exact-length random-crop error, includes the last valid crop start, resamples non-16 kHz sources, and retains all epoch draws (`drop_last=False` rather than the released train loader's `True`). The upstream trainer's SWA stage and development-triggered target evaluation are not used; select the single lowest macro source-dev EER checkpoint as required above. These are disclosed study adaptations, not an exact published-run reproduction. Batch-24 CPU forward/backward/Adam feasibility passed with finite loss/gradients; CUDA memory/throughput, real-source development scoring/reload and source-only recipe validation remain pending while WavLM occupies the GPU. Loader settings start at train workers 8, dev workers 4, prefetch 2, evaluation batch 1. No target evaluation or comparison-wide freeze completion is implied by implementation readiness.

Model-specific preprocessing is preserved in the main comparison. Report training, development, and test duration separately. The matched-four-second evaluation and LACF-4s versus LACF-10s duration ablation are separate prespecified tables under the safeguards below. No target-dependent crop choice is allowed.

The SSL-gating full-input/RawBoost discrepancy is resolved in the 2026-10-18 adaptation below. Before implementing LHCC, resolve the paper's apparent conflict between a stated frozen XLS-R backbone and its end-to-end optimization algorithm; record the decision and treat any alternative as an ablation. For WavLM-WA, either implement the published augmentations and regularization for the primary baseline, or label the current no-augmentation implementation as a simplified baseline and avoid claiming a faithful reproduction. Keep these decisions source-only and recorded before inspecting target results.

Paper-specific reading notes and source links are in `SOTA_PAPER_NOTES.md`.

## Fair-comparison safeguards fixed on 2026-10-02

### 1. Match physical evaluation evidence for duration claims

Keep native input policies in the main table. Label the current WavLM row **4 s train / full-utterance dev and test**. For planned native LACF evaluation, fix a deterministic centered interval of at most 10 s for LACF-10s and at most 4 s for LACF-4s, on both source development and target. The WavLM and CLAP branches always receive the same interval before separate 16/48 kHz resampling.

Prespecify an additional **matched 4 s test-time evidence** comparison:

- Score WavLM-WA and LACF-4s on the same centered physical interval of every utterance. On the original decoded mono waveform of length `N` at rate `r`, select `L=min(N,4*r)` samples starting at `floor((N-L)/2)`, before resampling. Retain the original utterance ID. Crop selection never depends on labels, scores, model, or attack type.
- Keep all available signal for clips shorter than four seconds. Disclose encoder-required padding/repetition; it supplies no new observed audio. Do not add multiple-crop selection or sliding-window aggregation to this controlled arm.
- Apply the same interval policy to source-development and target scoring. Derive new raw and normalized thresholds from the controlled source-development scores; full-utterance thresholds cannot be reused for cropped targets.
- Use each method's frozen source-selected checkpoint and record its SHA-256 and original selection policy. Verify WavLM's native source EER against its completion record first. The controlled source EER need not equal the full-utterance checkpoint-selection EER; that difference is not a reload error.
- Store controlled scores/metrics separately under the existing output convention, using distinct result identities such as `wavlm_eval4s` and `lacf4s_eval4s`. Record duration, crop rule, training recipe, and checkpoint-selection policy. Never mix native and controlled rows in the same fold/seed summary.

This controls final scoring evidence. Encoder pretraining, optimizer, and native checkpoint selection can still differ and must be disclosed. A fully matched training/development/test-duration claim would require a separately prespecified WavLM run selected on four-second source development; do not relabel the current run that way. For LACF-4s versus LACF-10s, retain the same recipe except duration and necessary microbatch/accumulation, with effective batch unchanged.

The controlled exporter is planned work; the current WavLM evaluator still implements native full-utterance scoring. This policy change does not claim that controlled scoring is implemented.

### 2. Make tuning opportunity and actual effort comparable

Start from the paper and official implementation. Tag each recipe value `PAPER-EXACT`, `OFFICIAL-CODE`, `SOURCE-ONLY-ADAPTATION`, or `PROJECT-DECISION`; record paper/code conflicts and label simplified reproductions explicitly.

Allow each principal method at most **three complete source-only candidate recipes**, including its starting recipe. Declare candidates and the intended search before executing them. Use F1 source train/dev and pilot seed 1234 for recipe selection; compare the candidates' best checkpoints using source-development macro EER, with ties retaining the earlier candidate. Reuse the selected recipe across every fold and seed. A validated published baseline can retain its starting recipe without spending all three trials; LACF receives no extra undisclosed search allowance.

Log correctness repairs and loader checks separately; they cannot disguise additional scientific candidates. Numerical LACF adapter/loss choices explored during pilots count toward its budget. Prespecified A0–A10 ablations test hypotheses and are not a pool from which to retrospectively choose the principal method.

Record all candidates, adaptation reasons, pilot fold/seed, selected epoch and source EER, failed attempts, development-evaluation counts, optimizer updates, GPU hours, peak memory, and training/evaluation time. Report actual effort when fewer trials are used. Comparable opportunity does not require equal batch sizes, epochs, or GPU hours. Disclose pretrained encoders and total/trainable parameter counts separately.

### 3. Match sampling and augmentation for mechanism claims

The main table preserves the declared method recipes. Standard baselines use domain-balanced sampling with natural within-domain class ratios; LACF and A0–A10 use domain-and-class-balanced sampling. Disclose sampler, augmentation, class/loss weights, input durations, and encoder freeze/fine-tune policies. Main-table gains concern the whole system and recipe; they do not alone isolate relation features.

For LACF mechanism ablations, hold source membership, sampler, crop policy, seeds, effective batch, augmentation, applicable encoder checkpoints/freeze policy, checkpoint criterion, and evaluator fixed. Use LACF's WavLM Base+ for its speech-view controls; the native WavLM Base baseline does not substitute for that architecture control. Match adapter/head capacity where feasible and disclose necessary differences. Frozen LACF starts with no augmentation; if a logged source-only candidate changes this before the global freeze, its selected augmentation applies to all applicable mechanism controls.

| ID | Prespecified control | Tested change |
| --- | --- | --- |
| A0 | LACF WavLM encoder with binary head | Speech-view reference under the LACF recipe |
| A1 | LACF CLAP audio encoder with binary head | Audio-language-view reference |
| A2 | Concatenated WavLM/CLAP features with binary head | Ordinary fusion versus language-anchor relations |
| A3 | Earlier three-branch proposal | Previous fusion design; disclose required architectural differences |
| A4 | CLAP anchor probabilities only | Language anchors without WavLM |
| A5 | WavLM anchor probabilities only | WavLM projection without cross-view relations |
| A6 | Both anchor distributions | Common anchor space before relation features |
| A7 | A6 plus absolute difference and elementwise agreement | Agreement/disagreement features |
| A8 | A7 plus JS divergence and both entropies | Full relation representation without bona-fide JS loss |
| A9 | A8 plus bona-fide JS loss | Proposed frozen LACF |
| A10 | A9 plus top-four WavLM fine-tuning | Optional fine-tuning contribution |

Keep the WavLM semantic loss at its common selected value for A5–A9 where defined; change only the tested component/loss. A10 intentionally changes encoder freezing. Controls without an applicable view/distribution omit undefined losses and document those omissions. Do not claim an architecture-only contrast if objective or capacity also necessarily differs.

### 4. Prevent target feedback from crossing model boundaries

Original 2026-10-02 precaution: before inspecting any method's first held-out target result, freeze the comparison-wide protocol, principal result rows, LACF architecture/prompt bank, A0–A10 hypotheses, duration-control rules, tuning budgets, and source-validated final recipes for all principal methods. The owner revised target-access timing for completed WavLM folds on 2026-10-06 and completed SOTA runs on 2026-10-12. The LACF F1/F2 comparison described above remains a proposal pending an execution instruction. All no-target-guided-tuning rules remain in force; the wider freeze is not represented as complete.

Freeze these eight concepts and their ordering:

1. `natural human speech`
2. `authentic human voice recording`
3. `naturally produced human voice`
4. `synthetic speech`
5. `text-to-speech generated voice`
6. `voice-converted speech`
7. `AI-cloned human voice`
8. `neural-vocoder generated speech`

The first three are bona-fide concepts and the remaining five are spoof concepts. Use exactly `{concept}`, `a recording of {concept}`, and `this audio contains {concept}` for every concept. Normalize each frozen CLAP text embedding, average the three for each concept, and L2-normalize its prototype. Target audio, scores, and errors cannot guide prompts or ordering. Initial temperature and loss coefficients remain in the recipe table; settle any permitted source-only numerical trials before target feedback.

Each final freeze record contains a date, code revision, tagged recipe, pilot evidence/search log, known reproduction limitations, and confirmation that no target results guided decisions. At this update, WavLM has a completed source-only run; remaining methods still need implementation and source validation. The comparison-wide gate is therefore **not yet complete**.

Once target feedback exists, the principal study stays fixed. A later design/recipe change prompted by it is exploratory, needs separately identified results, and requires independent confirmatory data for a new generalization claim. It cannot silently replace a frozen principal row. Unlabeled z-score transfer remains the sole prespecified target-statistic adaptation.

## Shared final evaluation

The model hands the evaluator an utterance ID, dataset, binary label, and raw spoof score. Source-development scores are saved per domain. Target scores are generated once from the frozen best checkpoint. All metrics below use identical code for every model.

1. **Selection:** source-domain EERs and macro source EER determine the checkpoint and early stopping as above.
2. **Ranking:** report held-out target EER and AUROC. EER is a descriptive target metric; its target-derived crossing point is never used as a deployable threshold.
3. **Strict raw transfer:** pool raw source-development scores, derive source APCER operating thresholds at 1%, 5%, and 10%, freeze them, then report target APCER, BPCER, and ACER at each threshold. With high scores indicating spoof, `APCER(t) = P(score < t | spoof)`, `BPCER(t) = P(score >= t | bona fide)`, and `ACER = (APCER + BPCER)/2`. For each requested rate `a`, sort pooled source spoof scores ascending and select the element at zero-based index `floor(a * n)` as the threshold; this yields source APCER no greater than `a` under the stated `>=` decision rule, including ties.
4. **Unlabeled z-score transfer:** normalize each source-development domain independently using its own score mean and population standard deviation (`ddof=0`), pool normalized source scores, and derive the same three APCER thresholds. Normalize target raw scores with the **unlabeled target score distribution's** own mean and population standard deviation, then apply the frozen normalized thresholds. Reject a domain if its standard deviation is at most `1e-12` or any score is non-finite. This branch uses target score statistics and must be labeled **transductive**, not strict zero-shot. Report target APCER/BPCER/ACER for this branch; EER/AUROC need only be reported once because a positive-scale z-score preserves ranking.
5. **Uncertainty and aggregation:** for each fold and seed, report 95% class-stratified percentile bootstrap intervals for target EER, AUROC, and transferred APCER/BPCER/ACER, using 1,000 target resamples and bootstrap seed `2026`. Keep source-calibrated thresholds and the full target's unlabeled z-score statistics fixed inside the bootstrap. For three-seed models, report mean ± sample standard deviation for each fold. For single-seed WavLM, AASIST and initial LACF, report the seed-1234 point estimate, no across-seed standard deviation (`null` in summaries), and the per-run conditional target-bootstrap intervals. Report an equal-weight mean across four folds, retain per-fold results and disclose the replication difference. Do not pool targets of very different sizes into one headline score or label F1/F2/F3 alone as a complete four-fold result.

The `>=` tie convention, population standard deviation, degenerate-score check, threshold order statistic, and bootstrap design must be implemented once in the shared evaluator and tested with synthetic scores before final model comparisons.

## P2–P4 supplementary evaluation (implementation added 2026-10-05)

The main overall plan's P2–P4 apply to proposed methods and the baselines used to
support the corresponding claims. `scripts/evaluate_extended.py` provides one
shared report path; native score export currently supports the implemented
WavLM and AASIST only. Other detectors must export the same spoof-oriented CSV
contract with matching checkpoint/metadata provenance when implemented. These
analyses do not require new training or additional WavLM seeds. Implementation
and synthetic CPU checks are **not** completed real-data evaluation or permission
to bypass the comparison-wide freeze.

- **P2:** ASVspoof 2021 DF is the primary external test. Use official DF full
  evaluation keys, selecting `eval` and `notrim`, never progress/hidden trials.
  Before opening any P2 target, document the single deployment checkpoint's
  source-only fold/configuration selection reason in an immutable selection
  record bound to model, fold, seed, completion file and best-checkpoint hashes.
  Reuse that same record/checkpoint for DF, MLAAD/M-AILABS and PartialSpoof;
  do not choose the best fold on external results. The code does not invent a
  deployment-fold choice or waive the remaining models' seed plan. P2 raw
  threshold transfer is strict zero-shot; the separately labeled unlabeled
  z-score branch is transductive. PartialSpoof is an utterance-level stress
  test, not a segment-localization claim. MLAAD negatives are the unique genuine
  M-AILABS files referenced by official `original_file` metadata, not unrelated
  real audio. Disclose the available MLAAD release/languages, genuine-reference
  deduplication and class counts; do not claim the installed release is v10
  without confirming it. ASVspoof 2021 and PartialSpoof reuse earlier ASV source
  material, so these stress tests are not claims of wholly independent corpus
  provenance. No optional corpus is a hyperparameter-development set.
- **P3:** reuse F1 SpeechFake test scores for official `TTS`, `VC`, `NV` and
  per-model groups; reuse F3 ASV5 and F4 ASV2019 scores for per-attack groups.
  Each spoof-generator/attack row includes the full parent bona-fide reference,
  explicitly recorded with counts; do not pool these overlapping rows. Report
  actual attack IDs within their dataset namespace. A held-out dataset's IDs
  were not observed in that dataset during source training, but this does **not**
  establish cross-dataset generator-family novelty. Family-level known/unseen
  claims still require a verified cross-dataset mapping; the implementation
  marks this unknown rather than inferring it from matching/different ID names.
- **P4:** F2 CFAD clean/noisy/codec unseen tests are primary; seen tests are
  separate secondary reports. Read the distributed test waveforms without
  regenerating corruptions. Report condition, noise, SNR, noise×SNR and codec
  groups. F3 ASV5 reports C00–C11 codec groups; map official `-` to uncoded C00.
  Match only declared original IDs (ASV5 `CODEC_SEED`, CFAD checked filename
  convention and class/source directory) for descriptive strict-raw clean/error
  differences. Average multiple variants within each original before averaging
  originals, record matched class counts, and do not attach unpaired bootstrap
  intervals to paired deltas. A relation-stability LACF variant is later work,
  not silently included in the main detector.

All thresholds remain those of the completed native source-development run;
source macro EER and CSV hashes are verified before evaluation metadata is
opened. P3 and ASV5 P4 subsets retain the **full target partition's** unlabeled
z-score statistics, never per-generator/per-attack/per-codec recalibration.
CFAD's separately distributed clean/noise/codec test corpora each use their own
complete unlabeled partition statistics; their subgroups retain those parent
statistics. Fixed source thresholds and fixed parent target statistics are
retained in class-stratified 95% percentile bootstrap intervals (1,000 resamples,
seed 2026). Single-class subgroups report the defined class-conditional error
and its interval; EER, AUROC and ACER are `null`, not invented. These intervals
are conditional on the frozen model, do not estimate seed variability, and are
descriptive across many overlapping subgroup comparisons, not multiplicity-
corrected significance tests. Metric rates remain fractions; paired differences
may be negative and are not clamped.

Store supplementary artifacts under
`outputs/<family>/<fold>/<seed>/analyses/<p2|p3|p4>/<dataset>/`, separate from P1.
Bind score exports to canonical membership/labels, metadata, source calibration,
best checkpoint and completion hashes; refuse mismatched/replaced/unregistered
scores and existing report overwrites. P3/ASV5 P4 reuse verified P1 CSV bytes.
The default supplementary command does CPU reporting only; `--export-scores`
explicitly enables GPU inference at batch 1 using the model's unchanged native
preprocessing. All commands require operator `--confirm-protocol-frozen`;
this is an acknowledgment, **not an automated proof** of scientific freeze.
WavLM P1 also accepts the narrower owner-approved `--confirm-run-frozen`
acknowledgment described at the start of this document; it does not assert a
completed comparison-wide freeze.

Initial availability inspection (before the 2026-10-06 acquisition):
`/mnt/salt/datasets/audio-deepfake` exists (the spelling `datsets` does not).
CFAD robustness, SpeechFake generator annotations, ASV5 codec keys and
PartialSpoof utterance eval keys were present. ASV2021 archives contained
trial-ID lists and source mapping metadata, without full CM keys; genuine
M-AILABS audio was not found among the top-level corpora. No raw dataset,
active training run or existing result was changed by that implementation.

**2026-10-06 acquisition update:** the owner authorized a separate tmux download
queue. Official DF full keys passed organizer MD5 verification and were installed
at `asvspoof2021/extracted/keys/DF/CM/trial_metadata.txt` under the existing dataset
root. The current reader selects 533,928 `eval`/`notrim` entries (14,869 bona fide,
519,059 spoof); these are metadata counts, not experiment results. M-AILABS
acquisition is in progress, with intended genuine root `mailabs/extracted/`;
verify the local acquisition completion/reference-validation records before use.
The download helper discovered malformed quoting under the current default
CSV interpretation of installed MLAAD Amharic Edge-TTS metadata. Its path-prefix
inventory avoids transcript parsing; the shared evaluator remains unchanged and
requires a parser correction/validation before MLAAD evaluation. No checkpoint
selection rule, model recipe, evaluation membership, freeze gate or seed policy
was changed by acquisition, and no P2/P3/P4 evaluation was launched.

## Evidence, outputs, and release gate

Store each final run under `outputs/<model>/<fold>/<seed>/` with `training.log`, `best.pt`, `last.pt`, `config.json`, source-development score CSVs, target score CSV, and `metrics.json`. The configuration records all recipe values, the selected epoch, source macro EER, checkpoint hash, code revision, dataset/cache roots, seed, package versions, precision, and allocator setting. Score CSVs contain at least `utterance_id,dataset,label,raw_score`.

Before a model enters the final table, verify protocol membership and local-cache counts, F3 target isolation, score orientation, source sampler frequencies, one forward/backward step at its fixed batch, complete source-development scoring, checkpoint reload, and synthetic tests for all shared metrics and threshold branches. The model's assumed recipe values must be checked and frozen using source-only evidence. Preserve interrupted or failed pilot logs separately from final runs; do not present the saved epoch-1 WavLM F1 checkpoint as a finished fold result.

## Operational updates: AASIST launch and native target cache (2026-10-07)

The owner authorized AASIST F1 training, seed 1234, and a separate native P1
test-audio cache while dataset acquisition continues. The recorded recipe is
unchanged. A short real-source GPU feasibility and six-example reload check
passed before fresh training; full source-dev and selected-checkpoint validation
remain pending. This does not establish comparison-wide freeze completion or
authorize AASIST target evaluation.

The target-cache copier preserves whole original file bytes, relative IDs,
metadata and labels, with SHA-256 and canonical membership verification. Require
all requested partition completion records before using that cache. Copying
files does not change model-specific preprocessing, the native versus
matched-duration distinction, any scientific gate or the validity of earlier
scores. Do not rerun or overwrite valid folds merely to switch storage roots.
See README for commands and the code guide for the copying/validation flow.

## LACF primary implementation and fidelity (2026-10-08)

This initial implementation entry records the earlier FP32/three-seed choices.
The later owner-approved Part 1 review below supersedes precision, seed and
fixed-batch assumptions while preserving the architecture and input processors.

The primary frozen architecture/trainer is implemented under `lacf/` and
`scripts/lacf/`, separate from SOTA code. The actual main DOCX, including all
tables/equations, and relevant original supplementary plans were checked.
`Updated_Pipeline.pdf` resolves the classifier ordering to pre-linear LN(35)
and LN(64), with GELU/Dropout(0.2) after each hidden linear layer, then 16→1.
Eight concepts, three templates, individual-template normalization before
prototype averaging, last-state masked WavLM pooling, adapter, temperature,
relation ordering/dimensions and all three loss equations retain plan values.

The later macro source-dev EER decision supersedes the main plan's older pooled
selection wording. The existing centered source-dev interval, batch 4×8,
constant LR and three LACF seeds are preserved. Primary optimization includes
all epoch draws and divides accumulated loss by the actual number of
microbatches in each update, including the final incomplete group. Bona-fide
JS is computed within each microbatch, with zero for an all-spoof microbatch;
it is not replaced with a new effective-batch/class weighting rule.

Processor/padding and precision were underspecified in the main plan. After
this was flagged, the owner delegated those implementation choices. Use FP32
and the selected checkpoints' standard processors: WavLM Base+ does not
normalize waveform amplitudes, right-pads with zero and supplies a validity
mask; unfused CLAP repeat-pads short audio, with no fabricated CLAP padding mask.
The same physical interval is selected before independent resampling; CLAP
cannot select a second crop. Too-short clips fail rather than being skipped.
Processor settings/revisions and enabled feature/loss/fusion configuration are
recorded in every run. Frozen WavLM/CLAP stay eval/no-grad in training.

Sources for processor behavior are the [WavLM Base+ checkpoint settings](https://huggingface.co/microsoft/wavlm-base-plus/raw/main/preprocessor_config.json)
and [unfused CLAP checkpoint settings](https://huggingface.co/laion/clap-htsat-unfused/raw/main/preprocessor_config.json),
cross-checked with the installed Transformers 4.57.6 implementation. No CLAP
original paper is included in the supplied canonical reference set; its API
behavior was verified in primary checkpoint settings and installed source.

Explicit relation-group/loss configuration and a dimension-declaring fusion
interface prepare later ablations without implementing unspecified variants or
changing the loop. Defaults implement the primary model. FT4, ablation runs,
matched-duration execution and a native target exporter remain later work.
Shared score orientation, calibration, raw/transductive reporting and confidence
interval code are unchanged. Implementation tests are synthetic CPU checks,
not source-only recipe/GPU validation or target-access authorization. Training
requires verified cache completion, available separately acquired checkpoints,
an authorized source-only pilot and the existing freeze discipline.

## LACF Part 1 owner decisions and review (2026-10-08)

Initial `lacf` uses seed **1234 only** across F1–F4. This overrides the main
plan's three-seed reporting and the earlier local implementation. Summaries
retain per-fold point estimates and conditional target-bootstrap intervals,
with across-seed SD unavailable (`null`); no seed-stability claim is supported.

Both frozen encoders remain eval/no-grad. Only adapter and relation classifier
train: **657,920 + 3,559 = 661,479** parameters. Use BF16 autocast for training
and source development, with FP32 parameters/optimizer state. Explicit FP32
boundaries cover encoder/backend normalization, masked mean pooling, embedding
normalization, anchor cosine/softmax, logarithms, JS/entropy and all losses.
CLAP's projected features are cast before its internal L2 normalization.
No gradient scaler, precision fallback, resume or automatic LR scaling.

AdamW LR 0.0003, weight decay 0.0001, constant LR, 30 max epochs, patience 5
and strict equal-domain macro source-EER selection remain fixed. Ties keep the
earlier checkpoint. Physical batch, accumulation, train/dev workers and
prefetch are configurable and recorded. Existing 4×8 defaults are conservative
starting values, not an owner-fixed final batch. Effective 96/128 are candidate
examples, not prescriptions; choose and freeze actual settings with source-only
evidence, then keep them consistent across folds. Changing physical microbatch
can change the bona-fide JS averaging even at equal effective batch; record it.

The simple launcher runs fresh F1→F2→F3→F4 and advances only after verified
completion identity, checkpoint hash, recipe and recorded source-dev reload.
It refuses existing fold directories and duplicate queues, stops on any
training/verification failure and performs no target scoring. Synthetic CPU
BF16 and queue fixtures establish implementation behavior only. Part 2 must
resolve any correctness blocker, verify source-cache completion and local
checkpoint availability, and validate authorized source-only CUDA integration,
memory/throughput and reload behavior before starting final training.

## Owner checksum exception for initial LACF (2026-10-08)

Historical exception, superseded by the subsequent completion report; the current
trainer no longer accepts its expired acknowledgment flag. The owner explicitly
waived waiting for the ongoing transfer checksum job;
leave that job running. This overrides the checksum-completion launch barrier
for initial LACF only. It does not establish byte integrity. Use the separate
`--acknowledge-unverified-cache-copy` flag, never `--confirm-cache-verified` for
this case. Provenance records `cache_verified_by_operator=false`,
`unverified_cache_copy_acknowledged=true` and
`cache_copy_checksum_status=unverified_owner_waiver` in each run/checkpoint.
No cache-verification completion marker is created. Canonical source train/dev
membership/labels/counts, required file existence and decoding remain mandatory,
as do actual source-only GPU feasibility, full source-development scoring,
selected-checkpoint reload and a common frozen recipe before final training.
Any later transfer checksum mismatch must be reported immediately.

### Subsequent checksum completion report (2026-10-08)

The owner relayed SSH1's successful verification at 05:35 on 8 October:
1,243,408 manifest files (approximately 180 GB), no differences or failures,
and verification finished. This supersedes the pending-checksum exception for
future runs. Record its evidence source as owner-relayed SSH1 confirmation;
SSH2 did not independently rerun the transfer checksum scan and does not have
the original manifest/log. The canonical audio check on SSH2 independently
passed membership/counts and full decoding for 1,243,402 required audio files;
do not equate that count with all manifest entries or claim the six-entry
difference has been reconciled.

The latest owner instruction retains source-only GPU validation as a gate
before full training, superseding the intervening request for immediate launch.
Continue only the preserved source-validation pilot, without new optimizer
updates or final-training initialization from its weights. Complete source-dev
scoring and exact checkpoint-reload score/EER checks before freezing the recipe
and launching fresh F1–F4 runs with `--confirm-cache-verified`.

## Historical owner duration order and frozen-development optimization (2026-10-09)

The owner stopped the first 10 s F1 run after two completed epochs to optimize
execution/logging, then authorized LACF-4s before fresh LACF-10s, each F1→F4,
seed 1234 only. Preserve stopped checkpoints and logs; no resume or pilot-weight
initialization. The supplied SOTA details PDF is a duration-comparison reference,
not authority to replace original paper recipes. Both duration arms retain the
same effective batch and approved primary architecture/losses/optimizer/precision;
source-only operational feasibility determines loading settings. No target
performance or training data from a held-out fold may guide the recipe.

Only centered source-development frozen encoder outputs may be persistently
cached. Random training crops still execute both encoders every epoch. The cache
binds exact canonical records/labels, duration, processors, revisions, code,
precision and environment. Encoder/backend dev batches stay one; variable-length
WavLM group normalization prevents assuming batched scores equal batch-one.
Current adapter/head scores and EER are recomputed each epoch. Reload verifies
unchanged frozen states and full canonical cached source scores; bounded direct
full-audio/cache comparisons check encoder execution fidelity. No score, adapter
output or target cache is used to select settings.

The old source-only 10 s preflight passed, but its code hashes cannot authorize
modified code or a 4 s run. Require a new duration-specific longest-input memory,
finite update, full source-dev scoring/reload record before launching that arm.
All-source canonical decoding and the owner-relayed transfer-checksum result
remain valid evidence; do not repeat these scans each epoch or claim an
independent SSH2 checksum audit. Physical/effective batch 132, accumulation 1,
train workers 2, dev workers 4, prefetch 2 are the measured candidate; retain the
same batch across durations. Short 10 s probes measured ~82→92 audio/s after
optimization; 4 s measured ~176 audio/s. These operational measurements are not
additional complete scientific recipe trials or final-fold results.

Finite losses and trainable gradients still block invalid optimizer updates.
CPU resampling kernels are reused without changing waveform arithmetic;
normalization/probabilities/JS/entropy/losses remain FP32. The equivalent masked
bona-fide JS reduction may change FP32 rounding, so do not claim identical
training trajectories. Duration-specific bounded dev logits matched the original
implementation and cached features exactly. The initial frozen-feature build
still costs a full encoder pass, with visible progress; reuse saves subsequent
passes. Training/export resume, FT4, ablations and target evaluation remain off.

Existing WavLM native source checkpoint selection and native test scoring use
full utterances despite 4 s training. Matched-four-second source calibration and
eventual target reporting remain separately labeled controls under this protocol;
LACF-4s training alone does not make existing WavLM reports a matched control.

## Latest owner decision: 10 s only (2026-10-09)

The owner stopped the 4 s-first queue to avoid another duration-specific multi-hour
preflight. Run fresh optimized **10 s F1→F4 only**, seed 1234; 4 s is deferred,
not automatically queued afterward. Preserve the interrupted 4 s check and old
10 s run. Approved architecture, sampler, losses, precision, optimizer, batch,
workers, selection and no-resume policy remain unchanged.

Retain the already passed full native-10 s source-development/reload evidence,
verifying its file hashes, canonical membership/labels/counts, scores/EER and
checkpoint identity. Before fresh training, bounded current-code regression
loads that original validation pilot to compare representative plus longest
source-dev direct/cached logits exactly with the saved scores, and repeats the
current longest-input finite update/memory check. This validates an execution
refactor without spending another pair of full scoring passes; label the new
record as reused full evidence plus bounded regression, not full current-code
rescoring. A mismatch blocks training. The optimized and original duration/input
policies and frozen official encoders are unchanged; no target data is used.

Fresh final folds never load pilot-trained adapter/head weights. The unavoidable
one-time full frozen-feature extraction is deferred to the first development
phase after the first training epoch, and source selection/reload uses current
backend scores thereafter. Completion still requires the full per-source scores,
strict macro source-EER checkpoint rule and selected-checkpoint reload. No byte
checksum or canonical decode scan is repeated. No 4 s, target evaluation, FT4,
ablations or failed-fold restart is authorized by this change.


## Current target-access policy (owner decision, 2026-10-12)

Completed SOTA runs may be evaluated independently. The owner removed the
comparison-wide freeze prerequisite for all SOTA models, superseding earlier
WavLM-only and AASIST-F1-only exceptions and older mandatory confirmation
instructions. This is permission to evaluate authorized completed runs, not
permission to launch all folds or additional protocols automatically.

Keep completion/checkpoint identity, source-only model/recipe selection,
source-dev reload verification and calibration, canonical target membership,
metrics and confidence intervals unchanged. Target results must never guide
any model's architecture, prompts, recipe or tuning. P2's documented source-only
checkpoint selection record and explicit native score-export permission remain
required; P2/P3/P4 have not been launched by this policy change.

Evaluation commands no longer need `--confirm-protocol-frozen` or
`--confirm-run-frozen`. The flags remain accepted only for old command
compatibility and do not assert a completed comparison-wide freeze. New reports
record `comparison_wide_freeze_confirmed_by_operator=false` and the independent
completed-run access policy. Existing valid metrics/provenance are preserved.

## LACF source-only pre-evaluation preparation (owner authorization, 2026-10-12)

F2 has finished; keep F3/F4 held. The owner now authorizes source-only F1/F2
checkpoint/cache verification, a bounded padding diagnostic and minimal native
score-export implementation. Target evaluation and retraining remain deferred.
This overrides the earlier planning-only restriction for preparation, not for
target access. No optimizer update or feature-recipe change is part of this work.

`python -m scripts.lacf.evaluate --run-dir <completed-run> --fold <fold>` defaults
to source preparation. It verifies the completed primary checkpoint, unchanged
frozen weights/prototypes and encoding code, processor revisions, canonical
source-cache membership/labels/checksums and recorded runtime, then exports
batch-one source scores and reproduces per-domain/macro source EER. It never
rebuilds a missing or mismatched cache. Source thresholds use shared calibration.
The separate bounded direct-audio audit records its sample IDs and scope in
`source_validation.json`; it is not a full direct-audio rescore or proof of
population-wide equality. Historical cache metadata lacks some dependency and
driver versions; retain that limitation rather than assert they were verified.

The source-only padding diagnostic compares individual encoding with WavLM
right-padding to 10 s in a logical batch of 132. Hold CLAP features fixed and run
the backend one recording at a time to isolate WavLM changes. Report class/domain
feature distances, logit shifts and explicitly labelled subset EERs. These are
diagnostics, not new complete recipe trials or target results. Do not patch
normalization into an existing model immediately before evaluating it.

The native exporter opens targets only with explicit `--evaluate-target` and
matching fresh-process source validation. A later owner instruction is still
required. Retain centered common up-to-10 s intervals, short recordings, dual
resampling, frozen eval encoders, BF16 logits and FP32 sensitive calculations.
Reuse the common raw/transductive metrics, 1,000-resample bootstrap (seed 2026),
canonical membership, score manifests and safe partial-score recovery. This
does not add training resume. Custom storage folder names record scientific
`model_family=lacf`; summary `--family lacf` applies the seed-1234 policy while
keeping F1/F2 summaries preliminary and across-seed SD unavailable.

Source preparation has passed on SSH2 for the original F1/F2 checkpoints. The
ignored pre-evaluation report records full cached EER reproduction, bounded
bit-exact direct/cache checks and the measured padding/batch sensitivity. The
diagnostic is consequential for feature consistency, but its subset EER changes
are mixed and do not establish that a revised recipe improves accuracy. Original
development and future native target scoring share the same individual-recording
policy. Keep that system intact unless the owner selects a separate revised
training recipe; reporting changes alone require no retraining.

## Native LACF F1/F2 evaluation launch (owner instruction, 2026-10-12)

The owner explicitly requested starting F1 and F2 evaluation and confirmed that
the recordings are on `/mnt/drive`. This supersedes the preceding deferral for
these two original checkpoints. Fresh source/checkpoint/scorer bindings passed;
canonical local target counts are 346,307 SpeechFake test recordings and 21,000
CFAD clean unseen recordings. Existing transfer evidence verifies destination
presence/sizes; full destination checksums remain waived and are not claimed.

Run sequentially in one durable tmux session, F1 then F2, with no automatic retry
and no overwrite of completed metrics. Keep centered common up-to-10 s crops,
both encoders frozen/eval, encoder/backend batch one, workers 4/prefetch 2,
BF16 with FP32 sensitive operations, existing source thresholds and the shared
raw/transductive reports and 1,000-resample seed-2026 conditional bootstrap.
Recorded padding sensitivity is a limitation of the preserved original recipe;
no normalization patch or target-guided design/tuning is part of evaluation.
F3/F4 remain held; no FT4, ablations, duration controls or P2–P4 are authorized.
Launch/status and target-copy integrity evidence are local-only under
`docs/local/lacf_native_eval_20261012/`; completion requires actual registered
target scores and successful final reports, not this launch instruction.


## SSL feature gating: implementation adaptation (2026-10-18)

The owner requests the third baseline and prefers the accurate released
implementation with lower cost. After reviewing the actual Tran et al. paper
and pinned author code, use family `ssl_gating`, no RawBoost (`algo:0` in the
released YAML), and the fixed recipe in the table above. This is an adapted
baseline without the paper's waveform augmentation; no claim of matching its
published EER or lower total training cost follows. Preserve the existing
three-seed plan for this family until explicitly changed.

Retain full-utterance 16 kHz input, dynamic right-zero-padding for training,
batch-one unpadded development/test, all XLS-R parameters trainable, and its
pretrained internal SpecAugment/dropout/layerdrop settings. No waveform
normalization or padding attention mask is added, matching the released path.
Use the project's existing mono decode/resampler and SDPA attention on the
common environment; record the exact frontend configuration/software versions.
Short recordings that the native encoder cannot process must fail visibly,
not be skipped, repeated, cropped or silently assigned a different recipe.

Repair the released detached CKA and incorrect block/time reshape: concatenate
four block representations at each time position, pool their means/stds, then
penalize mean absolute biased linear CKA over the six distinct pooled-mean
block pairs. Compute it in FP32 with gradients and coefficient 1 alongside
weighted CE. Zero-variance and single-example batches have zero CKA with finite
gradients. Keep the released SiLU-based SwiGLU and block LayerNorm epsilon
1e-12. The paper's sigmoid-only equation and ambiguous diagonal summation do
not override the released gate and distinct-pair convention. These repairs are
explicit method adaptations, not numerically identical upstream training.

Replace the released validation-loader/metadata path with the fold's three
source dev splits only. Domain-uniform/natural-class sampling, no dropped
last batch, strict macro-source EER selection, source threshold calibration,
spoof-positive scores, shared P1 metrics and conditional CIs remain unchanged.
Fresh checkpoint reload and reproduced source macro EER are required before
opening a target. No target feedback was used to choose this implementation.
Only the pinned official pretrained XLS-R initializes training; never load the
released anti-spoofing detector. No training/evaluation, weight download or GPU
validation is authorized or claimed by this implementation entry. Before any
launch, obtain weights and separately authorize source-only full-batch GPU,
loading/short-audio, source-dev and reload validation. No P2–P4 native exporter,
partial-score recovery or training resume is provided for this model yet.


## SSL-gating F1 worker/launch status (owner decision, 2026-10-18)

The owner selects 16 training workers for SSL gating, retaining 4 development
workers, prefetch2, pinned memory and persistent workers. This replaces its
initial four-worker default; no measured worker-speed benefit is claimed.
Batch5, FP32, end-to-end fine-tuning, full recordings, Adam/loss/sampler and
source-only selection remain unchanged. Only F1 seed1234 was authorized, not
additional seeds/folds or target evaluation; the family seed plan is unchanged.

Source-only real-GPU preflight passed three optimizer steps and bounded
six-example checkpoint reload. Peak allocated8.04GiB/reserved8.60GiB is limited
to those samples, not a complete epoch, full dev validation or worst-case bound.
A protective 10GiB allocator budget was used while preserving active AASIST.
The subsequent fresh F1 attempt hit that budget during epoch1 and stopped before
any epoch checkpoint/completion. This is not evidence of a full-device OOM.
The owner then explicitly chose to leave F1 stopped: no queue, restart or
checkpoint resume. Preserve failure artifacts and seek a new instruction for
any future fresh launch; no automatic input/precision/batch/recipe change.


## SAM-AASIST F1 recipe (owner decision, 9 November 2026)

Implement the fourth baseline as the authors' small AASIST network with SAM,
not an SSL encoder. The owner requests fresh F1 seed1234 after source-only
feasibility checks, and explicitly chooses released RawBoost algorithm0 (off).
This supersedes the older SAM row's augmentation default: the paper mentions
RawBoost but does not specify its algorithm, whereas the pinned released YAML
turns it off. No target result informed this choice.

Pin SAM-AntiSpoofing `59c69de3ffab8025acb815875f29e93a3069747f`.
Use its pooling ratios `[0.5,0.5,0.5,0.5]`, 297866 trainable parameters and fresh
random initialization. The existing AASIST baseline keeps temporal pooling0.7;
this is a published-method comparison, not an optimizer-only ablation. No
pretrained encoder, published detector, other fold or feasibility weights
initialize the final run.

Retain batch24/accum1, FP32 (matmul TF32 off, cuDNN TF32 on), nonadaptive
SAM rho0.05 around Adam LR1e-4/wd1e-4 and per-completed-update cosine to5e-6,
maximum100epochs/patience5. Weighted CE uses bona-fide/spoof `[0.9,0.1]`.
Each batch is decoded/cropped once and reused for both passes with fresh dropout;
first-pass BatchNorm updates running statistics, second-pass momentum is zero,
then original momenta are restored. Restore unperturbed parameters before the
single Adam and scheduler update. Stop on nonfinite values or failure.

At16kHz use random64600-sample training crops, repeat short recordings, and
first64600/repeat-short batch-one source-dev scoring. Random train cropping
follows the paper/shared baseline policy rather than the released SAM loader's
first-segment behavior. Source-domain-balanced sampling retains natural classes
and all N replacement draws, including a partial final batch. Only ASV2019 LA,
ASV5 and CFAD train/dev participate in F1. Strict equal-weight source-dev macro
EER selects the checkpoint; ties retain the earlier epoch. Replace the released
external In-The-Wild validation with these source-dev sets exclusively.

Start with16train/8dev workers, prefetch2, pinned memory, persistent workers and
CPUthreads2; measure actual source throughput and GPU allocation before launch.
Save atomic unperturbed best/last checkpoints, Adam moments/scheduler/SAM recipe,
15minute/end-training-phase snapshots and epoch history. Snapshots are not exact
resume or completion. Completion additionally requires a fresh selected-model
reload, identical full source-dev scores, exports and source calibration.

At this 9 November decision, only F1 seed1234 was authorized. The documented SAM family seed plan
1234/2345/3456 remains unchanged; other seeds/folds are not queued. No target
or external evaluation, automatic retry/resume, precision/batch fallback or
publication is authorized. Operational validation and live status belong in the
local handoff; CPU tests alone are not real-data/GPU validation.

### SAM F2 training and F1 native evaluation (owner, 14 November 2026)

The owner now authorizes fresh F2 seed1234 training and completed F1 seed1234
native P1 evaluation on SSH1. This supersedes the earlier fold/target launch
hold for these two jobs only. F2 fits ASV2019, ASV5 and SpeechFake train/dev;
CFAD target access is not authorized. Retain all297866 randomly initialized
trainables, batch24/accum1, FP32, RawBoost off and the full preceding SAM recipe.
Never initialize from F1, another model or feasibility weights. No resume/retry.

Source-only loader checks compare16/2,24/4,32/4 workers/prefetch. Use24train/
8dev workers, prefetch4, CPUthreads2, existing pinned/persistent loading and
nonblocking transfers. No throughput improvement was resolved in the bounded
benchmark; GPU compute dominates. Owner clarified to preserve batch size and
configure no GPU memory limit, superseding the intermediate25GiB suggestion.

F1 evaluation uses selected checkpoint14 only after completion/checkpoint/config
identity, runtime hashes and canonical membership checks. Reuse full source-dev
exports already verified by a fresh selected-model reload at training completion;
verify their SHA, checkpoint-stored scores and exact source calibration again,
plus bounded fresh-source bit-exact parity before SpeechFake test access.
Preserve first64600/repeat-short batch-one FP32, matmul TF32 off/cuDNN TF32 on,
8workers/prefetch4/CPUthreads2 and the common raw/separately labelled transductive
P1 metrics at source-calibrated1/5/10% APCER, with1000 conditional bootstrap
resamples/seed2026. Intervals do not measure seed variability. Bind target CSV,
manifest, source validation and metrics in an evaluation completion record.
Refuse earlier evaluation artifacts; stop on failure without crop/skip/fallback,
automatic retry, target-guided changes or other fold/seed launches. Verify
concurrent GPU headroom and preserve all other-host jobs and source guards.

## TF2 cached frozen-CLAP preparation only (7 November 2026)

The owner requests keeping this comparison ready, without launching it.
The isolated experiments/tf2_frozen_clap implementation retains full F1 source
train/dev, seed1234 as the proposed single-run comparison, rank8/alpha16 all12
WavLM Q/V LoRA and the original TF2 fusion with detection BCE. Frozen CLAP
audio embeddings come from the exact existing fixed-view source cache, avoiding
CLAP encoding/preprocessing/model residency. No frozen WavLM features are used
while LoRA changes. Trainables5,202,657; original AdamW LR1e-4/3e-4/wd1e-4,
constantLR/effective132/BF16-FP32/max30/patience5/strict macro source EER remain.
This is preparation for an exploratory full-fold comparison, not an inner-source
selection result or an alteration of existing family seed plans. Preserve the
reference's shutdown/weights-recovery caveat. Real GPU/cache-parity/throughput/
memory/reload validation, launch authorization and future target evaluation
remain unperformed gates. Candidate physical22/workers8/cap10GiB are inherited,
not proven safe alongside both current jobs. Future outputs use the descriptive
family outputs/experiments/tf2_frozen_clap/f1/seed_1234; old folders stay intact.
The README in scripts/experiments/tf2_frozen_clap gives code/tests and gates.
## Fully frozen TF2 F1–F4 continuation (13 November 2026)

The owner requests the original frozen-encoder TF2 on all four canonical folds,
not either encoder-adaptation variant. Preserve original F1 seed1234 and train
fresh F2→F3→F4 at seed1234 to match the current MoE comparison. Original F1's
three-seed mean target EER15.26% is distinct from seed1234's16.13%; no target
performance selects a seed, recipe or checkpoint. The new family is
`outputs/experiments/token_fusion/tf2_frozen/`, with F1 linked to its unchanged
historical run. Original F1 seeds1235/1236 remain preserved outside this
single-seed continuation; do not aggregate mismatched seed sets.

Reuse the exact original `TokenFusion('TF2')` and fitting/export code: frozen
cached WavLM Base+13×768 vectors, shared768→512→512 adapter, one512-D CLAP
token, learned layer/type identities and CLS (15tokens), two width512/eight-head
pre-LN Transformer blocks/FFN1024, CLS512→64→16→1 classifier,4,907,745trainables.
Detection BCE only; no text concepts, semantic/JS losses or encoder gradients.
Sampling stays equal domain/class mass with replacement, one utterance-count
epoch and uniformly selected center/two fixed random10s views. Development
uses centered native-unpadded cached features and head batch132. Retain
batch132/accum1,AdamWLR3e-4/wd1e-4/constant,BF16-sensitiveFP32,max30/patience5,
strict equal-domain macro source-dev EER/ties earlier. Source-only calibration
and labels0=bona-fide/1=spoof remain unchanged.

The isolated sequential entry point `scripts/experiments/token_fusion/train_all_folds.py`
reuses the original F1 training functions with local per-fold bindings, preserving
their bytes and all running-job guards. Validate source-cache membership/labels/
payload hashes once; pass only the current fold's six source train/dev partitions
to fitting. Full F1 fresh score reload verifies historical reuse. Every new fold
has discarded finite-update/timing/full-source fresh reload validation, fresh
initialization, final selected-checkpoint reload and exact canonical calibration
before queue advancement. No automatic retry/resume/overwrite.

Live resource gates require array RAM plus12GiB reserve and at least5GiB GPU
headroom, followed by a4GiB allocator cap/2CPUthreads/featureworkers0. Cache
verification/loading time is separate from measured cached training time.
Preserve other jobs; do not infer GPU readiness from CPU tests. This authorizes
source training only, no target evaluation/downloads/publication. Prior target
exposure makes the comparison exploratory, not independent method selection.
## Fully frozen TF2 F2–F4 native P1 evaluation (13 November 2026)

The owner authorizes seed1234 evaluation of the completed fully frozen TF2
F2→F3→F4 checkpoints; F1's completed results stay unchanged. This supersedes
the earlier source-only hold for these three fixed runs, not other variants or
seeds. Source-selected epochs and original calibration remain frozen. No target
result changes architecture, losses, prompts, padding, precision or thresholds.

Use the existing completed main LACF-MoE frozen target caches for CFAD unseen,
ASVspoof5 eval and ASV2019 LA eval. Both branches use the same pinned frozen
encoders, centered up-to10s/native-unpadded input policy and BF16 feature
extraction as the TF2 source cache. Require original cache header identities,
canonical source IDs/labels, checkpoint/config/score/calibration hashes and a
fresh bit-exact full source-dev reload BEFORE target producer verification or
scoring. Producer completion/source proof/checkpoint/score/metrics hashes,
canonical target membership, revisions, crop metadata, precision and every
feature payload must verify. No encoders are loaded or executed and no target
feature cache is duplicated. Only current TF2 head inference is performed.

The isolated entry point is `scripts/experiments/token_fusion/evaluate_frozen.py`;
results are `outputs/experiments/token_fusion/evaluations/tf2_frozen/{fold}/1234/`
with queue records/logs under `launch/`. Keep original head batch132, scalar
spoof-logit direction, BF16-sensitiveFP32 and shared EER/AUROC plus raw and
separately transductive z-score1/5/10% APCER/BPCER/ACER. Conditional1000 class-
stratified bootstrap(seed2026) retains fixed source calibration/normalization.
Use1GiB head allocator cap with2GiB live free/2CPUthreads/source partitions
loaded one at a time. Preserve existing SSL/outputs/guards; stop on failure,
no overwrite/retry/resume/download/publication. Keep original training metrics
as `source_metrics.json`, explicitly documenting that the copied training
completion's metrics hash binds that file. These are single-seed exploratory
comparisons after previous target exposure, not independent method selection.


### SSL-last F3 native evaluation (owner, 18 November 2026)

Evaluate only the completed seed1234 F3 selected epoch7 checkpoint (source macro
EER6.1029566%). Preserve deterministic BF16/FP32/full unpadded batch-one scoring,
source-only selection/calibration and shared raw/separate transductive1/5/10%
errors,EER/AUROC,1000conditional bootstrap(seed2026). Successful final recovery
producer and all checkpoint/config/runtime/source-export identities are mandatory.
A recorded Transformers absent/null frontend attention serialization key is the
only normalized configuration difference; saved artifacts and actual attention
implementation remain unchanged. Fresh first/tail plus129.75475s SpeechFake
source parity must pass before ASVspoof5 eval. Reuse training-completion verified
source exports without another full source encoder pass.

Run scripts/ssl_gating/evaluate_last_f3.py with the recorded F3 CUBLAS and allocator
settings. Its CPU-only queue preserves SAM F3/WavLM F4, waits for11GiB free before
CUDA initialization and then requires10GiB live free with an8GiB allocator cap.
Four workers/prefetch2/CPUthreads2; no crop, precision, checkpoint or input fallback.
Append outputs/ssl_gating_last/f3/1234/ evaluation artifacts; launch/provenance in
its sibling evaluation/. Stop on failure; no automatic retry/resume/overwrite,
other training/evaluation, target-guided changes or publication.


## 19 November 2026: cached LACF-MoE FP32 precision control

Fresh F1--F4 seed1234 fits preserve the main three-expert architecture and BCE-only
recipe, changing trainable-model computation, checkpoint selection and source
scoring to FP32 with TF32 disabled. Frozen WavLM/CLAP cached features and original
prototypes are reused without re-extraction; this does not claim FP32 encoder
extraction. Historical BF16 results remain unchanged. Outputs:
`outputs/lacf_moe/fp32/<fold>/1234/`. Source-only calibration is exported after
selected-checkpoint full-source reload verification. No target evaluation is
automatically authorized by this training request. This is an exploratory
precision control after prior target exposure, not an independent confirmatory
method selection. Other hyperparameters/seed/views/sampling remain unchanged.


## 19 November 2026: FP32 existing-ablation queue

After successful verified main FP32 F1--F4 completion, run the existing fifteen
A1--A6/B1--B6/C1--C3 controls on all four full source folds, seed1234 (60fresh
fits). Reuse the main FP32 results as A0/C0. Same architecture/objective and
recipe per original control, with all trainable computation/source scoring in
FP32, autocast/TF32 disabled. Cache/extraction unchanged. Store separately under
`outputs/experiments/lacf_moe_ablations/fp32/`. This full-fold single-seed queue
is not the proposed three-seed inner-source replication and does not implement
a CLAP repair or random-anchor experiment. No target evaluation is queued.
Parent success/identity gates precede GPU/cache access; stop on failure without
retries, changing active jobs or replacing historical artifacts.


## 20 November 2026: main FP32 MoE native evaluation

Owner authorizes parallel evaluation of the four completed main FP32 MoE
seed1234 folds. Reuse existing canonical frozen target caches without encoder
execution or re-extraction. Fresh full-source selected-checkpoint FP32 score
parity and unchanged FP32 calibration precede each target. Export actual FP32
scores and shared EER/AUROC plus raw/separate transductive1/5/10 operating errors,
1000conditional bootstrap/seed2026. Preserve historical results under separate
`outputs/lacf_moe/fp32/evaluations/` outputs. Extraction precision is unchanged;
this is single-seed exploratory comparison after prior target exposure, with no
target-guided changes. No automatic ablation, external or SSL/SOTA evaluation.


## 20 November 2026: full-fold CLAP embedding path and matched control

Owner requests eight sequential full-source fits, F1--F4 seed1234, with cached
features and existing FP32 MoE baseline. Keep 35 original relation features;
add a 64-D LN512/Linear512,64/GELU projection of normalized CLAP audio, or of
normalized adapted WavLM as the matched-capacity control. Concatenate to99D
and use99->64->16->1. Both1005418trainables/BCEonly; both encoders frozen and
never loaded. Original concepts, expert groups, views, sampling, batch132,
AdamW3e-4/wd1e-4/constant/max30/patience5 stay fixed. FP32 trainable computation,
selection and source scoring, TF32 disabled; extraction cache unchanged.

These are full-fold fits on all three source datasets, not inner rotations.
Source macro EER selects; fresh full-source reload/export/calibration gates
completion. Existing main FP32 reference is reused without learned-weight
initialization. Same prototype/adapter/expert/router/head-tail initialization
and identical new path/head weights across the two arms within seed.
Outputs under outputs/experiments/lacf_moe_embedding_paths/fp32/. All current
jobs/guards and historical results remain intact. No target evaluation is
automatically queued; no target labels select checkpoints or calibration.
This is exploratory architecture testing after prior target exposure.


## FP32 ablation and embedding-path evaluations authorized (20 November 2026)

Owner now explicitly queues native P1 evaluation of all 60 FP32 A1--A6,
B1--B6, C1--C3 full-fold controls and all eight new embedding-path fits,
F1--F4 seed1234. This supersedes their earlier evaluation holds only. One
shared sequential worker starts verified completed cases as GPU/RAM allows,
alternating families when both have ready cases. Entrypoint
scripts/experiments/lacf_moe_ablations/evaluate_fp32.py. Preserve all trainers,
guarded sources, historical outputs and the owner-stopped SSL F3 evaluation.

Require immutable producer launch/entry hashes, live or successful producer,
strict model/objective/config/checkpoint/source cache identity, exact frozen
FP32 calibration and fresh full-source score bit-exact parity before each
target. Reuse canonical original cached target features, no encoders or new
extraction. All scoring heads actually FP32; TF32 disabled. Report EER/AUROC,
raw and separate transductive z-score APCER/BPCER/ACER at source1%,5%,10%,
1000 conditional bootstrap/seed2026. No target-guided changes or fitting.

Two CPU threads/zero feature workers/1GiB GPU tensor cap/>=2GiB free. Retain
only current fold source-dev partitions; stream targets. Require allocation
plus8GiB host-RAM reserve; release retained partitions under memory pressure
or while waiting for producers. Shared launch/progress at
outputs/experiments/lacf_moe_fp32_evaluations/launch/. Results append under each
training family's fp32/evaluations/<variant-folder>/<fold>/1234/; preserve old
results. Stop on verification/resource failure, no automatic retry/resume/
overwrite, external access, other SSL/SOTA evaluation, commit or push.

## BF16 MoE embedding-path comparison authorized (20 November 2026)

Owner requests the direct CLAP embedding path and matched WavLM embedding path
with the historical BF16 scoring recipe. Run both fresh F1--F4 seed1234 fits
and fixed-checkpoint native evaluations sequentially: eight fits/evaluations.
Match historical BF16 training, source selection/scoring, calibration and target
scoring; sensitive operations FP32 and actual final logits BF16 before export.
Do not cast the completed FP32 scores or initialize from learned checkpoints.
Same architectures/1005418params/35+64->99/head99->64->16->1, BCE only, original
3+5concepts, caches/views/sampling/batch132/AdamW3e-4/wd1e-4/constant/max30/
patience5. Both frozen audio encoders remain; neither executes. Reuse historical
main MoE as the reference, preserve all FP32 and historical results.

New model_bf16.py and train_bf16.py under existing experiments embedding-path
folders reuse guarded BF16 fit/evaluation functions via process-local registry
bindings. Fresh source-only GPU update/full-source reload proof is discarded
before final fitting; strict selected-checkpoint full-source parity/export/exact
calibration/completion before target access. Original verified native target
caches/IDs/crops/hashes remain mandatory. Report EER/AUROC/raw and separate
transductive z-score APCER/BPCER/ACER at1/5/10%,1000conditional bootstrap seed2026.

Outputs outputs/experiments/lacf_moe_embedding_paths/bf16/<variant>/<fold>/1234/;
evaluations in bf16/evaluations/<variant>/<fold>/1234/. One sequential worker,
current-fold source bank/shared partitions reused, CPU2/workers0/1GiB GPUtensor
cap/>=2GiBfree and allocation+10GiB RAMreserve. Preserve SAMF3/WavLMF4/source
guards and stopped SSLF3evaluation hold. No new seeds, other variants, retry/
resume/overwrite, encoder extraction, external access, target tuning, commit orpush.
Owner's three-seed question is informational, not authorization to add seeds.

## Full-fold three/four-expert MoE three-seed replication authorized (20 November 2026)

Owner requests both MoE architectures across all four full source folds and
seeds1234/1235/1236, running alongside current tasks. Reuse all eight completed
historical BF16 seed1234 training/evaluation cases after hash/config/source
calibration verification; do not retrain/rescore them. Add exactly16 fresh
fits/native evaluations:2architectures x4folds xseeds1235/1236. This supersedes
prior single-seed-only holds for these two models only, not their ablations.

Use original3expert967338params/groupsR0--3,R4--7,R8--12 and original4expert
1068779params/groupsR0--3,R4--6,R7--9,R10--12. Same original3+5concepts/35-D
relations/BCEonly/batch132/accum1/AdamW3e-4/wd1e-4/constant/max30/patience5/
source-macroEERselection. Historical BF16 autocast/sensitiveFP32; actual final
BF16 logits asserted before float32 export; TF32 disabled. Training seed must
reach initialization/dropout/sampler/logical-view choice/configs/manifests.
Physical cached crops remain seed1234 and identical across seeds. Fresh official
trainable initialization each case; no learned checkpoint initialization.

New isolated scripts/experiments/lacf_moe_multiseed/train.py handles actualseed
explicitly; do not rebind a hard-coded1234 loop or relabel checkpoints. Reuse
shared training/metric/cache functions and original model classes. One new
worker runs16fits/evaluations sequentially, alongside the preserved BF16embedding,
SAMF3 andWavLMF4 jobs. Only currentfold source partitions retained/shared within
worker, CPU2/workers0/1GiB tensorcap/>=2GiBGPUfree/allocation+10GiBRAMreserve.
Discard boundedsource-only GPUupdates/serializedfull-source reload preflight
before final fitting. Freshselected full-source bitexact reload/export/exact
calibration/completion and a fresh source gate precede verified cachedtargets.
No encoder extraction/execution. Keep original target IDs/crops/revisions/hash
validators and raw/separate transductivez1/5/10/bootstrap1000seed2026 metrics.

New seedfolders append outputs/lacf_moe/<fold>/<seed>/ and its evaluations/;
fourexpert folders append outputs/experiments/layer_fusion/lacf_layer_moe4/
<fold>/<seed>/ and outputs/experiments/layer_fusion/evaluations/lacf_layer_moe4/.
Launch/progress and future summary under outputs/experiments/lacf_moe_multiseed/.
Summarize all3seeds per fold, mean/sampleSD(ddof1); equal-fold means perseed
before across-seed summaries. No target pooling, best-seed selection, architecture
or target-guided tuning, external data, retries/resume/overwrites, other seeds/
models, SSLF3evaluation restart, commit orpush. Three/fourexpert comparisons
still differ in layer-group boundaries and parameter capacity.


## Four-second frozen source feature bank (owner authorization,20November2026)

One fixed random physical crop up to4s per training recording; centered up
to4s development. Cropseed1234 keyed bycanonicalrecordID; one physical/logical
view, no three-slot aliases. WavLM Base+13masked-mean representations(13x768)
and CLAP unfused raw projected embedding(512) from the exact same interval.
Original preprocessing/FP32normalizations/BF16encoders/FP32featurestorage;
CLAP repeatpads internally to10s. Pinned official revisions match existing10s
sourcecache. No fine-tuned encoder initialization or target/external access.
Eight source partitions stored once at outputs/frozen_features/4s/; canonical
source counts/labels match existing10s bank. Separate schema/loader prevents
accidental4s/10s or1view/3view mixing. Current1.243402million source records
need52.203GBpayload, budget55GB. Preserve original10s bank/results.

Validate CPU synthetic crop/row/fold/model contracts; real-source native
scorer parity, source-only batch8/16operational timing and measured batch1
numerical drift, repeat/serialization beforeextraction. No per-target tuning.
This produces a new fixed bank, not proof that4s improves performance.
Prepared frozen WavLM-WA(Base+) and existing3expertMoE trainers can consume
the bank; no final fit or automatic target evaluation is launched by caching.
Baseline has1551trainables and changesencoder/input/execution from original
WavLM-Base/fullFT/full-recording-eval baseline; disclose separately.


## Conditional SAM-AASIST F4 launch (owner, 18 November 2026)

Queue fresh F4 seed1234 on SSH1 only if F2 early-stops and finishes successful
selected-checkpoint full-source reload/export/calibration and producer exit0.
Wait for that process to release the GPU; do not stop F2 or infer completion from
patience, a snapshot or a completed training phase. F2 failure or a non-early-stop
termination does not authorize F4. No target evaluation is queued.

Retain original SAM-AASIST297866-parameter/pooling0.5/batch24/FP32, two-pass
nonadaptiveSAMrho0.05/Adam1e-4/wd1e-4/per-updatecosine5e-6/max100/patience5,
CE[0.9,0.1],RawBoostoff,random64600training/first64600development/repeatshort,
domain-balanced natural classes and strict source macroEER/ties earlier. F4
uses ASV5/CFAD/SpeechFake source train/dev only, existing local audio cache,
24train/8devworkers,prefetch4,CPUthreads2 and no allocator cap. Wait for24GiB
live free GPU memory; source readiness and discarded F4 finite-update/fresh
reload checks precede fresh final random initialization. Never initialize from
another fold or disposable probe. Require final selected full-source exact
reload/export/calibration/completion, as in earlier SAM folds. Other family
seeds remain unscheduled; no automatic retry/resume/overwrite or publication.
Operational queue/evidence: outputs/sam_aasist/f4/launch/. Read the local handoff
for actual waiting/launch status; authorization/preparation is not completed
GPU validation or training.


## SAM-AASIST F2 native evaluation authorized (18 November 2026)

Owner requests native P1 evaluation of completed SAM-AASIST F2 seed1234 on
SSH1. This supersedes the earlier CFAD target hold for this fixed checkpoint
only. Use selected epoch5 after verified producer exit0, checkpoint/config/
completion/runtime identities, canonical source score hashes and exact trained
calibration. Reuse the source exports already verified by full selected-model
reload; freshly reproduce bounded first/middle/tail source scores bit-exact
before opening CFAD clean unseen test. Preserve pooling0.5/FP32, first64600
samples after16kHz resampling/repeat-short, batch1, matmul TF32off/cuDNN TF32on,
8workers/prefetch4/CPUthreads2 and no configured GPU memory ceiling. Check live
headroom and retain running SAM F4 and every guarded source byte.

Use existing scripts/sam_aasist/evaluate.py and local audio cache. Retain all
shared EER/AUROC and raw/separately labelled transductive z-score APCER/BPCER/
ACER at source1%,5%,10% APCER,1000conditional bootstraps/seed2026. Preserve
training/source records; append hash-bound manifest/source-validation/target/
metrics/evaluation-completion only after gates. Launch evidence under
outputs/sam_aasist/f2/evaluation/. Stop on failure without crop/skip/fallback,
automatic retry/resume/overwrite, changes to F4, other fold/seed/model launches,
external evaluation, target-guided tuning, commit or push.


## Frozen LHCC / NSF-PINN detector adaptations (owner decision,20–21 November 2026)

Owner requests implementation/preparation only, pretrained encoders frozen and
only detector modules trainable, with minimal training cost and a fair LACF-MoE
comparison. Owner explicitly accepts paper-informed adaptations with recorded
assumptions rather than holding all unreported settings for author code. This
supersedes the earlier LHCC implementation hold for this labelled variant;
it does not establish the authors' intended encoder-training scope or authorize
training, GPU probes, target evaluation, publication or a full-reproduction claim.

| Family | Frozen official encoder | Trainable detector | Native train / dev-test | Fixed starting recipe |
| --- | --- | --- | --- | --- |
| lhcc_frozen_v1 | XLS-R300M, revision1a640f32ac3e39899438a2931f9924c02f080a54 | AFM + DCM + classifier,40,631,827params | first64600 / first64600; repeat short,16kHz | Adam1e-6/wd1e-4, batch8, constantLR, max10/patience2, weightedBCE BF/spoof0.9/0.1 |
| nsf_pinn_frozen_v1 | WavLM Base+, revision4c66d4806a428f2e922ccfa1a962776e232d487b | SSL projection + temporal/source/filter/reconstruction + classifier,1,379,714params | random64000 / centered64000; zero-pad short,16kHz | SAMrho0.05+AdamW3e-4/wd1e-4, batch32, cosine-to-zero, max100/patience7, CE + three physics terms |

NSF-PINN's final published recipe trains six WavLM blocks; fully freezing is
an explicit adaptation. Retain genuine two-pass SAM on ALL detector parameters,
but reuse one detached frozen-encoder forward per batch. Do not replace physics
trajectories with pooled features or omit SAM for speed. Both encoders execute
eval/no-grad in FP32; frozen dropout/layerdrop/SpecAugment stay off. No extra
waveform normalization. RawBoost, SpecAugment and Mixup are off in these
labelled variants, disclosed augmentation differences from the papers.

All architectural/recipe assumptions are fixed visibly in
[scripts/lhcc/README.md](../scripts/lhcc/README.md) and
[scripts/nsf_pinn/README.md](../scripts/nsf_pinn/README.md), which are hashed by
the trainers. LHCC follows the figure's pooled/flattened two-logit backend;
projection bridge, Res2Net kernels/scale, attention heads/FFN/SE widths and
numeric class weights are study choices. Do not attribute these to author code
or certify the paper's40.3M rounded backend count. NSF-PINN hidden widths,
physics coefficients0.1/0.1/0.1, max100 and zero cosine floor are explicit study
choices, not reported settings. Use Eq.27 squared cosine/Eq.30 all-physics
warmup over two epochs, Algorithm2 mean reductions/clamp10, and two-logit CE;
retain conflicting algorithm/prose details in paper notes. No target-based
loss-weight, architecture, crop, augmentation or precision selection.

Use unchanged canonical folds and source train/dev partitions, strict unweighted
macro source-dev EER/ties earlier, native batch-one source development and frozen
source calibration. Equal-domain/natural-class replacement sampling is shared
with standard baselines; LACF-MoE's class balancing and fixed10s cached views
remain explicit differences. Equal batches/parameter counts do not define
fairness. Report actual trainables, frozen scope, augmentation, duration,
precision, measured runtime/VRAM and source-only decisions. Native results and
matched-duration controls remain separate; neither target evaluation nor matched
controls is implemented/run by this training-only addition. Shared future P1
EER/AUROC/raw/separate-transductive1/5/10% error rates/conditional-bootstrap
contracts remain unchanged. Earlier target exposure makes this an exploratory
comparison, not an independent confirmation or target-guided recipe choice.

One fold/seed per invocation, default1234; preserve existing default seed plan
1234/2345/3456 for these new SOTA families, without launching/queueing any.
Local-only official weights and canonical membership/existence precede a
DISCARDED source full-batch finite update/first-tail independent detector reload.
Fresh detector and sampler/crop RNG follow. The encoder is immutable and reused;
check its disk identity and no-gradient invariant. Final success requires full
selected-detector source score bit-exact reload, canonical CSVs, exact exported
calibration and hash-bound source-validation/completion records. Detector-only
checkpoints carry pinned encoder identity; snapshots are not exact resume or
completion. Existing output directories are refused. No retry/resume/overwrite,
target reader, automatic experiment queue, model download or publication.

Implementation checks use synthetic offline CPU data with CUDA hidden. Real
source/GPU feasibility, optimal loading/batch/precision, runtime/VRAM and any
fits remain pending. Current16train/4devworkers/prefetch2/pinned/persistent
loading/CPUthreads2 are preparation defaults, not measured optimum. Do not
infer shared-GPU readiness from a successful CPU test or the NSF paper's4060
claim. No active runtime sources were edited by this addition.


## Two/four-expert four-second cached evaluation authorized (23 November 2026)

Owner requests evaluation of both completed expert-count variants on F1–F4,
seed1234, using saved features. Reuse the shared centered up-to4s WavLM Base+/
CLAP target bank from the completed three-expert comparison. Raw full-audio
cache and full-recording WavLM-only features are distinct; no encoder executes.
Successful producers, runtime/artifact hashes, canonical source membership,
strict checkpoint/model/recipe identity, exact frozen calibration and fresh
full-source bit-exact scores gate each target. Stream existing target shards
with canonical IDs/labels/crops, revisions and payload hashes verified.

Keep actual BF16 logits/sensitive FP32, headbatch132, selected checkpoints and
source thresholds; EER/AUROC/raw and separate transductive z-score1/5/10%
APCER/BPCER/ACER,1000conditional bootstraps/seed2026. Single trainingseed;
intervals do not measure seed variability. Expert groups/capacities also differ.
One sequential F1two/F1four through F4two/F4four queue, CPU2/featureworkers0,
1GiB allocatorcap after2GiB free; current-fold source-dev only, additional
allocation plus12GiB hostreserve. Preserve SAM/other jobs and guarded sources.
Stop on failure; no automatic retry/resume/overwrite, external sets, fitting,
target-guided changes, other seeds or publication. Results append under each
`outputs/lacf_moe/4s/{two_experts,four_experts}/evaluations_center4s/<fold>/1234/`;
launch records at `outputs/lacf_moe/4s/expert_counts_evaluation_launch/`.


## SAM-AASIST F4 owner-selected training stop (25 November 2026)

The owner ends F4 seed1234 during epoch14 and requests evaluation of the existing
source-selected best checkpoint, epoch13 (macro source-dev EER4.33994518%).
Preserve best/last/config/history and the incomplete epoch14 recovery snapshot.
This is an owner-requested compute stop after13 completed epochs; patience was
0/5, so do not describe it as patience exhaustion or100 completed epochs. The
original planned recipe remains in config; append the actual stopping reason
to finalization provenance. No further fitting, checkpoint reselection or resume.

A fresh full selected-checkpoint source-dev reload must match saved score vectors
bit-exactly before canonical source export and calibration completion. Then use
the existing native P1 evaluator for ASV2019 LA eval, first64600 samples/repeat
short/batch1/FP32, original TF32 settings,8workers/prefetch4/CPU2 and no allocator
cap. Retain EER/AUROC, raw and separately labelled transductive z-score errors at
source1/5/10% APCER and1000 conditional bootstraps(seed2026). Stop on failure;
no automatic retry, overwrite, other models/folds/seeds, tuning or publication.
