# Missing BCE-only relation controls

Owner authorization,18December2026: complete just the two missing rows of the
BCE-only relation study, full F1--F4 source folds/seed1234, and queue their eight
fixed target evaluations. Existing B3/B4/B6 and JS-supervised R1--R4 stay intact.

| ID | Classifier input | Dimension | Trainable parameters |
|---|---|---:|---:|
| B7 | pW, pC, JS(pW,pC) | 17 | 966,150 |
| B8 | pW, pC, H(pW), H(pC) | 18 | 966,216 |

**Detection BCE only**: semantic/BF-JS loss flags disabled and both weights0.
JS as a classifier feature is distinct from JS as auxiliary supervision.
Both branches, original eight concepts/templates/temperature0.07, fixed text
prototype bytes, three WavLM layer experts/router, adapter and head tail remain.
Fresh seeded initialization; changed classifier inputs use isolated RNG. No
learned historical checkpoint weights initialize these fits; only the identical
fixed text buffer is read from a hash-bound historical source checkpoint.

Reuse verified common up-to10s source features: center+two fixed random training
views, centered dev; short-audio views may alias. No encoder execution, new cache,
audio transfer or downloads. Batch132/accum1/domain-class replacement/recording
count per epoch/AdamW3e-4/wd1e-4/constant/max30/patience5. Source macro EER only,
strict improvement/ties earlier. BF16 final scalar scores, sensitive FP32.

Training runs on SSH1: workers a(F1->F2),b(F3->F4), B7->B8 within each fold.
Each retains only its current six source partitions; serialized cache loading
requires new arrays+4GiB allowance+12GiB available host reserve. CPU2/zero feature
workers/1GiB tensor cap/2GiB operational GPU allowance perworker+2GiB shared.
Unknown GPU jobs wait; preserve existing jobs. Before each fresh fit: discarded
8warmup+16measured actual-source updates, BCE-only finite-loss checks and full
source-dev serialized reload parity. Before completion: selected ALL-source
bitexact reload/canonical CSV/exact calibration/hash-bound producer publication.

After successful producer exit and eight verified fits, an owner-authorized local
transfer waiter copies only missing/identical study outputs/producer records to
SSH2, verifies SHA256, prepares and launches the eight evaluations. Conflicts,
dead/reused producer or failure stop without retry. No target caches copied.
Four evaluation fold workers, B7->B8 sequentially; source-dev arrays only. Unknown
compute jobs (including the prior JS queue) wait rather than changing their jobs.
Every target requires successful producer, selected checkpoint/config/prototypes/
cache/recipe/calibration identities and fresh ALL-source GPU scores bitexact.
Reuse existing target-bank producer/crop/revision/canonical/payload verification.

Report native EER/AUROC and raw/separate transductive z-score1/5/10 APCER/BPCER/
ACER with1000 conditional class-stratified bootstrap resamples/seed2026. Keep
model/source calibration/normalization fixed within resamples. Prior target
exposure, single seed and differing head capacities are disclosed. No target
results choose model/recipe/thresholds; this is exploratory, not a new untouched
method-selection study.

Results: `outputs/experiments/lacf_moe_relation_bce/B7_anchor_pair_js/<fold>/1234/`
and `B8_anchor_pair_entropies/<fold>/1234/`; training logs/proofs at `launch/`.
Separate target results at `evaluations/<variant_name>/<fold>/1234/` with sibling
`evaluations/launch/`. The unchanged shared fitting/evaluation loops are reused
through scoped process-local registry bindings; no active runtime bytes change.

```bash
source activate.sh
PYTHONPATH="$PWD/src:$PWD" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python -B -m scripts.experiments.lacf_moe_relation_bce.train prepare
tmux new-session -d -s lacf-relation-bce \
'bash scripts/experiments/lacf_moe_relation_bce/run.sh train'
```

The transfer waiter prepares/evaluates on SSH2 after training succeeds; do not
manually duplicate it. No automatic retry/resume/overwrite/precision or input
fallback, new seeds, Git commit or push. CPU tests alone do not establish GPU
preflight or completed real-data training/evaluation.
