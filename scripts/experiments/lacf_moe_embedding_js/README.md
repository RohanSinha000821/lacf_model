# Embedding-only classifier inputs with BCE + JS

Owner authorization,18December2026: three conditions x full F1--F4,seed1234,
12 fresh source fits followed by12 fixed native target evaluations. This is a
new isolated study; preserve completed BCE-only A1/A2/B1, embedding-path controls,
B7/B8, full-relation C2 and JS-supervised R1--R4. No reference retraining.

| ID | Classifier input | Dimension | Trainable parameters |
|---|---|---:|---:|
| E1 | Normalized adapted WavLM embedding | 512 | 998,820 |
| E2 | Normalized CLAP embedding | 512 | 998,820 |
| E3 | Concatenation of both embeddings | 1024 | 1,032,612 |

All three retain BOTH branches, original WavLM three-layer-expert MoE/router,
adapter, frozen CLAP audio and fixed text prototypes. Compute pW/pC solely for
`detection BCE + 0.10 mean bona-fide JS(pW,pC)`; semantic loss is disabled. No
anchor probabilities, JS feature, entropies, differences or products feed the
classifier. No relation-feature block is executed. New classifier input layers
use isolated RNG; original adapter/experts/router/head tail match fresh C2.
Only fixed original text buffers are read from a hash-bound source checkpoint;
no trained historical model initializes any learned weights.

These are **classifier-input ablations with anchor regularization**, not strictly
single-branch or anchor-free systems. In E2, CLAP is frozen: detection BCE trains
the classifier, whereas JS trains only the auxiliary WavLM path. JS does not
directly update the E2 classifier or frozen CLAP encoder. Its WavLM parameters
remain included in the inventory and checkpoints. Auxiliary-path dropout also
means E2 is not claimed numerically identical to historical BCE-only A1.

Reuse original verified10s center+two fixed training views/centerdev features;
short views may alias. Batch132/accum1/domain-class replacement/recording count
per epoch/AdamW3e-4/wd1e-4/constant/max30/patience5/source macroEER/ties earlier,
BF16 final logits/sensitiveFP32. No encoders/extraction/downloads/new caches.
No target results choose architecture, prompts, recipe or thresholds. Single
seed, prior target exposure and classifier-capacity differences are disclosed.

SSH1 training workers a(F1->F2),b(F3->F4), E1->E2->E3 per fold. Serialize cache
allocation, retain only current source train/dev, require arrays+4GiB allowance
+12GiB host reserve. CPU2/zero feature workers/1GiB tensorcap/2GiB operational
GPU allowance perworker+2GiB shared; unknown compute jobs wait. Before every fit:
discarded8warmup+16measured actual-source finite updates and full source-dev
serialized reload bitexact, then fresh initialization. Before publication:
selected ALL-source score reload bitexact/canonical exports/exact calibration.

CPU-only local handoff waiter binds the original source producer PID/startticks,
waits for successful controller/group/logger exits and all12 published fits,
copies only missing/identical study outputs toSSH2 and verifiesSHA256. It then
prepares/launches12 evaluations, four fold workers with three conditions serially.
Every target requires successful original producer/checkpoint/config/loss/recipe/
prototype/cache/calibration identities and fresh ALL-source GPU scores bitexact.
Reuse existing target-bank producer/crop/revision/canonical/payload checks; no
cache/audio transfer. Keep raw and separately labelled transductive z1/5/10
APCER/BPCER/ACER/EER/AUROC,1000conditional class-stratified bootstrapseed2026,
fixed model/source calibration/normalization within resamples. Runtime and RAM
reserves remain mandatory. Failures stop without automatic retry/resume/overwrite,
precision/input fallback, new seeds, Git commit or push.

Source outputs: `outputs/experiments/lacf_moe_embedding_js/<ID_name>/<fold>/1234/`.
Training proofs/logs/status: `launch/a/<fold>/`, `launch/b/<fold>/`.
Separate target outputs: `evaluations/<ID_name>/<fold>/1234/`; evaluation logs and
source proofs: `evaluations/launch/`. Matching src/scripts/tests experiment
folders remain separate. Shared fitting/scoring/metric functions are unchanged.

```bash
source activate.sh
PYTHONPATH="$PWD/src:$PWD" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python -B -m scripts.experiments.lacf_moe_embedding_js.train prepare
tmux new-session -d -s lacf-embedding-js \
'bash scripts/experiments/lacf_moe_embedding_js/run.sh train'
```

The local queued handoff launches `lacf-embedding-js-eval` onSSH2 after training
succeeds; do not duplicate it. CPU tests are distinct from real-data GPU gates.
