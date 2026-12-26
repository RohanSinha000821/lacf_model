# Manuscript A7 seed robustness

A7 is **[pW, pC, JS(pW,pC)]**,17-D, detection BCE only,966150 trainables.
It is exactly `BCERelationAblation('B7')`; retain LayerNorm17 and both branches.
The scalar-JS-only control is a different historical experiment.

Reuse four verified seed1234 source/target cases. Fit only seeds42/2026 on
F1--F4: eight new fits and eight queued fixed target evaluations.
SSH1 handles seed42, SSH2 seed2026; one cached worker/host, folds sequential.
Evaluation runs on SSH2 after both original source producers/logger exit0 and
missing-or-identical SSH1 source-output handoff with SHA256 verification.

Reuse existing10s frozen features/physical seed1234 views and original fixed
concepts/three experts/adapter/head132/AdamW3e-4/wd1e-4/constant/max30/patience5.
Seed changes fresh parameters/dropout/record-and-logical-view samplers.
No encoders, new feature caches, downloads, extra fits or checkpoint reuse.
Source macro EER selects checkpoints; calibration remains source-only.

CPU tests precede source execution. Every new fit requires discarded real-source
finite updates/full source serialized parity, then fresh training state. Final
selected ALL-source reload/export/exact calibration is mandatory. Every target
requires fresh ALL-source GPU bitexact parity before producer/cache/crop/revision/
canonical/payload checks and target scoring. Native centered10s, BF16-final and
sensitive FP32, head132; raw and separately labelled transductive z-score1/5/10,
APCER/BPCER/ACER/EER/AUROC,1000conditionalbootstrapseed2026.

Preserve bound live-audio source jobs and their52 runtime hashes, original26GiB
allocator with28GiB operational reservation, plus cached2GiB allowance/shared2GiB.
Cached allocator1GiB/CPU2/zero featureworkers; retain12GiB availableRAM and
additional source-array allocation+4GiB allowance. Unknown compute jobs wait.
No existing job resized/stopped. Failures stop without retry/resume/overwrite.

Commands after explicit preparation:

```bash
source activate.sh
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH="$PWD/src:$PWD" \
  python -m pytest -q tests/experiments/lacf_paper_a7_robustness
# Historical verification on SSH2, then copy the identical small reuse_index.json:
CUDA_VISIBLE_DEVICES='' python -B -m scripts.experiments.lacf_paper_a7_robustness.reuse
# On each host, with HOST=ssh1 or ssh2:
CUDA_VISIBLE_DEVICES='' python -B -m scripts.experiments.lacf_paper_a7_robustness.train prepare --host "$HOST"
bash scripts/experiments/lacf_paper_a7_robustness/run.sh train "$HOST"
# Separate CPU-only handoff on SSH1; separate evaluation queue/report on SSH2:
python -B -m scripts.experiments.lacf_paper_a7_robustness.handoff
bash scripts/experiments/lacf_paper_a7_robustness/run.sh evaluate ssh2
python -B -m scripts.experiments.lacf_paper_a7_robustness.report
```

Outputs stay in `outputs/experiments/lacf_paper_a7_robustness/`. Historical
metrics/code are unchanged. The final report combines these twelve correct A7
cases with36 prior LACF/A1/A4 cases. Equal-fold mean within each seed, then mean
and sample SD(ddof1) across seeds; never confuse training SD and target bootstrap.
Disclose prior target exposure, three seeds, fixed physical views and capacities.
