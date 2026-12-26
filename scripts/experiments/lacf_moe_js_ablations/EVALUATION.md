# Fixed JS relation-feature target evaluation

Owner authorization, 18 December 2026: evaluate all 16 completed R1--R4,
F1--F4, seed1234 fits. R0 is the historical C2 reference, not an additional fit.
No fitting, threshold/prompt/model/recipe selection, encoder execution or feature
extraction is performed. Existing training/source/target results stay unchanged.

Run on SSH2, where the verified centered common up-to10s dual-encoder target
banks already exist. Copy only missing completed SSH1 F2/F4 study outputs and
their original producer/preflight records; retain identical existing files and
stop on conflicts. Do not copy large caches or change any guarded trainer file.

Each fold worker retains only its three source-dev feature partitions. Four
variants run sequentially per fold; four folds can run concurrently. Serialized
cache allocation requires source arrays +4GiB allowance +12GiB available host
RAM. Unknown GPU compute jobs wait; each known worker reserves2GiB operational
GPU allowance, has1GiB tensor cap/2CPUthreads and retains2GiB shared margin.
Zero audio workers; cached head batches132, original BF16 final scores and
sensitive FP32 operations. All original eight concepts and learned parameters
are frozen exactly as source-selected, including bona-fide JS supervision.

Before each target: verify successful original fold/group producers and
worker-published completion; checkpoint/config/source exports/canonical labels,
independently reproduced source calibration, full original recipe and prototype
bytes; original source-cache and runtime identities; fresh ALL-source-dev GPU
scores bit-exact. Existing target producers, source-cache/encoder revisions,
center crops, canonical membership and every payload hash are then verified by
the existing target-bank readers. No crop/skip/precision fallback is allowed.

Results: `outputs/experiments/lacf_moe_js_ablations/evaluations/<variant_name>/<fold>/1234/`.
Launch/provenance/logs/progress/source proofs: sibling `evaluations/launch/`.
Training files are copied into the separate evaluation directory, never edited.
Shared metrics retain EER/AUROC and raw plus separately labelled transductive
z-score APCER/BPCER/ACER at source-calibrated1/5/10% APCER. Use1000 conditional
class-stratified target bootstrap resamples, seed2026; source calibration and
normalization statistics are fixed within resamples. No training/seed uncertainty
is claimed. Prior target exposure and single-seed exploratory status remain.

After CUDA-hidden offline CPU checks, prepare on the actual host:

```bash
source activate.sh
PYTHONPATH="$PWD/src:$PWD" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python -B -m scripts.experiments.lacf_moe_js_ablations.evaluate prepare
tmux new-session -d -s lacf-moe-js-eval \
'bash scripts/experiments/lacf_moe_js_ablations/evaluate_run.sh'
```

Stop on guard/hash/parity/producer/OOM/export failure and preserve evidence.
No automatic retry/resume/overwrite, extra seed/external set, cache generation,
Git commit or push is authorized by this evaluation.
