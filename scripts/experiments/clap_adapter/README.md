# Cached CLAP adapter and score-transfer experiments

All implementation and outputs are isolated under `experiments/clap_adapter`.
Production models, encoders, existing checkpoints and score exports are unchanged.

## Representation comparison

1. **CLAP adapter**: cached CLAP projected embedding (512) -> L2 -> residual
   LN(512), Linear(512,128), GELU, Linear(128,512) -> L2 -> original 8 concept
   probabilities. The final adapter linear is zero-initialized, preserving the
   original CLAP path exactly at initialization. This adapts the representation
   before the 8-dimensional anchor bottleneck; it is not another concatenation.
2. **Matched WavLM adapter**: identical additional adapter, initialized identically,
   fed the existing WavLM 512-dimensional embedding instead of CLAP audio.
   This tests whether CLAP adds information beyond an equal-size WavLM-only
   detector. Branch dependence also changes, so it is not a pure capacity test.

Both have 1,100,074 trainable parameters. Keep the original three WavLM experts,
3 bona-fide + 5 spoof text concepts, temperature 0.07, 35 relation features,
classifier, detection BCE only, BF16 final scores / FP32 sensitive operations,
batch 132, AdamW LR 0.0003 / weight decay 0.0001, constant scheduler,
30 epochs / patience 5, and equal domain/class sampling with replacement.

Use the verified common up-to-10s cache: centered + two fixed random training
views, centered development. Short recordings can have identical physical views.
No encoder execution, extraction, downloads or additional crops. Train fresh on
all three source domains of each F1--F4 fold, seeds 1234/1235/1236: **24 fits**.
These are exploratory full-source fits, not inner-training leave-one-source-out
selection. No new-model target inference is authorized by this training queue.
Detection-only adaptation does not establish that the eight probabilities retain
their literal text meanings. A gain would support this representation path, not
by itself prove the language-anchor hypothesis.

Outputs: `outputs/experiments/clap_adapter/<variant>/<fold>/<seed>/`.
Two workers reuse each fold's CPU bank across its six fits:

```bash
PYTHONPATH=src:. python -m scripts.experiments.clap_adapter.train --worker a
PYTHONPATH=src:. python -m scripts.experiments.clap_adapter.train --worker b
```

Worker a: F1 -> F2. Worker b: F3 -> F4. Pinned cached batches / asynchronous
copies / zero audio workers / CPU threads 2 / 1 GiB tensor cap per worker.
Existing NSF jobs retain their unused 7 GiB peak reservations. CPU banks can
reach ~121 GiB together, so two workers avoid duplicating more large banks.
Selected-source finite-update and fresh reload gates precede each final fit;
final checkpoint must reproduce every source-dev score exactly. No automatic
retry, overwrite, resume, precision fallback or target evaluation.

## Saved-score comparison

Four predeclared methods: raw, mean/std z-score, median/IQR, empirical-percentile
midrank. Normalize each domain separately using all its scores without labels.
Pool source spoof scores to calibrate the same 1%, 5%, 10% APCER thresholds.
The three normalized methods use the full unlabeled target distribution and are
transductive; mixture prevalence remains a limitation. Positive monotone
transforms cannot improve EER/AUROC. A global scalar temperature would not help
these quantile transfers and is deliberately omitted.

Use only existing completed main three-expert MoE, CLAP-embedding-only and
CLAP-concept-probability-only seed1234 F1--F4 score exports,
authorized by the owner for exploratory post-hoc comparison. Verify manifests,
completion/CSV hashes, canonical membership/labels and reproduce the historical
raw/z-score metrics first. No new inference, bootstrap or overwritten reports.
Also calibrate on two source development domains and transfer to the third:
this is a **calibration-transfer diagnostic**, not unseen-domain model validation,
because the detector trained on all three source training domains.

```bash
PYTHONPATH=src:. python -m scripts.experiments.clap_adapter.score_saved
```

Outputs: `outputs/experiments/clap_adapter/scoring/` (JSON and CSV point estimates).
Do not select a winning normalization from target labels or claim independently
confirmed gains. No new confidence intervals are computed for these methods.
