# Native target evaluation of the cached adapter comparison

Owner-authorized30November2026:both variants ×4fullfolds ×3seeds =24evaluations.
Training still uses all three source domains. Each fixed checkpoint uses its own
source-only selection/calibration; target results never select a checkpoint.

Run `python -m scripts.experiments.clap_adapter.evaluate --fold f1` (or f2/f3/f4).
Launch preparations/guards are required before this command. Four independent
fold queues reuse their source-development bank across six evaluations each.
Current pending training fits are awaited, never partially evaluated or retrained.

Mandatory gates:published producer completion; original model/recipe/prototypes,
source/cache/checkpoint identities; canonical source exports; exact calibration;
fresh ALL-source GPU scores reproduced bit-for-bit before target access. Existing
producer-bound centered10s target features are verified with shared readers.
No encoder execution, new caches, precision changes or overwritten artifacts.

Outputs:`outputs/experiments/clap_adapter/evaluations/<variant>/<fold>/<seed>/`.
Per-fold logs/progress/guards/exit:`evaluations/launch/<fold>/`.
Report native raw/separate unlabeled z-score APCER/BPCER/ACER at source1/5/10%,
EER/AUROC and1,000conditional recording-bootstrap intervals (seed2026). These
remain exploratory comparisons after historical target exposure; normalization
is transductive, single-model intervals do not represent training-seed variability.
Keep all three seed results; do not select a favorable target seed or operating point.

CPU tests cover actual synthetic fits, selected-source reload, target score/CI
export and changed-source refusal for both variants and all three seeds, plus
producer-failure/tamper and invalid-identity gates. Real GPU source parity is
required independently for every evaluation and stops the fold queue on failure.
