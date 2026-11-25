# Audio deepfake detection: LODO runs

Prepared experiment: [TF2 with frozen cached CLAP](scripts/experiments/tf2_frozen_clap/README.md)
uses live WavLM LoRA and cached CLAP features. Training/GPU validation remain
pending; planned outputs are `outputs/experiments/tf2_frozen_clap/f1/seed_1234/`.

Experiment navigation and temporary live-job compatibility paths: [experiment layout](docs/EXPERIMENTS_LAYOUT.md).

## Prepared frozen LHCC and NSF-PINN detectors

Owner-approved paper-informed adaptations keep official pretrained XLS-R300M
or WavLM **Base+** entirely frozen and train each method's detector modules.
These are not verified author-code reproductions. Architecture assumptions,
loss discrepancies and native input policies are recorded in the
[LHCC](scripts/lhcc/README.md) and [NSF-PINN](scripts/nsf_pinn/README.md) notes.
NSF-PINN retains both SAM passes and all three physics objectives, reusing one
frozen encoder forward per training batch. No new dependencies are required.

CPU-only inspection reads no pretrained weights, datasets or GPU:

```bash
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 PYTHONPATH=src:. \
  python scripts/lhcc/train.py --fold f1 --inspect
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 PYTHONPATH=src:. \
  python scripts/nsf_pinn/train.py --fold f1 --inspect
```

Code preparation does not establish real-data/GPU readiness or authorize a fit.
Native source-only trainers preserve canonical LODO selection/calibration;
target evaluators and matched-duration controls are not included in this addition.
Weights load local-only, checkpoints contain detector weights plus official
encoder identity, and existing runs are refused. No automatic fold queues or
resume. See the local handoff for weights availability on each host.

## SAM-AASIST baseline

The fourth baseline uses a fresh297866-parameter AASIST with two-pass SAM;
no pretrained encoder is required. See the [recipe and reproduction differences](docs/EXPERIMENT_PROTOCOL.md#sam-aasist-f1-recipe-owner-decision-9-november-2026).

```bash
source activate.sh
PYTHONPATH=src:. python scripts/sam_aasist/train.py --fold f1 --seed 1234 \
  --data-root /mnt/drive/audio-deepfake-cache --num-workers 16 --eval-workers 8 \
  --prefetch-factor 2 --cpu-threads 2
```

Outputs go to `outputs/sam_aasist/<fold>/<seed>`; existing run directories are refused. Batch24,
FP32, RawBoost off, source-only selection and author pooling0.5 are fixed.
Best/last checkpoints and periodic snapshots preserve unperturbed weights;
training resume is not implemented. A completion marker requires full selected
checkpoint source reload/export/calibration. Target evaluation requires a
separate owner request. See the local handoff for actual readiness/live status.

The owner subsequently authorized fresh F2 seed1234 and native F1 evaluation
(14 November). F2 uses `--fold f2 --num-workers 24 --eval-workers 8
--prefetch-factor 4 --cpu-threads 2`; pinned memory and persistent workers are
already enabled. Batch24/FP32 and the scientific recipe remain fixed; no GPU
allocator cap is configured. More workers did not measurably improve the bounded
source benchmark. Evaluate a completed, separately authorized run with:

```bash
PYTHONPATH=src:. python scripts/sam_aasist/evaluate.py --fold f1 --seed 1234 \
  --source-data-root /mnt/drive/audio-deepfake-cache \
  --target-data-root /mnt/drive/audio-deepfake-cache \
  --num-workers 8 --prefetch-factor 4 --cpu-threads 2
```

The SAM exporter checks completed source exports/calibration and fresh source
parity before target access. It uses first64600/repeat-short batch-one FP32
scoring and shared P1 metrics/conditional bootstrap intervals. Existing
evaluation artifacts are preserved and block automatic restart.

## Isolated TF2 token-fusion adaptation (2026-10-31)

Owner-authorized shutdown recovery can use `--continue-from <parent run>` to
restore the latest completed epoch's weights/optimizer into a new output folder,
retaining the selected best and patience. RNG/sampling streams restart; this is
not exact uninterrupted resume. `--recover-from <best checkpoint>` remains the
separate weights-only operation with a fresh optimizer. See the dated protocol;
neither option authorizes automatic retries or a new experiment.

Exploratory TF0–TF3 code is under `token_fusion/` in `src/` and `scripts/`.
TF2 combines thirteen pooled WavLM layer tokens and one CLAP audio token with a
CLS token and two Transformer fusion blocks. It uses detection BCE only; the
primary LACF and SOTA implementations are unchanged.

The owner approved rank-8 Q/V LoRA across all twelve WavLM blocks and a second
condition that also adapts CLAP's final audio stage and projection. See the
[dated protocol](docs/EXPERIMENT_PROTOCOL.md) and
[code guide](docs/CODE_STUDY_GUIDE.md). Implementation and bounded source-only
GPU timing are authorized; **the long adaptation queue is held until runtime
is reported and a launch is requested**. This is not the original plan's A10.

Owner authorization,24October2026: D1/D2 readout controls extend the same
`layer_fusion/` package. They compare WavLM anchor probabilities with a direct
normalized-adapter readout, using detection BCE only and no CLAP audio.
Use `--comparison readouts` for54fresh source-only fits; the default C0–C4 queue
is unchanged. See [design, controls and launch instructions](docs/LAYER_FUSION_EXPERIMENTS.md).
Primary LACF is preserved; this does not select its final architecture.

## Separate frozen layer-fusion experiments (2026-10-22)

C0–C4 are implemented separately under `src/audio_deepfake_detection/experiments/layer_fusion/`
and `scripts/experiments/layer_fusion/`, with focused synthetic tests. They retain CLAP,
anchors and the full 35-D LACF backend, using detection BCE only. The planned
source-only comparison has 135 fresh fits across F1–F3 inner rotations and
seeds1234/1235/1236. This authorizes implementation only; no new experiments
were launched by that implementation task. The later 22 October owner request
authorizes source-only preflight and the C0–C4 queue; see the local handoff for
actual launch status. See [configuration and future launch instructions](docs/LAYER_FUSION_EXPERIMENTS.md).
Primary LACF and SOTA settings are unchanged. Fine-tuning was deferred for this
C0–C4 launch; the later TF2 adaptation authorization is separate.

Current owner policy (2026-10-12): completed SOTA runs may be evaluated
independently; comparison-wide freeze is not required. Earlier confirmation
examples remain compatible, but the flags are optional. Preserve source-only
selection/calibration and prohibit target-guided tuning across all models.

The project owner's main LACF plan and all supplied supplementary plans, dataset
papers and SOTA papers are organized locally under `references/`. Start with
[references/INDEX.md](references/INDEX.md) for the document map and authority
notes. `AGENTS.md` directs future project work to these references. Full PDF/DOCX
copies are excluded from Git; back up the reference folder separately.

Project notes now live in [docs/](docs/INDEX.md): the experiment protocol,
paper findings, code study guide and historical review. `README.md` remains
at the root for GitHub/package onboarding, and `AGENTS.md` remains here for
instruction discovery. A detailed local-only `docs/PROJECT_HANDOFF.md`
records chat continuity, machine-specific status and unpublished run results;
it is ignored by Git. New chats should read it when available and verify the
live state. A fresh clone needs separate restoration of that handoff, reference
originals and experiment artifacts; it must not pretend those are included.

The fixed four-fold membership, paper-informed recipes, and four fairness
safeguards are in [docs/EXPERIMENT_PROTOCOL.md](docs/EXPERIMENT_PROTOCOL.md) (v4). On 2026-10-06 the owner approved
independent evaluation of completed WavLM batch-96 folds before the wider model
comparison is frozen. Each run still uses its source-only selected checkpoint
and thresholds; target feedback must not guide any model's tuning or design.
This is not a claim that LACF or the other methods are already frozen. Other
target-access gates remain as recorded in the protocol. SpeechFake source
train/dev caching runs separately from training.
Do not start F2–F4 until `outputs/speechfake-cache.log` ends with
`verification: PASS` and `Cache preparation complete`.

## Native P1 test-audio cache

`scripts/prepare_cache.py` remains the source train/dev copier.
`scripts/prepare_test_cache.py` adds the four native P1 held-out partitions:
ASV2019 LA eval, CFAD clean unseen test, ASV5 Track 1 eval and SpeechFake test.
It copies full original files and the required protocol/metadata into the same
relative layout under `/mnt/drive/audio-deepfake-cache`; no decoding,
resampling, cropping, feature extraction or model inference is performed.

New files are SHA-256 checked before exclusive atomic publication. Existing
files are reused only after size and SHA-256 agreement; a mismatch fails without
overwriting. A destination lock prevents duplicate cache jobs. Work is bounded
and stops before consuming the configured free-space reserve. Each completed
partition must match canonical IDs and labels exactly. The source train/dev
cache and raw files are preserved. The original train/dev copier's older
same-size reuse policy is unchanged.

From the project root after activation, a CPU-only low-priority copy is:

```bash
export PYTHONPATH=src
CUDA_VISIBLE_DEVICES='' nice -n 15 ionice -c 3 python -u scripts/prepare_test_cache.py --datasets asv2019 cfad asv5 speechfake --workers 2 --reserve-gib 20 --state-dir outputs/test_cache_20261007
```

On 2026-10-07 this job was launched in tmux `test-cache` while the acquisition
session `p2-data-download` was preserved. Inspect its `cache.log`, `status.json`,
per-file hash journals and per-partition completion records under the state
directory. **Do not evaluate a partially populated target cache.** For this
four-partition job, require `all_complete.json` and all four partition records
before choosing the cache as `--target-data-root` for a future authorized
native evaluation. Existing valid fold scores must not be rerun merely because
storage changed. These completion records establish copy/membership integrity,
not an all-file decoding check or a measured speedup. P2 external corpora are
outside this cache job; acquisition and scientific evaluation gates still apply.

SSH2 transfer update, 2026-10-10: all four native P1 partitions reached
`/mnt/drive/audio-deepfake-cache` at 06:00 (UTC+2): 1,119,318 recordings,
approximately 134 GB. Transfer evidence reports matching destination file
presence and sizes. The source cache was SHA-256 verified; full destination
content checksums were omitted by explicit owner decision, so same-size content
corruption is not detected. Local evidence is under
`docs/local/test_cache_transfer_20261010/` (ignored by Git). This transfer does
not authorize evaluation. Held-out recordings remain excluded from training,
recipe selection and tuning.

## WavLM-WA, one fold at a time

The latest WavLM batch is **96**. New runs use `outputs/wavlm_bs96/<fold>/<seed>/`
so the completed batch-64 F1 under `outputs/wavlm/f1/1234/` is preserved. It must
be retrained at batch 96 before the new family's four-fold publication summary.
Training defaults to `--batch-size 96` and an output family derived from batch;
evaluation uses `--run-name` to select the intended family.

From this project directory, activate the existing Python environment and make
the source package importable:

```bash
source activate.sh
export PYTHONPATH=src
set -o pipefail
```

Run one fold and seed, then evaluate its **completed best checkpoint** under the
owner-approved independent-run freeze or an actually completed wider freeze. The
training command reads source train/dev only; the evaluation command scores
source dev first, calibrates both transfer branches, then opens the held-out
target from the original read-only dataset root.

```bash
mkdir -p outputs/wavlm_bs96/f1/1234
python -u scripts/wavlm/train.py --fold f1 --seed 1234 --batch-size 96 --run-name wavlm_bs96 --data-root /mnt/drive/audio-deepfake-cache --num-workers 16 --eval-workers 4 --prefetch-factor 2 2>&1 | tee -a outputs/wavlm_bs96/f1/1234/training.log
# Owner-approved completed WavLM fold; no target-guided tuning:
python -u scripts/wavlm/evaluate.py --fold f1 --seed 1234 --run-name wavlm_bs96 --source-data-root /mnt/drive/audio-deepfake-cache --target-data-root /mnt/salt/datasets/audio-deepfake --confirm-run-frozen
```

The owner-authorized F4 adaptation trains only the final encoder block plus
WA/classifier (7,089,955 parameters); original F1–F3 used full fine-tuning.
The shared `wavlm_bs96` name does not imply identical adaptation scopes.
See [F4 settings and launch safeguards](scripts/wavlm/F4_LAST_BLOCK.md).

Use seed **1234 only** for WavLM across `f1`, `f2`, `f3`, `f4`, per the owner's
2026-10-05 compute-budget decision. Do not schedule WavLM seeds 2345 or 3456.
The trainer refuses to overwrite existing checkpoints. An
interrupted run lacks `training_complete.json` and cannot be evaluated as a
finished run. Earlier interrupted WavLM pilots were removed; the completed
batch-64 F1 is preserved separately. New batch-96 runs live in
`outputs/wavlm_bs96/<fold>/<seed>/`.

### P2 external tests, P3 generators and P4 robustness

Shared implementation: `scripts/evaluate_extended.py`, `evaluation_data.py`
(official test metadata) and `analysis.py` (frozen thresholds/subgroup reports).
No additional training is needed. Native inference adapters currently exist for
WavLM and AASIST; later models use the same report contract. The correct raw
root is `/mnt/salt/datasets/audio-deepfake`, not `datsets`.

**Do not execute these examples until the comparison-wide freeze is complete.**
They do not resume an interrupted fold or complete missing models' pilots.
Report-only commands use CPU and reuse verified scores, without loading a GPU
model. All rates are fractions; source thresholds stay fixed. Generator rows
share the complete bona-fide reference and parent normalization statistics.

```bash
# After P1 scoring, no extra inference for P3 or ASV5 P4:
python scripts/evaluate_extended.py --protocol p3 --dataset speechfake --run-dir outputs/wavlm_bs96/f1/1234 --confirm-protocol-frozen
python scripts/evaluate_extended.py --protocol p3 --dataset asv5 --run-dir outputs/wavlm_bs96/f3/1234 --confirm-protocol-frozen
python scripts/evaluate_extended.py --protocol p3 --dataset asv2019 --run-dir outputs/wavlm_bs96/f4/1234 --confirm-protocol-frozen
python scripts/evaluate_extended.py --protocol p4 --dataset asv5 --run-dir outputs/wavlm_bs96/f3/1234 --confirm-protocol-frozen

# Additional CFAD clean/noisy/codec test inference, ONLY with GPU availability:
python -u scripts/evaluate_extended.py --protocol p4 --dataset cfad --run-dir outputs/wavlm_bs96/f2/1234 --export-scores --model wavlm --confirm-protocol-frozen
# Secondary seen partition: add --cfad-split test_seen (kept separate).
```

For AASIST, replace the run directory with `outputs/aasist/<fold>/<seed>` and
use `--model aasist` on export commands. Keep its declared seed plan.

P2 first needs a documented **single** source-only deployment-checkpoint choice
per model/seed, before external scores. The following F1 path is an example,
**not a decision that F1 must be chosen**. Replace the reason with the actual
prespecified/source-only selection rule; do not choose a fold on target scores.
Record creation checks source scores and exits without opening external data.
If source CSVs are not yet exported, record creation can add
`--export-scores --model wavlm` to score **source dev only**.

```bash
python scripts/evaluate_extended.py --protocol p2 --dataset asv2021_df --run-dir outputs/wavlm_bs96/f1/1234 --write-selection-record outputs/wavlm_bs96/p2_selection_1234.json --selection-reason 'REPLACE with the documented source-only selection rule' --confirm-protocol-frozen

# Supply the full official DF keys, NOT the unlabeled trial-ID list:
python -u scripts/evaluate_extended.py --protocol p2 --dataset asv2021_df --run-dir outputs/wavlm_bs96/f1/1234 --selection-record outputs/wavlm_bs96/p2_selection_1234.json --df-keys /path/to/keys/DF/CM/trial_metadata.txt --export-scores --model wavlm --confirm-protocol-frozen

# SAME checkpoint/selection record for both stress tests:
python -u scripts/evaluate_extended.py --protocol p2 --dataset partialspoof --run-dir outputs/wavlm_bs96/f1/1234 --selection-record outputs/wavlm_bs96/p2_selection_1234.json --export-scores --model wavlm --confirm-protocol-frozen
python -u scripts/evaluate_extended.py --protocol p2 --dataset mlaad_mailabs --run-dir outputs/wavlm_bs96/f1/1234 --selection-record outputs/wavlm_bs96/p2_selection_1234.json --mailabs-root /path/to/genuine/M-AILABS --export-scores --model wavlm --confirm-protocol-frozen
```

The local ASV2021 trial list lacks labels; its VCTK/VCC mapping is not the CM
key. Official [DF full evaluation keys](https://github.com/asvspoof-challenge/2021/tree/main/eval-package)
were downloaded and checksum-verified on **2026-10-06**, then installed at
`/mnt/salt/datasets/audio-deepfake/asvspoof2021/extracted/keys/DF/CM/trial_metadata.txt`.
That is the reader's default location for the existing dataset root.

MLAAD's installed README requires its referenced genuine M-AILABS files;
unrelated datasets cannot substitute for them. Owner-authorized acquisition
started in tmux session `p2-data-download` on **2026-10-06**. On **2026-10-07**,
the owner requested recovery after an accidental interruption: completed US/UK
English locales are reused, and German extraction resumes by verifying existing
files against the retained archive before filling missing files. The remaining
locales stay queued; this is not completed availability. Required locale
archives are identified from the installed metadata's `original_file` paths,
saved under `/mnt/salt/datasets/audio-deepfake/mailabs/raw/`, and staged before
publication under `mailabs/extracted/<locale>/`. After reference validation,
use `--mailabs-root /mnt/salt/datasets/audio-deepfake/mailabs/extracted`.
Download progress and completion records remain local-only under
`outputs/dataset_downloads/20261006_p2/`; inspect `status.json` and
`mailabs_reference_validation.json` before claiming availability. Acquisition
does not run P2 or establish the comparison-wide freeze.

**MLAAD evaluator prerequisite:** the installed Amharic Edge-TTS metadata has
literal transcript quotes that the current default CSV parser misinterprets,
merging records. The acquisition helper reads only the reference-column prefix;
`evaluation_data.py` is unchanged and still needs a metadata-parser correction
and validation before MLAAD evaluation. PartialSpoof reports utterance detection
only. Generator-family novelty still needs verified cross-dataset annotations;
attack-ID reports do not invent that claim.

Outputs: `outputs/<family>/<fold>/<seed>/analyses/<protocol>/<dataset>/metrics.json`
(CFAD paths include `cfad_test_unseen` or `cfad_test_seen`), plus separately
registered supplementary scores when additional inference is needed. Existing
reports are never overwritten. See `docs/EXPERIMENT_PROTOCOL.md` for normalization,
bootstrap, paired robustness and single-class rules.

### Independent completed-fold P1 evaluation

Owner-approved queue, F1→F2→F3, seed 1234:

```bash
bash scripts/wavlm/evaluate_folds.sh
```

The standard queue uses batch 1, BF16, 8 workers, prefetch 2 and 1,000 bootstrap
resamples, with **no GPU allocator limit**, as requested after the initial 8 GiB
cap rejected a long full recording despite free physical memory. The short
source-only benchmark showed under 0.4% loader waiting; it did not establish a
benefit from increasing workers.

On 2026-10-07 the owner separately approved restarting the active F3 evaluation
with **32 workers**, retaining batch 1 and prefetch 2. Its verified 466,016-row
target prefix was preserved for recovery. This is an operational override for
that F3 run, not a measured speedup or a change to the standard queue defaults.
Native full-utterance input is unchanged. Each run's source-dev reload/calibration
is verified before its target is opened. The queue stops on failure, refuses
existing reports, and takes a family-wide evaluation lock. It records
`comparison_wide_freeze_confirmed_by_operator=false` and the owner-approved
independent-run policy, not a fictional completed global freeze.

Interrupted scores resume from a checksum-verified, checkpoint-bound
`*.csv.progress.json` journal; completed source score files are reused only
after manifest verification. No recording is skipped or shortened. A genuine
OOM still stops the queue and commits the completed prefix. A stale journal
(for example after a forced kill) fails closed instead of trusting new bytes.
Pre-journal `.tmp` files require explicit operator adoption after checking their
origin: `WAVLM_ADOPT_LEGACY_PARTIAL_FOLD=f1 bash scripts/wavlm/evaluate_folds.sh`.
That one-time setting is not required once F1's recovery journal exists.

Reports/scores are kept separately in `outputs/wavlm_bs96/<fold>/1234/`;
each fold has `evaluation.log`. The three-fold aggregate is
`outputs/wavlm_bs96/partial_summary_f1_f2_f3.json`, explicitly non-final and
missing F4. This queue runs native P1 metrics, not all P2–P4 supplementary tests.

After F4 is actually trained, evaluate only the new fold:

```bash
bash scripts/wavlm/evaluate_folds.sh f4
```

That command preserves F1/F2/F3 and automatically creates `summary.json` from
all four existing reports. It does not resume or retrain F4. The complete
summary retains equal-weight per-fold aggregation and the single-seed limitation.
Neither partial nor complete summary pools the target datasets. Existing
summary artifacts are never overwritten.

To queue **F2 -> F3 -> F4**, source-only, for one seed:

```bash
bash scripts/wavlm/train_folds.sh 1234
```

The queue uses batch 96, training workers 16, development workers 4, and prefetch
2. It stops on a failed training/logging command or a missing completion record.
A shared lock prevents concurrent batch-96 queues. It does not resume interrupted
runs, overwrite checkpoints, or start target scoring. Status is recorded in
`outputs/wavlm_bs96/queue_1234.log` and each fold has its own `training.log`.
No additional WavLM seed queues are planned. The stopped F4 run remains
incomplete; this queue cannot resume it or replace its existing checkpoints.

Once all four seed-1234 run reports exist:

```bash
python scripts/summarize_results.py --model wavlm_bs96
```

The WavLM summary defaults to seed 1234 and requires all four completed/evaluated
folds. It reports single-seed point estimates and an equal-weight four-fold mean;
`sample_std` is `null`, not zero. Target-bootstrap intervals remain in each run's
metrics report, but they do not measure variability across training seeds. A
three-fold report is partial, not a complete four-fold result. AASIST and initial
LACF also use seed 1234 only under the owner's 2026-10-06 and 2026-10-08 decisions;
remaining models retain their existing seed plans unless explicitly changed separately.

## AASIST: fixed baseline and source-only validation

The authors' full AASIST architecture (297,866 parameters) is vendored without
changes at `src/audio_deepfake_detection/sota/aasist_arch.py`; its MIT notice is
preserved in `AASIST_LICENSE`. The small `aasist.py` adapter handles resampling,
fixed-length inputs, domain-balanced sampling and the project's label order.
No released ASVspoof-trained checkpoint is loaded, including in F4.

Performance work, 2026-10-14: future AASIST training keeps detached loss
statistics in float64 on the execution device and transfers them only for
100-step logs and the final mean. The per-batch finite-loss guard is retained;
optimizer updates and sample weighting are unchanged. Phase durations are
printed for training and source-dev scoring. Optional `--cache-sinc-filters`
keeps the fixed sinc filters on the model device, avoiding their per-forward
CPU-to-GPU copy. The cache defaults off until source-only GPU output/gradient
and throughput checks pass; it adds no persistent checkpoint keys. CPU exact
output/gradient, old-checkpoint compatibility and optimizer checks passed.
This is not a measured GPU speedup. Active training is not restarted or changed.

The primary recipe is **batch 24**, FP32, Adam `1e-4`, weight decay `1e-4`,
weighted CE `[0.9, 0.1]`, and per-update cosine decay to `5e-6` over a nominal
100 epochs. Patience is 5 using the same macro source-dev EER as WavLM.
Train inputs are random 64,600-sample segments after resampling to 16 kHz;
dev/test inputs take the first 64,600 samples. Short signals repeat rather
than zero-pad. Frequency masking is off, matching the released config default;
RawBoost is not added to this ordinary AASIST baseline. Upstream SWA and
target-during-training evaluation are omitted under our single-best-checkpoint,
source-only selection policy. This is an official-architecture LODO adaptation,
not a claim of identical published training or published scores.

Synthetic CPU batch-24 forward/backward/Adam checks passed with CUDA hidden.
On 2026-10-07, the owner authorized AASIST F1 training alongside test-audio
caching and ongoing acquisition. A real source-only GPU feasibility check
passed three batch-24 optimizer steps and a checkpoint-reload score check on
six source-dev examples. Fresh F1 training then started in tmux `aasist-f1`,
seed 1234; the pilot checkpoint is not used for final training. At that launch,
complete source-development scoring and selected-checkpoint reload validation
were still pending; the short check alone did not establish a completed experiment.
Initial loader settings were 8 training workers, 4 dev workers and prefetch 2,
not a benchmarked optimum. Inspect actual SSH1 logs under
`outputs/aasist/f1/1234/` and local pilot records under
`outputs/aasist_launch_20261007/`; dated launch observations are not live status.
Preserve other GPU users and obtain authorization for competing work.

SSH1-reported update, 2026-10-10: F1 finished at epoch 19 and the owner
authorized fresh F2 training. F2 retains seed 1234, batch 24, FP32 and the same
recipe. Its operational settings are 8 training workers, 8 dev workers,
prefetch 2, and `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`; source-dev batch remains 1.
Launch settings and a bounded CPU loader comparison are recorded on SSH1 in
`outputs/aasist_f2_launch_20261010/`. That comparison does not establish a GPU
speedup. This supplied status has not been independently verified on SSH2;
the F1 full-source scoring, selected-checkpoint reload and completion records
must be inspected before claiming verified completion or authorizing evaluation.

After activation and `export PYTHONPATH=src`, a single source-only fold is:

```bash
mkdir -p outputs/aasist/f1/1234
set -o pipefail
python -u scripts/aasist/train.py --fold f1 --seed 1234 --num-workers 8 --eval-workers 4 --prefetch-factor 2 2>&1 | tee -a outputs/aasist/f1/1234/training.log
```

Alternatively, queue F1 → F2 → F3 → F4 for one seed:

```bash
bash scripts/aasist/train_folds.sh 1234
```

The queue refuses to launch while the existing batch-96 WavLM queue lock is held,
prevents duplicate AASIST queues, and stops on any training/logging failure or
missing completion marker. It never launches target testing. Launch it manually
after WavLM. The implementation did not itself authorize a launch; the owner
separately authorized the F1 launch and later the SSH1 F2 launch recorded above.
These dated records do not establish live queue status or authorize further launches.
**Owner decision, 2026-10-06: AASIST uses seed 1234 only across F1–F4.**
Do not schedule seeds 2345/3456. This is a disclosed compute-budget adaptation
to the paper's three-run reporting, not a claim of seed robustness. Existing
checkpoints cannot be overwritten or resumed by this trainer.

Only after the comparison-wide freeze is complete and the selected run has
completed, evaluate its best checkpoint:

```bash
python -u scripts/aasist/evaluate.py --fold f1 --seed 1234 --confirm-protocol-frozen
```

The flag is an explicit operator acknowledgement of the research gate, not an
automatic audit of every model's freeze record. Source calibration/checkpoint
verification still precedes target access. Outputs and metrics use the same
contract as WavLM under `outputs/aasist/<fold>/1234/`; after all four seed-1234 reports:

```bash
python scripts/summarize_results.py --model aasist
```

## SSL feature gating: the third baseline

The adapted Tran et al. model lives in `sota/ssl_gating.py` and
`sota/ssl_gating_blocks.py`; the authors' code revision and inherited MIT/Apache
notices are retained. It has 318,083,586 trainable parameters, including the
XLS-R frontend. Recordings are resampled to16kHz without waveform normalization.
Version2, owner-approved22October: training draws a random contiguous20-second
crop only for longer recordings; shorter inputs stay unchanged. Each batch is
right-zero-padded to its remaining maximum. Source dev/test retain full
recordings at batch1, without added padding. No recording is skipped.

The fixed starting recipe is batch 5, FP32, Adam LR `3e-6`, weight decay `1e-4`,
constant LR, maximum 10 epochs, patience 3, weighted CE `[0.9,0.1]` plus CKA.
Checkpoint selection uses strictly improving equal-domain source-dev macro EER.
The owner preferred implementation fidelity and lower cost on 2026-10-18:
RawBoost is omitted, matching the released YAML. XLS-R's configured internal
SpecAugment/dropout/layerdrop remain enabled in training. The repaired CKA
gradient and per-time block concatenation deliberately differ from released
bugs. See [paper notes](docs/SOTA_PAPER_NOTES.md#ssl-feature-gating-papercode-review-and-adaptation-2026-10-18).
Describe this as an adapted baseline without RawBoost, not an exact reproduction
of the paper's augmented results.

Only official pretrained `facebook/wav2vec2-xls-r-300m` revision
`1a640f32ac3e39899438a2931f9924c02f080a54` initializes the model. The loader is
offline-only: provision those weights separately after authorization; released
anti-spoofing checkpoints must not initialize any fold. No new dependencies or
environment changes are needed. Parameters were counted on the meta device;
this is not a GPU-memory measurement. Synthetic CPU tests and direct upstream
block/pooling parity pass; real source-data/GPU feasibility, short-recording
behavior, throughput and full source-dev/reload validation remain pending.

Preparation update, 2026-10-18: the pinned official weights were downloaded on
SSH1 and checked against their published SHA-256. Offline CPU loading has no
missing/mismatched frontend tensors; finite synthetic inference and repeat
inference pass. F1 source metadata and 12 bounded audio decodes also pass. This
does not establish GPU memory, speed, backward feasibility or complete-cache
validation. No training or GPU work was started. Local verification and manual
launch notes are under `docs/local/ssl_gating_preparation_20261018/`.

F1 launch update, 2026-10-18: the owner selected 16 training workers, 4 dev
workers and prefetch 2, with pinned memory/persistent workers retained. Three
real source batch-five GPU steps and six-example reload agreement passed,
peaking at 8.04 GiB allocated/8.60 GiB reserved. These bounded checks do not
establish complete-epoch or longest-recording feasibility. The fresh seed1234
F1 attempt then hit its protective 10 GiB allocator budget while AASIST was
active; no epoch/checkpoint completed. The owner explicitly chose to leave F1
stopped, with no queued restart. Logs/config and launch evidence are preserved
under `outputs/ssl_gating/` and `outputs/ssl_gating_f1_launch_20261018/`.
`--gpu-memory-budget-gib` is an optional, recorded execution guard, default
unset. Its exhaustion is not evidence that the recipe cannot fit an otherwise
free 35 GiB GPU. A future fresh launch needs a new owner instruction and must
preserve this failed attempt; no crop/skip/batch/precision change was applied.

The22October authorization supersedes the earlier F1 hold for a fresh capped
run only. Batch5×20s source GPU checks passed at15.74GiB allocated/17.78GiB
reserved, including all24Transformer layers; nine full source-dev examples
(including60.013s) reproduced scores exactly after reload. These are bounded
checks, not full-development validation or a full-epoch speed estimate.
129 related synthetic CPU tests passed with CUDA hidden. No activation
checkpointing is needed for the tested cap. Preserve the old uncapped run.

Commands after activation and `export PYTHONPATH=src`:

```bash
python scripts/ssl_gating/train.py --help
# Only after weights and source-only GPU readiness are verified:
python -u scripts/ssl_gating/train.py --fold f1 --seed 1234 --run-name ssl_gating_20s --num-workers 16 --eval-workers 4 --prefetch-factor 2 --gpu-memory-budget-gib 19
# Separate later owner-authorized native P1 evaluation of a completed run:
python -u scripts/ssl_gating/evaluate.py --fold f1 --seed 1234 --run-name ssl_gating_20s --num-workers 4
```

New runs use `outputs/ssl_gating_20s/<fold>/<seed>/`; historical uncapped
`outputs/ssl_gating/` remains separate. The trainer never opens the target;
the exporter validates the completed checkpoint, canonical scores and source
macro EER before target access, then reuses the common metrics/conditional CIs.
Completed registered CSVs can be reused; partial score recovery and training
resume are not implemented for this model. Artifacts are not overwritten.
No queue or launch is implied. The existing three-seed plan remains
`1234,2345,3456` for this new family, unless the owner changes it. P2–P4 native
export integration remains separate work.

### Separate SSL top-four/BF16 adaptation (owner decision, 5 November)

The faster variant is `sota/ssl_gating_partial.py` with entrypoint
`scripts/ssl_gating/train_partial.py`. It freezes the frontend/first20 XLS-R
blocks and trains the last4 plus the existing gating backend (53,029,762
parameters), retaining all25 states. Its family is `ssl_gating_20s_top4_bf16`;
do not combine its results with the original full-FT/FP32 family. Source-tested
settings are batch24,8train/4dev workers,prefetch2,19GiB cap and BF16 with FP32
pooling/losses/scores; original LR, loss,20s training/full development and
selection settings remain. See the dated protocol for caveats and evidence.
Training/evaluation require separate fold-specific owner authorization; this
training example does not authorize additional runs:

```bash
python -u -m scripts.ssl_gating.train_partial --fold f4 --seed 1234 --batch-size 24 --num-workers 8 --eval-workers 4 --prefetch-factor 2 --gpu-memory-budget-gib 19
```

Outputs: `outputs/ssl_gating_20s_top4_bf16/<fold>/<seed>/`. Intermediate
`recovery.pt` snapshots are written every15minutes/end of training phase;
best/last checkpoints are saved after source development. Completion requires
full-source fresh-checkpoint reload and source calibration. Exact mid-epoch
resume is not implemented. The original FP32 evaluator is for the original
family; it must not be used to score this BF16 variant as though identical.

The separate `scripts/ssl_gating/evaluate_partial.py` verifies completion,
checkpoint/configuration/code identity, canonical source exports and frozen
calibration, then bounded exact BF16 source parity before target access. It
retains full unpadded batch-one inputs and shared raw/transductive/conditional
bootstrap metrics. The owner authorized F3 and F4 separately on9November;
other fold evaluations require their own authorization. Historical F3 settings:

```bash
python -u -m scripts.ssl_gating.evaluate_partial --fold f3 --seed 1234 --num-workers 8 --prefetch-factor 2 --gpu-memory-budget-gib 19 --bootstrap-resamples 1000
```

F4 used4workers and a6GiB cap to preserve concurrent jobs. This command does not
authorize a rerun: source scores are preserved, and prior evaluation artifacts
block automatic retry. Partial score recovery and input/precision fallback are
not implemented. Completed results retain their original evaluator hashes.

## LACF-MoE: main working model

The original three-expert model now lives in `src/audio_deepfake_detection/lacf_moe/`,
with its entry point in `scripts/lacf_moe/` and tests in `tests/lacf_moe/`.
See [the model and training guide](scripts/lacf_moe/README.md).
Outputs are grouped in `outputs/lacf_moe/<fold>/1234/`: completed original F1
is preserved through a link; F2–F4 start fresh from the same cached source-feature
recipe. The original concepts, three groups, full relation head and detection
BCE remain fixed. This is distinct from the older primary model below and the
four-expert control. Target evaluation and later ablations are separate steps.

## LACF: primary frozen implementation

LACF lives separately from the SOTA adapters under
`src/audio_deepfake_detection/lacf/`, with its source-only entry point at
`scripts/lacf/train.py`. The primary model follows the owner-designated main
DOCX and the classifier diagram in `Updated_Pipeline.pdf`:

- One original physical interval up to 10 s: random for training, centered for
  development. Both views resample that same interval independently to 16/48 kHz.
- Frozen WavLM Base+ last hidden states with feature-frame masked mean pooling;
  trainable `LN → 768→512 → GELU → Dropout(0.2) → 512→512` adapter and L2 normalization.
- Frozen unfused CLAP projected audio/text features; exactly eight ordered
  concepts and three prescribed templates. Normalize each template embedding,
  average each concept's three templates, then normalize its fixed prototype.
- Temperature 0.07; `[p_W,p_C,abs_difference,agreement,JS,H_W,H_C]` gives 35 features.
  Head: `LN(35) → Linear(35,64) → GELU → Dropout(0.2) → LN(64) → Linear(64,16)
  → GELU → Dropout(0.2) → Linear(16,1)`. Higher logits mean spoof.
- Detection BCE-with-logits plus 0.25 WavLM spoof-group BCE plus 0.10 bona-fide
  JS consistency; the consistency contribution is zero for all-spoof microbatches.
- Equal source-domain/class replacement sampling; AdamW 3e-4, weight decay 1e-4;
  configurable physical batch/accumulation, constant LR, max 30 epochs, patience 5. The existing
  macro source-dev EER rule governs selection; ties keep the earlier checkpoint.
  The owner-approved initial LACF study uses **seed 1234 only across F1–F4**.
  Only adapter/head train: **657,920 + 3,559 = 661,479** parameters.

The later Part 1 owner decision selects **BF16 mixed precision**, superseding
the earlier FP32 choice. Parameters and AdamW state remain FP32. Encoder/backend
normalization, masked pooling, embedding normalization, anchor probabilities,
logarithms, JS divergence, entropy and losses explicitly compute in FP32.
Source development uses the same precision policy. Native CUDA BF16 support is
required; no precision fallback, gradient scaler or automatic LR scaling.

After flagging unspecified processor/precision details, the owner delegated
those choices on 2026-10-08. Retain standard checkpoint processors:
WavLM Base+ does **not** normalize waveform amplitudes and right-zero-pads with
a validity mask; CLAP repeat-pads short signals to its 10 s feature window.
CLAP receives only the already-selected segment, so no second random crop is
allowed. Very short clips with fewer than 400 WavLM samples fail clearly;
they are never silently skipped or assigned fake valid frames. Frozen encoders
remain in evaluation mode even while the adapter/head train.

All pretrained loads are `local_files_only=True`. Missing caches cause a clear
load failure; this command cannot download weights. Cache verification is a
separate operational prerequisite. The trainer requires an explicit
`--confirm-cache-verified` acknowledgment, which is not an automated checksum
audit. Worker defaults are zero until a separately authorized source-only pilot
establishes suitable loader settings. No training is authorized by these docs.

Inspect the interface without starting work:

```bash
python scripts/lacf/train.py --help
```

When training is separately authorized and prerequisites are satisfied, one
manual invocation is `python -u scripts/lacf/train.py --fold f1 --seed 1234
--confirm-cache-verified`. Outputs use `outputs/lacf/<fold>/<seed>/` with complete
component/processor configuration, hashes, best/last checkpoints and a log.
The selected checkpoint is source-dev reloaded before the completion marker.
An existing run directory, including partial work, is never overwritten.

Historical owner exception (2026-10-08): the first validation started with an
explicit unverified-copy acknowledgment and truthful provenance. The owner later
reported successful checksum completion. The expired exception flag has been
removed from the current trainer; preserved records retain their original status.

Current owner report (2026-10-08): SSH1 completed transfer-manifest verification
at 05:35, matching 1,243,408 files (approximately 180 GB), with no differences or
failures. SSH2 records this as owner-relayed evidence, not an independent local
checksum audit. Subsequent runs use `--confirm-cache-verified`; the pending-copy
exception is no longer needed. Full source-only GPU validation, source-dev
scoring, checkpoint-reload checks and recipe freeze still precede final training.
The local canonical-audio check decoded 1,243,402 required files; that count
and the transfer manifest's total have separate scopes.

The source-validation supervisor sets `LACF_SOURCE_VALIDATION_RECORD` to its
completed freeze record before launching final folds. Each run records that
file's path and SHA-256 and rejects mismatched settings, code hashes or encoder
revisions. Pilot-trained weights are retained as validation evidence only;
final folds load the original frozen encoders and initialize adapter/head fresh.

Configure `--batch-size`, `--gradient-accumulation-steps`, `--num-workers`,
`--eval-workers` and `--prefetch-factor`. Defaults remain physical batch 4,
accumulation 8 and zero workers until a source-only pilot selects feasible
settings. Effective batches 96/128 are candidate examples, not fixed recipes.
Learning rate remains 0.0003 for every batch setting. Record/freeze the actual
physical and effective batch across folds; microbatch size also affects the
bona-fide-only JS averaging. No training resume is implemented.

After an authorized source-only GPU pilot passes and the selected settings are
frozen, queue fresh F1→F2→F3→F4 with the same training arguments. Validate the
batch and loader settings on the actual hardware using full 10 s dual-view
inputs, real source batches and complete source-dev scoring/checkpoint reload.
The original 10 s source/GPU preflight passed before training. After the
owner-authorized stop and optimization, the updated code and each duration require
a new source-dev/reload freeze. Synthetic tests alone cannot satisfy that gate.

```bash
# Set these from the validated Part 2 pilot; no candidate is assumed here.
: "${LACF_BATCH_SIZE:?set the validated physical batch}"
: "${LACF_ACCUMULATION_STEPS:?set the validated accumulation}"
: "${LACF_TRAIN_WORKERS:?set the validated training workers}"
: "${LACF_DEV_WORKERS:?set the validated development workers}"
: "${LACF_PREFETCH_FACTOR:?set the validated prefetch}"
bash scripts/lacf/train_folds.sh --seed 1234 \
  --batch-size "$LACF_BATCH_SIZE" --gradient-accumulation-steps "$LACF_ACCUMULATION_STEPS" \
  --num-workers "$LACF_TRAIN_WORKERS" --eval-workers "$LACF_DEV_WORKERS" \
  --prefetch-factor "$LACF_PREFETCH_FACTOR" --confirm-cache-verified
```

The launcher stops on any failure and advances only after completion/checkpoint
identity, hash, recipe and recorded source-reload EER checks pass. Existing folds
are preserved, never skipped/resumed. It holds a LACF queue lock; GPU availability
and other active users must still be checked before separately authorizing a run.
Single-seed summaries use point estimates and no across-seed SD (`null`); target
bootstrap intervals remain conditional on the selected model.

Historical owner update, 2026-10-09 (superseded by the 10 s-only decision below):
stop/preserve the interrupted 10 s run, optimize, then
run **LACF-4s F1→F4 first, followed by fresh LACF-10s F1→F4**. The duration
argument defaults to 10; 4 uses `outputs/lacf4s/<fold>/1234/`. Use `--output-root`
for a fresh 10 s directory when the default contains stopped runs. Never resume
or overwrite those runs. Both initial arms use seed 1234 and the same effective
batch; keep model, losses, sampling, precision, optimizer and selection fixed.

Frozen encoders still execute for every random training crop. Source-development
crops are centered and deterministic: `lacf/cache.py` stores their frozen WavLM
pooled vectors and normalized CLAP audio vectors once under
`outputs/lacf_frozen_dev_features/`. Every epoch recomputes adapter, relations,
classifier and EER with current weights. Cache identity binds canonical records,
duration, processors, encoder revisions, code and execution environment; run
configs record cache hashes. No training crops, adapter outputs or scores are
cached. Encoder and backend development batches remain one, preserving variable
length WavLM normalization and BF16 scoring arithmetic. Checkpoint reload verifies
frozen states before using these features.

The optimized loop reuses exact CPU resampling kernels, removes repeated GPU
Boolean scans/CPU score transfers and checks finite losses/gradients before
updates. Unsupported NNPACK CPU acceleration is disabled once in parent/workers.
Logs show timestamps, phase, batches/recordings, percentage, loss, audio/s and ETA.
Read the live file in a terminal with `tail -f <run>/training.log`.

Short source-only probes on H200-35C measured about 82→92 audio/s for the 10 s
training loop and about 176 audio/s for 4 s at physical/effective batch 132.
These measurements are bounded operational checks, not full scientific trials
or a promise of epoch duration. The fixed-dev cache requires an initial encode
pass; later epochs/folds reuse it. Full new source-dev/reload validation remains
separate. CLAP repeat-pads even 4 s audio to its 10 s feature window, so compute
will not scale exactly with physical duration.

Historical 4 s invocation, requiring a matching freeze record and renewed owner
authorization; the later 10 s-only decision defers this queue:

```bash
LACF_SOURCE_VALIDATION_RECORD=/absolute/path/to/validation_4s/frozen_recipe.json \
  bash scripts/lacf/train_folds.sh --segment-seconds 4 --seed 1234 \
  --batch-size 132 --gradient-accumulation-steps 1 \
  --num-workers 2 --eval-workers 4 --prefetch-factor 2 --confirm-cache-verified
```

The supplied `SOTA_Model_details.pdf` agrees with this duration comparison.
Existing WavLM runs use random 4 s **training** and full-utterance native dev/test;
matched 4 s source calibration and eventual test scoring are separate controls.
Do not describe current native WavLM reports as matched-four-second evaluation.
No target scoring is authorized by this training sequence.

Latest owner decision, 2026-10-09: **stop 4 s work and run 10 s only**. The
4 s arm is deferred and must not be scheduled automatically. Its interrupted
source check and pilot/logs are preserved. Fresh optimized 10 s outputs use
`outputs/lacf10s_optimized_20261009/<fold>/1234/`, with frozen physical/effective
batch 132, accumulation 1, train/dev workers 2/4 and prefetch 2. This differs
from the trainer's unchanged default output root and loader settings above.
On 2026-10-10 the owner authorized deletion of the stopped two-epoch
`outputs/lacf/` run only; its small metadata/logs were archived locally under
`docs/local/lacf_cleanup_20261010T140252/`. Active optimized outputs and frozen
development features were preserved.

The completed full native-10 s source-dev/reload evidence is retained. A bounded
regression loads that validation pilot solely to compare the optimized direct
and cached outputs with saved source scores, validates canonical score membership,
hashes and original reload agreement, and checks current longest-input updates.
The new freeze record distinguishes reused full evidence from new bounded checks;
it does not claim a full optimized preflight rerun. Final runs initialize fresh
adapter/head, never that pilot. Fixed development features are built during the
first development phase after epoch-1 training, then reused each epoch. That one
encoder pass still takes hours; the two old full validation passes are not repeated.

Owner plan, 2026-10-12: finish the current F2 run normally and hold F3/F4.
The owner clarified this is a shared plan only and will arrange SSH1 artifact
copying. The queue advancement hold is already applied; do not infer authorization
to implement the exporter or launch evaluation from the plan alone.
The proposed next step after verified F2 completion is to evaluate frozen native
P1 LACF F1/F2 and compare matching completed WavLM batch-96, seed-1234 folds: F1 SpeechFake test,
F2 CFAD clean unseen test. This is a preliminary two-fold comparison with each
model's native preprocessing, not a completed four-fold result or an isolated
freezing/duration comparison. The protocol records the narrower evaluation
plan and requires unchanged source calibration and confidence intervals.
The matching completed WavLM artifacts are now available on SSH2. The owner's
later instruction authorizes source-only preparation and a minimal LACF exporter,
not target evaluation or further training. Target-informed changes must remain
exploratory rather than replace the frozen principal models.

Prepare a completed LACF fold's source scores (target remains unopened):

```bash
source activate.sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m scripts.lacf.evaluate \
  --run-dir outputs/lacf10s_optimized_20261009/f1/1234 --fold f1
```

The exporter verifies the selected checkpoint, frozen weights/prototypes,
processor revisions and existing canonical source caches; it fails on a mismatch
instead of rebuilding caches. Encoder and backend scoring remain batch one with
BF16 logits and FP32 sensitive calculations. Target scoring requires a separate
owner instruction, an explicit `--evaluate-target`, and a matching
`source_validation.json` from fresh-process source/cache checks. It uses shared
metrics, source calibration, confidence intervals and score-recovery utilities.
Reporting uses `--model lacf10s_optimized_20261009 --family lacf`; a later F1/F2
summary also needs `--non-final --folds f1 f2`, and never claims four-fold completion.

SSH2 source preparation passed for the preserved F1/F2 checkpoints, including
fresh reconstruction, full cached source EER reproduction and bounded direct
audio/cache parity. The measured padding sensitivity and verification scope are
recorded in ignored `docs/local/lacf_pre_evaluation_20261012/PRE_EVALUATION_REPORT.md`.
No normalization change, retraining or held-out scoring was performed.

Later owner instruction, 2026-10-12: native F1/F2 evaluation is now authorized
and launched on SSH2 in `lacf-eval1234`, sequentially F1 SpeechFake test then F2
CFAD clean unseen test, stopping on failure. Both inputs and outputs use
`/mnt/drive`: data root `/mnt/drive/audio-deepfake-cache`, result root
`/mnt/drive/rohan/audio-deepfake-detection/outputs/lacf10s_optimized_20261009/`.
Each fold writes `evaluation.log`, `target_scores.csv` and, after successful
scoring/reporting, `metrics.json` under `<fold>/1234/`. Queue records/logs are
ignored under `docs/local/lacf_native_eval_20261012/`. This is a launch record,
not a completion claim. F3/F4 stay held and the original scoring recipe is fixed.

```bash
tmux attach -t lacf-eval1234
```

`ComponentConfig` explicitly controls prescribed relation groups and applicable
semantic/consistency losses. Dimensions and unused frozen branches follow that
configuration. A fusion module can be explicitly supplied with a declared
dimension/configuration without changing the epoch loop. Defaults implement
the primary model. The deferred 4 s duration arm uses
`--segment-seconds 4`; no ablation launcher or FT4 is provided. The native exporter
preserves shared raw/transductive metrics and CI utilities. Preparation does not
authorize held-out evaluation or a normalization change.

Synthetic CPU checks only:

```bash
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m pytest -q -p no:cacheprovider tests/lacf/test_lacf.py tests/lacf/test_lacf_queue.py tests/shared/test_evaluation_pipeline.py
```

These tests establish component/loop correctness, not pretrained/GPU feasibility,
verified source-cache completion, real-data validation or a comparison-wide freeze.

## Shared metrics for every detector

Each model writes `source_dev_<dataset>.csv` for the three active source domains
and `target_scores.csv` in its run directory. CSV columns are
`utterance_id,dataset,label,raw_score`, with label 0=bona fide, 1=spoof, and a
larger raw score meaning more spoof-like. The same evaluator then works for any
model:

```bash
python scripts/evaluate_scores.py --run-dir outputs/<model>/<fold>/<seed> --fold <fold> --seed <seed> --source-data-root /mnt/drive/audio-deepfake-cache --target-data-root /mnt/salt/datasets/audio-deepfake
```

`metrics.json` contains target EER/AUROC, raw-score transfer, unlabeled
z-score transfer, source-derived APCER thresholds at 1%, 5%, and 10%, and 95%
class-stratified bootstrap intervals. Metric values are fractions in `[0,1]`;
multiply by 100 to display percentages. Raw scores are never clipped or
normalized before ranking metrics. For normalized transfer, each source dev
domain uses its own mean/std and the target uses its own **unlabeled** score
mean/std. This branch is transductive, not strict zero-shot.

The common metrics are ready for all models. WavLM-WA, AASIST and adapted SSL
feature gating have training and native P1 score-export implementations. SSL
gating has synthetic CPU checks only; its GPU/source feasibility is pending.
AASIST's short GPU feasibility check
passed on 2026-10-07; the later SSH1 completion report above does not replace
inspection of full source-development/reload evidence. Other SOTA detectors
need model-specific code. The extended P2–P4 native-export registry does not yet
include SSL gating.

Native and score-only evaluators validate every score ID and label against the canonical split
reader. Reordered rows are accepted and sorted by ID for reproducible bootstrap
sampling. Generic evaluation requires `best.pt`, `training_complete.json`, and a
`score_manifest.json` that binds fold, seed, splits, checkpoint/completion hashes,
and each score CSV's SHA-256. Future score exporters can use the small
`load_score_manifest`, `checkpoint_digest`, and `save_score_manifest` helpers in
`protocol.py`: create the manifest after training completion and before export,
then register each completely written, validated CSV's digest. Existing files
without this provenance fail; they are never silently adopted or overwritten.

Bootstrap intervals resample target observations within each class only. Source
thresholds, source normalization statistics, and full-target normalization
statistics stay fixed. These intervals exclude training and calibration
uncertainty. Final summaries require all four folds: families `wavlm_bs96`,
`aasist` and initial `lacf`/`lacf4s` use seed 1234 only; other families retain their
declared seed plans.
Single-seed summaries use `sample_std=null`, not zero.
`--non-final --seeds ...` writes an explicitly exploratory summary instead.
Evaluators and summary commands refuse to overwrite existing metric reports.

SpeechFake duplicate checks compare every supplied metadata column after trimming
whitespace, normalizing relative paths, and canonicalizing label spelling. A
conflicting train/dev overlap raises before deduplication; identical overlaps
are removed from train. No canonical count expectation has been relaxed. Changes
to the actual metadata schema or counts still require a source-only data check.

## Local results report

The current [combined results report](docs/local/all_results_20261026/report.md)
and its PDF are stored in a Git-ignored folder. They distinguish completed
native evaluations, source-only diagnostics and unfinished training, with saved
metrics, confidence intervals and provenance. These local reports and result
files are not part of a code-only clone.

Superseded WavLM-only reports and older diagnostic-report versions are preserved
under `docs/local/archive/20261026/`; completed launch/evaluation wrapper records
are under `outputs/archive/20261026/`. Each archive has an `index.json` mapping
old paths to retained files. Model runs, checkpoints, scores, feature caches and
active launch records remain in their existing locations. See
[the documentation index](docs/INDEX.md) for the current reading order.

## Entry points

Run the documented model and data commands under `scripts/`. The generated
package-level greeting command has been removed; package initializers remain
for imports. Training, evaluation, recovery and synthetic-test files are retained
because they support the current study and future detectors.


Current evaluation policy, 2026-10-12: completed SOTA runs may be tested
independently after completion/checkpoint and source-dev verification. No
comparison-wide confirmation is required; older confirmation flags are
optional compatibility arguments. No target-guided tuning is permitted.
The owner authorized AASIST F1 testing alongside F2 training. After activation
and `export PYTHONPATH=src`, its command is:

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -u scripts/aasist/evaluate.py --fold f1 --seed 1234 --run-name aasist --source-data-root /mnt/drive/audio-deepfake-cache --target-data-root /mnt/drive/audio-deepfake-cache --num-workers 8 --prefetch-factor 2 --bootstrap-resamples 1000
```

Other folds/protocols are not automatically launched by this policy change.

## Staged LACF diagnostics

The owner-authorized information-loss investigation is separate from primary
training/evaluation; see the latest experiment protocol before running a stage.
Step 2 uses `scripts/experiments/lacf_diagnostics/cache_diagnostics.py` for source train/dev features:
all 13 mask-pooled WavLM representations and the raw CLAP projection, shared
across fitting seeds. Exact-length WavLM batches and independent CLAP mel batches
use the existing encoder forwards. Source benchmarks record BF16 batch rounding,
memory and speed. Explicit `--continue-cache` preserves and verifies completed
features and records a new execution segment; it is not model-training resume.
The cache job stops after extraction and does not launch probes or target access.

Step 3 is separately authorized after Step 2 results are shared. Its entry point
is `python -u -m scripts.lacf.train_probes --output outputs/lacf_probes_step3`.
It validates and loads cached source features once, times the fixed probe heads,
then runs fresh F1–F3 inner-source fits for seeds1234/1235/1236. Each of four
embedding inputs has logistic/64→16 MLP heads; the approved AdamW/batch132 recipe
is fixed. Selected checkpoints must pass source reload/export checks. Existing
output directories are refused; the queue stops on failure and after Step 3.
These are source-only diagnostics, not new target evaluations or primary runs.


AASIST operational update, 2026-10-14: after completed F2, owner authorized
parallel F2 P1 evaluation and fresh F3 training. Bounded source-only GPU checks
passed exact original/cached scores, training gradients and eight optimizer
updates. A short preloaded-data probe measured ~31.65 to ~34.02 audio/s; this
is not an end-to-end speedup guarantee or full-development validation. F3 uses
seed 1234, unchanged batch-24 FP32 recipe, 16 train workers/8 dev workers,
prefetch 2, CPU threads 2 and the explicitly enabled fixed-filter cache. The
option's global default remains off. Worker-count changes alter per-worker
random crop streams but retain their policy/distribution. Full selected-source
reload validation remains required. F2 scoring retains batch one and its source
calibration gate; no F4 or F3 target testing is launched. Local evidence is in
`outputs/aasist_f3_launch_20261014/` and `outputs/aasist_f2_evaluation_20261014/`.

AASIST execution update, 2026-10-18: class reordering uses a device-local
column reversal with the same bona-fide/spoof order and checkpoint keys.
Training's source-development scorer still forwards one recording at a time;
it transfers FP32 scores to CPU every 256 batches instead of every recording.
Run configurations record both execution choices. Training logs include actual
audio throughput and remaining epoch time. Source-only GPU checks compare
losses, gradients, optimizer updates and source scores; local performance
records are under `docs/local/aasist_speed_20261018/`. The seed-1234, batch-24
FP32 recipe, sampling, crops, optimizer and checkpoint-selection rule remain
unchanged. Historical completed runs and their outputs are preserved.

Step4 LACF diagnostics were separately authorized on19October after Step3
results were shared. `python -u -m scripts.lacf.train_ablations --output
outputs/lacf_ablations_step4` runs only the prescribed A4–A9/loss controls,
using the validated frozen feature cache and the existing source-only fit loop.
Seven unique configurations give189fresh inner-source/three-seed fits; A9_no_bf
is reported as the identical A8 result. It preserves the last-layer primary
architecture, loss weights and approved optimization settings. Existing outputs
are refused; failures stop the queue. No target/external data or encoder pass.


Partial SSL F2 (owner authorization,9 November): use the same separately
labelled `ssl_gating_20s_top4_bf16` recipe as partial F3/F4, seed1234.
Run/results: `outputs/ssl_gating_20s_top4_bf16/f2/1234/`; launch evidence/log:
`outputs/ssl_gating_20s_top4_bf16/f2/launch/`. Source-only training; no new
target evaluation. Check the local handoff for actual launch/completion status.


Frozen-CLAP TF2 priority (owner decision,9 November): partial SSL F2 was
stopped with its recovery snapshot/logs preserved. The isolated full-F1
seed1234 comparison trains WavLM Q/V LoRA+TF2 (5,202,657 parameters), using
exact-view frozen CLAP projections without executing CLAP during fitting.
Twenty focused CPU checks and bounded real source crop-parity/GPU/reload
validation passed. Run: `outputs/experiments/tf2_frozen_clap/f1/seed_1234/`;
launch/evidence: `outputs/experiments/tf2_frozen_clap/launch/`. The adapted
TF2 reference continues; C4 remains held. No new target evaluation. See local
handoff/live logs for actual progress; full-source completion is still required.


### Shared four-second frozen features

A separate source-only cache at `outputs/frozen_features/4s/` supplies pinned
WavLM Base+ thirteen-layer masked means and CLAP raw projected embeddings.
Each train recording has one fixed random up-to4s crop; dev uses its center.
No multi-view aliases, target access or automatic head training. Existing10s
caches/results remain intact. Frozen WavLM-WA(Base+) has1551trainables; the
main3expertLACF-MoE retains967338. See `scripts/feature_cache/README.md`.


Completed two/four-expert4s heads can be evaluated with saved centered4s
features via `python -m scripts.lacf_moe.evaluate_experts_4s` after explicit
authorization. See [cache commands and output paths](scripts/feature_cache/README.md).
This fixed-checkpoint queue executes no encoders and preserves existing results.

Additional frozen comparisons have separate entry points and output families:
[frozen WavLM Base](scripts/wavlm_frozen_base/README.md) with
[native evaluation](scripts/wavlm_frozen_base/EVALUATION.md) and the later
[scores-only continuation](scripts/wavlm_frozen_base/SCORES_ONLY.md);
[LACF layer averaging](scripts/experiments/lacf_layer_average/README.md) at4s
and [10s](scripts/experiments/lacf_layer_average/TEN_SECOND.md); and
[two-expert10s MoE](scripts/lacf_moe/TWO_EXPERTS_10S.md). Keep Base/Base+,
full-recording/centered4s/10s results separate. Commands still require explicit
experiment authorization; synchronization launches no work.
