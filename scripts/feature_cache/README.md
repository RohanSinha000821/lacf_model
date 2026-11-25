# Shared four-second frozen features

Cache: `outputs/frozen_features/4s/`.

The same physical interval feeds frozen `microsoft/wavlm-base-plus` at16kHz and
`laion/clap-htsat-unfused` at48kHz. Each source training recording has **one**
fixed random interval up to4seconds, keyed by canonical ID and crop seed1234.
Development has one centered interval. Shorter recordings retain their full
waveform. There are no extra crop banks or three-view aliases.

Each row stores FP32 arrays `wavlm_layers.npy [N,13,768]` (projected frontend
and12Transformer outputs, validity-mask time means) and `clap_projected.npy
[N,512]` (raw projected audio embedding). Encoders execute with BF16 and
FP32 normalization/pooling. WavLM batches contain equal native lengths and no
waveform padding. CLAP still repeat-pads its up-to4s physical crop internally
to its10s input. Cached fixed features cannot fine-tune either encoder or
introduce a new temporal pooling method.

Eight canonical source train/dev partitions are extracted once and shared
across all folds:945745training +297657development recordings. Payload is
52.203GB, approximately55GBwith metadata. Existing10s caches are preserved.
Targets and external datasets are never opened by this producer.

Entrypoint: `python -m scripts.feature_cache.cache_4s`. The launch folder must
first contain the reviewed `provenance.json` and guarded launcher. It waits
without initializing CUDA until12GiBfree, then uses a10GiBallocator limit.
It checks local pinned weights, canonical source membership, direct/native
feature parity, source-only encoder-batch/worker throughput, measured BF16
batch drift, repeated output equality and disk serialization before extraction.
Shards have payload hashes and atomic completion directories. No automatic
retry, resume, overwrite, final head fitting or target evaluation occurs.

Consumers use `audio_deepfake_detection.features.frozen_4s.load_fold` and
`SingleViewBatches`, which verify the4s/single-view schema, membership, labels,
crop offsets, row mapping, dtype and payload hashes. Each fold loads only its
three source training/development domains.

Prepared main consumers:

- `FrozenWavLMBasePlusWA`: train13softmax layer weights plus a768→2linear
  classifier,1551parameters. The pooled-cache computation is an adapted
  frozen Base+ baseline, distinct from original WavLM Base/full fine-tuning.
- Existing main three-expert `LACFMoE`:967338parameters, original3+5concepts,
  35-Drelations and detection BCE only.

Both use exactly the same feature rows. Model-training seeds affect head
initialization, sampling and trainable dropout; they do not create fresh audio
crops. Future model runs and target evaluations need separate launch requests.


Source-only training entrypoint (prepared; not launched):

```bash
python -m scripts.feature_cache.train_heads_4s --model wavlm_wa --prepare
python -m scripts.feature_cache.train_heads_4s --model lacf_moe --prepare
# After the complete cache and a separate training request:
python -m scripts.feature_cache.train_heads_4s --model wavlm_wa --fold f1 --seed 1234
python -m scripts.feature_cache.train_heads_4s --model lacf_moe --fold f1 --seed 1234
```

Run these with the project environment. Preparation reads no feature bank and
initializes no GPU. Final fitting requires the completed four-second bank,
checks all six canonical source partitions, discards a source-only update/reload
check, then starts fresh. Selected scores are reloaded bit-exactly, exported and
source-calibrated before completion. Existing run folders are never overwritten;
training resume and target evaluation are not implemented here.

Outputs are `outputs/wavlm_wa_frozen_base_plus/4s/<fold>/<seed>/` and
`outputs/lacf_moe/4s/<fold>/<seed>/`. Preparation records are already present.
WA preserves domain-only sampling, weighted CE [9,1], batch96, Adam0.005,
ExponentialLR0.95, maximum100/patience5. MoE preserves domain/class sampling,
detection BCE, batch132, AdamW0.0003/weight decay0.0001, constant LR,
maximum30/patience5. These are each method's original head settings; they are
not identical optimization recipes. Both use the same frozen features and
actual BF16 final scores with sensitive calculations in FP32.


Full-recording frozen WavLM evaluation (owner authorized21November):
`scripts/feature_cache/evaluate_wavlm_full.py`. The owner explicitly chose
complete recordings for testing. Training/checkpoint selection/calibration
remain based on the centered4s source cache; no recalibration is performed.
This duration difference is disclosed in every evaluation configuration.
Fresh full cached source-score parity and a source-only encoder/cache parity
and full-length stress check precede target access. Native batch1, no waveform
padding, truncation, skipping or precision fallback;16workers/prefetch2/pinned
loading and CPU2. Full-recording13x768FP32 WavLM target features, canonical
metadata and hashes are retained under
`outputs/frozen_features/wavlm_base_plus_full/targets/<domain>/<split>/`.
They are distinct from the4s and10s feature banks; no CLAP encoder runs.
`iter_target_cache` verifies hashes, canonical labels/counts and complete
physical intervals for later reuse. Results/scores/calibration/95%conditional
bootstrap CIs are under `outputs/wavlm_wa_frozen_base_plus/4s/evaluations/`.
No resume/overwrite or automatic retry. Existing historical outputs preserved.


Matched centered4s WavLM/MoE evaluation (owner decision21November):
`scripts/feature_cache/evaluate_4s.py` waits for verified completion of all four
MoE source fits, verifies all eight selected models and full source scores,
then checks both frozen encoders against2048 cached source-dev examples before
any target access. Saves one common centered4s dual-encoder target cache under
`outputs/frozen_features/4s_targets/` and separate results under each family's
`4s/evaluations_center4s/<fold>/1234/`. Native head batches96/132 retained;
encoderbatch16/workers16/prefetch2/pinnedmemory/CPU2. Original full-recording
WavLM results remain separate. Target features cannot replace full/10s banks.
Stored95%conditional bootstrap intervals use1000resamples/seed2026. No target
choice changes training, calibration, architecture or hyperparameters.


Two/four-expert4s source training (owner request21November):
`python -m scripts.lacf_moe.train_experts_4s` reuses the existing verified4s
fitter without changing active source files. Eight fresh F1--F4/seed1234 fits,
ordered by fold then two/four experts, share each loaded fold's six source
partitions. Two experts split R0--R5/R6--R12 (865897parameters); four reuse
the existing R0--R3/R4--R6/R7--R9/R10--R12 model (1068779parameters).
Batch132/BCE/domain-class sampling and all optimization/precision settings
remain unchanged. Each fit includes discarded GPU/source reload checks and
selected full-source verification. Outputs `outputs/lacf_moe/4s/two_experts/`
and `four_experts/`; progress at `4s/expert_counts_launch/`. The21November request authorized training only; the23November request
authorizes cached evaluation below.


Two/four-expert4s evaluation (owner request23November):
`python -m scripts.lacf_moe.evaluate_experts_4s` scores eight completed seed1234
checkpoints sequentially using existing `outputs/frozen_features/4s_targets/`
features. No encoder execution or extraction. Successful producers, strict
checkpoint/source/calibration identity and fresh full-source parity gate target
access. Original canonical/crop/revision/payload checks remain mandatory.
BF16 scores/headbatch132/shared raw-z1/5/10 metrics and1000conditional bootstrap
resamples remain unchanged. Results append under each
`outputs/lacf_moe/4s/{two_experts,four_experts}/evaluations_center4s/<fold>/1234/`;
progress/logs at `4s/expert_counts_evaluation_launch/`. CPU2/workers0/1GiB
allocatorcap/2GiB minimumfree/current-fold source-dev only/RAMreserve12GiB.
Existing outputs refused; no retry/resume/overwrite or interference with jobs.
