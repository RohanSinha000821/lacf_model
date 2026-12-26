# RawGAT-ST-mul F1

Owner authorizes fresh F1 training on 5 December2026. Sources: ASV2019LA,
ASV5 and CFAD train/dev only. SpeechFake target remains unopened; no target
evaluation or further folds/seeds are queued.

Original: [Tak et al., ASVspoof2021](https://www.isca-archive.org/asvspoof_2021/tak21_asvspoof.pdf),
local `references/sota/RawGAT-ST.pdf`; official code revision
`e3b049f79b3cd9552e66f6d0ba844cbb9399c479`. Unmodified `model.py` lives in
`sota/rawgat_st_arch.py`, SHA256
`04bf93b29d9bcf842e3068bbb518b864cb7439eb8f8ace294544cfd36d2d4d0c`;
MIT terms in `sota/RAWGAT_ST_LICENSE`.

Keep the actual released two-CNN multiplication-fusion architecture,440810
registered trainables. Do not switch to the author's optional shared encoder.
The release constructs unused `conv_1` members and overwrites a residual BN
output with `conv1(x)`; retain these operations/state for reproduction rather
than silently changing the network. Registered trainables are not a claim that
every tensor receives a gradient. Fixed sinc filters are not learned parameters.
Fresh random initialization of all learned modules, no released ASV2019-trained
checkpoint: such initialization would violate the unseen-dataset F4 protocol.

Adapter changes: public logits[BF,spoof] and spoof score=logit1-logit0; the
released order is[spoof,BF]. Cache exact original fixed FP32 sinc coefficients
once as a nonpersistent buffer, preserving the original NumPy/Python random
frequency-mask draws, masking only in train mode. No feature/audio cache is
created. CPU numerical/gradient and actual-source GPU gates must pass before fit.

Native input:16kHz mono, first64600samples/repeat-short for BOTH train/dev, no
waveform normalization. The release uses the same first-segment transform;
we replace eager full-dataset loading with the existing exact native seek/read
helper and on-demand loaders. Other rates retain full-resample-then-crop. The
shared helper's internal `lhcc` branch has precisely this input policy; it does
not select an LHCC model or recipe. No random train crop or RawBoost is added.

Retain released batch10/FP32/Adam1e-4/wd1e-4/constant/max300 and channel
masking (`int(uniform(0,14))`, hence0--13channels). YAML lists AMSGrad but
released optimizer does not enable it; preserve actual Adam default off.
Project adaptations: seed1234, equal-domain/natural-class replacement draws,
strict equal-domain macro source-dev EER/ties earlier and patience5 instead
of released minimum dev loss. These choices are fixed without target results.
The paper's300maximum does not promise300epochs or fast convergence.

```bash
source activate.sh
export PYTHONPATH=src:. HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python scripts/rawgat_st/train.py --fold f1 --seed 1234 \
  --num-workers 16 --eval-workers 8 --prefetch-factor 2 --cpu-threads 2 \
  --gpu-memory-budget-gib 28
```

Do not duplicate an existing run. tmux `rawgat-st-f1` is the authorized producer;
outputs `outputs/rawgat_st/f1/1234/`, launch logs/guards/exit in sibling `launch/`.
Pinned memory, persistent loader workers and nonblocking transfers are enabled.
Allocator cap28GiB after30GiB free; preserve all other jobs/unused peak reserves
and at least12GiB availableRAM in the launcher. This is a safety ceiling, not a
measured memory claim. Full actual batch10 native source update and serialized
first/middle/last source reload precede discarded probe/loaders/RNG and a fresh
final model. No preflight weights initialize production.

Save best/last, history and15minute intermediate snapshots (not resumable).
Before completion, reconstruct a fresh selected model and reproduce ALL source
scores bit-exact; require current canonical source identity, CSV round-trip,
exact source1/5/10 raw/z calibration, manifest and runtime hashes. No target
results guide selection or tuning. Native duration/loss/sampling differences
versus frozen LACF remain disclosed; this is a classic end-to-end baseline,
not a frozen foundation-encoder comparison. Prior target exposure makes this
added comparison exploratory. Target exporter/P1 metrics need later separate
implementation and authorization. Stop on failure without automatic retry,
resume, overwrite, crop/precision fallback, new seeds/folds or Git publication.
