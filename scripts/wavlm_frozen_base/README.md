# Frozen WavLM-WA Base — original waveform policy

Official pinned `microsoft/wavlm-base` revision
`efa81aae7ff777e464159e0f877d54eac5b84f81`; no fine-tuned initialization.
The encoder remains frozen/eval with no forced frontend input gradients.
Only 13 softmax layer weights and the 768→2 classifier train: **1,551 parameters**.
This family is separate from the original fully fine-tuned Base and frozen Base+.

Training retains the original fresh random physical up-to4s crop **per visit**,
16kHz resampling, zero-padding to64000 with validity masks, batch96/accum1,
domain-only replacement sampling with natural class ratios, weighted CE[9,1],
Adam backend LR0.005, ExponentialLR0.95, maximum100/patience5, seed1234.
16 train workers, prefetch2, pinned memory/nonblocking GPU transfers, CPUthreads2.
No existing Base+ training feature bank is reused. Training still executes the
frozen Base encoder on every new crop; it is slower than cached-head training.

Full-recording source development uses native unpadded batch1. Since the encoder
is fixed, the new producer encodes each domain's complete source-dev recordings
once and caches the thirteen FP32 masked means. Every epoch still scores the
current trainable weights/classifier, at batch1, and selects strictly lowest
equal-domain macro source EER. Ties retain the earlier checkpoint.

Pooling before layer mixing permits reuse of the frozen features. This is
mathematically equivalent to the original frame-first linear mixture, but its
floating-point reduction order differs; bit-exact parity to the historical
fully fine-tuned implementation is not claimed. Frozen encoder eval mode also
disables dropout/layerdrop. Audio selection policy and backend architecture
are preserved. No processor waveform normalization is introduced.

The source GPU probe uses two real batch96 updates, verifies frozen gradients,
head/direct-feature/reload parity and a repeated full129.75s source recording.
Probe weights are discarded. It measures the per-worker training memory budget
before any final fold model is freshly initialized. Source-dev cache files and
canonical IDs/labels/weights are hash-bound and verified before use.
Selected full source scores must match the reloaded sparse head bit-for-bit;
source calibration/exports precede completion. Sparse checkpoints contain only
the trainable head, bound to the pinned encoder and code/cache provenance.

Owner instructs waiting for **layer-average LACF training and all its evaluations**
to finish successfully. The CPU-only scheduler then waits for16GiB freeGPU and
20GiB availableRAM before source validation/cache extraction (14GiB allocator
cap). After cache completion, it starts F1--F4 in parallel as permitted by the
measured training budget, pending reservations and current GPU/RAM headroom.
Other jobs are preserved. Failures stop later launches without automatic retry,
resume, smaller batches, cropping full dev audio or precision changes.

Outputs: `outputs/wavlm_wa_frozen_base/<fold>/1234/`.
Source-dev features: `outputs/frozen_features/wavlm_base_full_source_dev/`.
Queue/status/source guards/logs: `outputs/wavlm_wa_frozen_base/launch/`.
No target partitions are read by this training queue. Testing policy is full
recordings; target feature extraction and evaluation need a separate launch.
The existing Base+ full-recording target cache is not compatible with Base.
