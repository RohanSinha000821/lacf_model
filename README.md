# Language-Anchored Cross-Feature Fusion

**LACF** detects speech deepfakes by comparing a speech representation and an audio–language representation against the same fixed text concepts. It combines frozen **WavLM Base+** and **CLAP** encoders with **967,338 trainable parameters**.

This repository accompanies *Language-Anchored Cross-Feature Fusion for Cross-Corpus Speech Deepfake Detection* by Rohan Sinha, Sushrut Patwardhan, Anil Kumar Sao and Raghavendra Ramachandra.

## Method

Both encoders process the same audio interval. WavLM contributes thirteen representations: its projected convolutional features and twelve Transformer outputs. Three residual experts process layer groups **0–3**, **4–7** and **8–12**. A recording-dependent router combines their outputs, and an adapter maps the result into CLAP's 512-dimensional embedding space.

The adapted WavLM embedding and the CLAP audio embedding are each scored against eight fixed CLAP text prototypes: three descriptions of bona fide speech and five descriptions of synthetic or converted speech. Softmax concept scores use temperature **0.07**.

```mermaid
flowchart LR
    A[Speech interval] --> W[Frozen WavLM Base+]
    A --> C[Frozen CLAP audio encoder]
    W --> E[Three layer experts and router]
    E --> D[512-D adapter]
    T[Eight fixed text prototypes] --> PW[WavLM concept distribution]
    T --> PC[CLAP concept distribution]
    D --> PW
    C --> PC
    PW --> R[35-D relation vector]
    PC --> R
    R --> H[Classifier]
    H --> S[Spoof score]
```

The classifier receives both eight-dimensional concept distributions, their absolute difference and element-wise product, their Jensen–Shannon divergence, and their two entropies. Its dimensions are **35 → 64 → 16 → 1**. Training uses **detection binary cross-entropy only**; JS divergence is an input feature, not an auxiliary loss.

| Component | Trainable parameters |
|---|---:|
| Three residual experts | 302,016 |
| Router | 3,843 |
| WavLM-to-CLAP adapter | 657,920 |
| Classifier | 3,559 |
| **Total** | **967,338** |

## Cross-corpus evaluation

Each fold trains on three corpora and evaluates on the held-out fourth corpus. Checkpoints are selected by equal-weight mean EER over the three source development sets. Thresholds are calibrated from source development scores.

| Fold | Held-out target | Source training recordings | Target recordings |
|---|---|---:|---:|
| F1 | SpeechFake test | 246,137 | 346,307 |
| F2 | CFAD unseen test | 907,345 | 21,000 |
| F3 | ASVspoof 5 eval | 763,388 | 680,774 |
| F4 | ASVspoof 2019 LA eval | 920,365 | 71,237 |

APCER is the proportion of spoof recordings accepted as bona fide; BPCER is the proportion of bona fide recordings rejected. ACER is their mean. The **1%, 5% and 10%** settings below refer to source APCER calibration, not the APCER achieved on the target.

### Results reported in the manuscript

Values are percentages, averaged equally over the four held-out corpora, using seed **1234**. Lower is better. The ACER columns use **transductive z-score transfer**: target scores are normalised using their own unlabelled mean and standard deviation. These are distinct from raw-score threshold transfer.

| Detector | ACER at source 1% APCER | ACER at source 5% APCER | ACER at source 10% APCER | EER |
|---|---:|---:|---:|---:|
| RawGAT-ST | 47.61 | 40.94 | 35.40 | 34.91 |
| AASIST | 46.30 | 37.27 | 35.83 | 34.16 |
| SAM-AASIST | 46.50 | 35.39 | 33.37 | 32.28 |
| SSL-Gating, last block | 37.53 | 27.51 | 22.76 | 20.41 |
| NSF-PINN, frozen-encoder adaptation | 36.09 | 27.58 | 25.88 | 21.87 |
| **LACF** | **31.43** | **20.94** | **21.18** | **20.40** |

LACF has the lowest mean ACER in this comparison. Its EER is nearly identical to last-block SSL-Gating. With raw source thresholds, LACF's mean ACER is **37.66%, 23.25% and 25.88%**; NSF-PINN is lower at the 10% setting. The transductive results therefore should not be interpreted as strict zero-shot threshold transfer.

Saved evaluation reports also include AUROC, APCER/BPCER, source thresholds and conditional 95% bootstrap intervals. The intervals use 1,000 class-stratified resamples with fixed model, source calibration and normalisation; they do not measure training-seed uncertainty. The manuscript's ablations are single-seed comparisons, and small differences should be interpreted accordingly.

## Training configuration

| Setting | LACF configuration |
|---|---|
| Encoders | Frozen WavLM Base+ and unfused CLAP HTS-AT |
| Audio | Common interval of up to 10 seconds; 16 kHz for WavLM, 48 kHz for CLAP |
| Training views | Centred interval plus two fixed random intervals per recording |
| Development/test view | Centred interval |
| Sampling | Equal source-domain and class probability, with replacement |
| Batch size | 132 |
| Optimiser | AdamW, learning rate `3e-4`, weight decay `1e-4` |
| Schedule | Constant learning rate |
| Stopping | Maximum 30 epochs; patience 5 on source macro EER |
| Precision | BF16 forward; sensitive operations in FP32 |
| Loss | Detection BCE |

Frozen features can be reused across detector-head experiments. The manuscript results use precomputed features with the fixed views above. The code also contains a matched-view raw-audio replication that recomputes the frozen encoders during training.

The SSL-Gating implementation trains **only the final XLS-R Transformer block and gating backend**: 15,241,090 trainable parameters. It uses up-to-20-second training crops and full-recording evaluation. This is a disclosed adaptation of the published method.

## Repository layout

```text
src/audio_deepfake_detection/
├── lacf_moe/        # Main three-expert LACF model
├── lacf/            # Shared concepts, relations, data and training utilities
├── sota/            # Comparison detectors, including last-block SSL-Gating
└── experiments/     # Ablations and controlled comparisons
scripts/             # Training, evaluation and feature preparation
tests/              # Model, data, metric and pipeline tests
```

The main model is [model.py](src/audio_deepfake_detection/lacf_moe/model.py). Training and evaluation code is under [scripts/lacf_moe](scripts/lacf_moe/); last-block SSL-Gating is implemented in [ssl_gating_last.py](src/audio_deepfake_detection/sota/ssl_gating_last.py).

Datasets, pretrained encoder weights, feature banks and experiment outputs are supplied separately and are not included in Git. Research documents, reference papers and machine-specific working notes remain local and ignored.

## Installation and tests

The project uses **Python 3.12** and `uv`. Dependencies pin PyTorch/torchaudio **2.8.0+cu126** and Transformers **4.57.6**.

```bash
uv sync --locked
source .venv/bin/activate
export PYTHONPATH="$PWD/src:$PWD"

# Run the CPU test suite without exposing CUDA.
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 pytest -q
```

Training and evaluation scripts use local dataset paths, encoder weights and feature manifests. The principal pretrained models are `microsoft/wavlm-base-plus`, `laion/clap-htsat-unfused` and, for SSL-Gating, `facebook/wav2vec2-xls-r-300m`.

With a trained LACF checkpoint, the detector head can be loaded as follows:

```python
import torch
from audio_deepfake_detection.lacf_moe.model import LACFMoE

checkpoint = torch.load(
    "outputs/lacf_moe/f1/1234/best.pt",
    map_location="cpu",
    weights_only=True,
)
state = checkpoint["model_state_dict"]
model = LACFMoE(state["backend.prototypes"])
model.load_state_dict(state, strict=True)
model.eval()
```

Its input dictionary contains pooled WavLM features of shape `[batch, 13, 768]` and CLAP projections of shape `[batch, 512]`. The `logit` output is a spoof score: higher values indicate spoof speech. Reproducing the reported scores also requires the recorded preprocessing and inference precision.

## Attribution

The comparison implementations retain their upstream licence notices. WavLM, CLAP and XLS-R weights retain their respective upstream terms; dataset access and licences are managed separately.
