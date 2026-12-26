"""Adapt CLAP before anchors; retain the main three-expert relation detector."""
import torch
from torch import nn

from audio_deepfake_detection.lacf.model import anchor_distribution, unit_vectors
from audio_deepfake_detection.lacf.precision import FP32LayerNorm
from audio_deepfake_detection.lacf_moe.model import LACFMoE

VARIANTS = ('clap_adapter', 'matched_wavlm_adapter')


class ResidualAdapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(FP32LayerNorm(512), nn.Linear(512, 128),
                                     nn.GELU(), nn.Linear(128, 512))
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, values):
        # Two normalizations at initialization, identical to the old CLAP path.
        base = unit_vectors(values)
        residual = self.network(base)
        with torch.autocast(values.device.type, enabled=False):
            return unit_vectors(base + residual.float())


class AdapterMoE(LACFMoE):
    def __init__(self, prototypes, variant):
        if variant not in VARIANTS:
            raise ValueError('Unknown cached adapter experiment')
        super().__init__(prototypes)
        self.variant = variant
        # Preserve identical parent initialization and shared initialization across controls.
        with torch.random.fork_rng(devices=[]):
            self.audio_adapter = ResidualAdapter()

    def forward(self, batch):
        pooled, routing = self.layer_fusion(batch['wavlm'])
        backend = self.backend
        v_w = unit_vectors(backend.adapter(pooled))
        # The control has the same parameters, but no dependence on CLAP audio.
        raw = batch['clap'] if self.variant == 'clap_adapter' else v_w
        v_c = self.audio_adapter(raw)
        views = {'z_w': pooled, 'v_w': v_w, 'v_c': v_c,
                 'p_w': anchor_distribution(v_w, backend.prototypes, backend.config.temperature),
                 'p_c': anchor_distribution(v_c, backend.prototypes, backend.config.temperature)}
        features = backend.fusion(views)
        return {**views, 'features': features, 'routing': routing,
                'logit': backend.classifier(features).squeeze(-1)}

    def configuration(self):
        config = super().configuration()
        config.update(condition=self.variant, experiment='cached CLAP representation adaptation',
                      audio_adapter='L2(x + Linear128,512(GELU(Linear512,128(LN512(x))))); x=L2(input)',
                      audio_adapter_initialization='last linear zero; initial CLAP path unchanged',
                      audio_adapter_parameters=sum(p.numel() for p in self.audio_adapter.parameters()),
                      trainable_parameters=sum(p.numel() for p in self.parameters()),
                      clap_audio_used=self.variant == 'clap_adapter',
                      control_limitation='WavLM substitute changes branch dependence as well as input modality',
                      encoders_executed=False)
        return config
