"""LACF with global layer averaging in place of the three-expert MoE."""

import torch
from torch import nn

from audio_deepfake_detection.lacf.ablations import RelationAblation
from audio_deepfake_detection.lacf.model import ComponentConfig, LACFLoss

TRAINABLE_PARAMETERS = 661_492


class LearnedLayerAverage(nn.Module):
    """Thirteen global softmax weights; no experts or recording-dependent gate."""

    def __init__(self):
        super().__init__()
        self.layer_weights = nn.Parameter(torch.zeros(13))

    def forward(self, layers):
        if layers.ndim != 3 or layers.shape[1:] != (13, 768):
            raise ValueError('Expected cached WavLM Base+ layers [B,13,768]')
        with torch.autocast(layers.device.type, enabled=False):
            weights = self.layer_weights.float().softmax(0)
            pooled = (layers.float() * weights[None, :, None]).sum(1)
        return pooled, weights


class LACFLayerAverage(nn.Module):
    def __init__(self, prototypes):
        super().__init__()
        # Same construction order as LACFMoE preserves its backend initialization.
        self.backend = RelationAblation('A9', prototypes)
        self.backend.config = ComponentConfig(
            semantic_loss=False, bonafide_loss=False,
            semantic_weight=0, bonafide_weight=0,
        )
        self.backend.objective = LACFLoss(self.backend.config)
        self.layer_fusion = LearnedLayerAverage()
        if sum(p.numel() for p in self.parameters()) != TRAINABLE_PARAMETERS:
            raise ValueError('LACF layer-average parameter inventory changed')

    @property
    def objective(self):
        return self.backend.objective

    def forward(self, batch):
        pooled, weights = self.layer_fusion(batch['wavlm'])
        return {
            **self.backend({'wavlm': pooled, 'clap': batch['clap']}),
            'layer_weights': weights,
        }

    def configuration(self):
        backend = self.backend.configuration()
        del backend['variant']
        backend['wavlm_features'] = (
            '13 cached raw validity-mask-pooled representations; '
            'global learned softmax layer average before unchanged adapter'
        )
        return {
            'condition': 'lacf_layer_average',
            'backend': backend,
            'fusion': '13 global trainable softmax layer weights; uniform initialization',
            'fusion_input_shape': [13, 768],
            'fusion_output_dim': 768,
            'foundation_encoders_loaded': False,
            'objective': 'detection BCE only',
            'trainable_parameters': TRAINABLE_PARAMETERS,
        }
