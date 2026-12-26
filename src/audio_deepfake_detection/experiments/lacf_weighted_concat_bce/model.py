"""Global learned softmax over 13 WavLM states, adapter, CLAP concat."""

import torch
from torch import nn

from audio_deepfake_detection.experiments.lacf_last_concat_bce.model import LastLayerConcat

STUDY = 'lacf_weighted_concat_bce'
VARIANTS = ('WC1',)
NAMES = {'WC1': 'weighted_layer_concat'}
FEATURE_INPUTS = {'WC1': 'concat'}
PARAMETERS = {'WC1': 726766}


class WeightedLayerConcat(LastLayerConcat):
    def __init__(self):
        super().__init__()
        self.layer_weights = nn.Parameter(torch.zeros(13))
        if sum(p.numel() for p in self.parameters()) != PARAMETERS['WC1']:
            raise ValueError('Weighted-layer concat parameter inventory changed')

    def forward(self, batch):
        layers = batch['wavlm']
        if layers.ndim != 3 or layers.shape[1:] != (13,768):
            raise ValueError('Expected all thirteen pooled WavLM states')
        with torch.autocast(layers.device.type, enabled=False):
            weights = self.layer_weights.float().softmax(0)
            pooled = (layers.float()*weights[None,:,None]).sum(1)
        return super().forward(dict(wavlm=pooled, clap=batch['clap']))

    def configuration(self):
        return {**super().configuration(), 'study':STUDY, 'variant':'WC1', 'name':NAMES['WC1'],
            'trainable_parameters':PARAMETERS['WC1'], 'last_layer_only':False,
            'wavlm':'13 cached raw validity-pooled states: projected frontend plus 12 Transformer outputs',
            'layer_fusion':'global learned 13-way FP32 softmax; zero initialized; FP32 weighted sum before adapter',
            'layer_weights_shared_across_recordings':True, 'learned_layer_parameters':13,
            'features':'[normalized adapted weighted WavLM512; normalized CLAP512]'}


def build_model(variant, prototypes=None):
    if variant not in VARIANTS:
        raise ValueError('Only the fixed WC1 weighted-layer concat condition is authorized')
    return WeightedLayerConcat()
