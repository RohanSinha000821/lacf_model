"""Last WavLM layer → original adapter, concatenate CLAP; BCE only."""

import torch
from torch import nn

from audio_deepfake_detection.lacf.model import (
    ComponentConfig, LACFLoss, relation_classifier, unit_vectors, wavlm_adapter,
)

STUDY = 'lacf_last_concat_bce'
VARIANTS = ('LC1',)
NAMES = {'LC1': 'last_layer_concat'}
FEATURE_INPUTS = {'LC1': 'concat'}
PARAMETERS = {'LC1': 726753}


class LastLayerConcat(nn.Module):
    def __init__(self):
        super().__init__()
        self.adapter = wavlm_adapter()
        # Match the historical concat control's fresh adapter and head-tail
        # initialization, without constructing its layer MoE or anchor branch.
        reference_head = relation_classifier(35)
        with torch.random.fork_rng(devices=[]):
            self.classifier = relation_classifier(1024)
            for i in range(4, len(self.classifier)):
                self.classifier[i].load_state_dict(reference_head[i].state_dict())
        self.objective = LACFLoss(ComponentConfig(
            semantic_loss=False, bonafide_loss=False, semantic_weight=0, bonafide_weight=0))
        if sum(p.numel() for p in self.parameters()) != PARAMETERS['LC1']:
            raise ValueError('Final-layer concatenation parameter inventory changed')

    def forward(self, batch):
        wave, clap = batch['wavlm'], batch['clap']
        if wave.ndim != 2 or wave.shape[1] != 768 or clap.shape != (len(wave), 512):
            raise ValueError('Expected compact pooled WavLM LAST layer and CLAP projection')
        v_w = unit_vectors(self.adapter(wave))
        v_c = unit_vectors(unit_vectors(clap))
        features = torch.cat((v_w, v_c), dim=-1)
        return dict(v_w=v_w, v_c=v_c, features=features,
                    logit=self.classifier(features).squeeze(-1))

    def configuration(self):
        return dict(study=STUDY, variant='LC1', name=NAMES['LC1'],
            trainable_parameters=PARAMETERS['LC1'], foundation_encoders_loaded=False,
            wavlm='microsoft/wavlm-base-plus final Transformer layer (cache index12), validity mean pooled',
            clap='laion/clap-htsat-unfused projected audio embedding; original double FP32 L2',
            layer_fusion=None, layer_moe=False, adapter=[768,512,512],
            classifier=[1024,64,16,1], classifier_normalization='pre-linear first two layers',
            dropout=0.2, features='[normalized adapted last WavLM512; normalized CLAP512]',
            concepts=None, templates=None, relations=False,
            semantic_loss=False, bonafide_loss=False, semantic_weight=0, bonafide_weight=0,
            objective='detection BCE only', sensitive_dtype='float32',
            score_precision='reference BF16 autocast scalar logit, exported float32',
            feature_inputs='concat', last_layer_only=True)


def build_model(variant, prototypes=None):
    if variant not in VARIANTS:
        raise ValueError('Only the fixed LC1 final-layer concat condition is authorized')
    return LastLayerConcat()
