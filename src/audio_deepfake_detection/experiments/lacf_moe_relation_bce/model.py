"""B7/B8 retain the original branches and change only classifier features."""

from dataclasses import replace

import torch

from audio_deepfake_detection.lacf.model import LACFLoss, RelationFeatures, relation_classifier
from audio_deepfake_detection.lacf_moe.model import LACFMoE

STUDY = 'lacf_moe_relation_bce'
NAMES = {'B7': 'anchor_pair_js', 'B8': 'anchor_pair_entropies'}
VARIANTS = tuple(NAMES)
GROUPS = {'B7': ('p_w', 'p_c', 'js'), 'B8': ('p_w', 'p_c', 'entropy_w', 'entropy_c')}
DIMENSIONS = {'B7': 17, 'B8': 18}
PARAMETERS = {'B7': 966150, 'B8': 966216}
FEATURE_INPUTS = {v: 'concat' for v in VARIANTS}


class BCERelationAblation(LACFMoE):
    def __init__(self, variant, prototypes):
        if variant not in VARIANTS:
            raise ValueError('Only missing BCE-only controls B7/B8 are authorized')
        super().__init__(prototypes)
        self.variant = variant
        self.backend.config = replace(self.backend.config, feature_groups=GROUPS[variant],
            semantic_loss=False, bonafide_loss=False, semantic_weight=0., bonafide_weight=0.)
        self.backend.fusion = RelationFeatures(GROUPS[variant])
        self.backend.objective = LACFLoss(self.backend.config)
        original = self.backend.classifier
        with torch.random.fork_rng(devices=[]):
            self.backend.classifier = relation_classifier(DIMENSIONS[variant])
            for index in range(4, len(original)):
                self.backend.classifier[index].load_state_dict(original[index].state_dict())
        if sum(p.numel() for p in self.parameters()) != PARAMETERS[variant]:
            raise ValueError('BCE relation parameter inventory changed')

    def configuration(self):
        result = super().configuration()
        result.pop('condition')
        result.update(study=STUDY, variant=self.variant, name=NAMES[self.variant],
            objective='detection BCE only', relation_dimension=DIMENSIONS[self.variant],
            feature_groups=list(GROUPS[self.variant]), trainable_parameters=PARAMETERS[self.variant],
            semantic_loss=False, semantic_weight=0., bonafide_loss=False, bonafide_weight=0.,
            js_feature_is_not_auxiliary_loss=True,
            common_initialization='same fresh main/B3 adapter, experts, router and head tail; new input in isolated RNG')
        return result


def build_model(variant, prototypes):
    return BCERelationAblation(variant, prototypes)
