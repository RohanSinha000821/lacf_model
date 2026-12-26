"""Vary classifier inputs, keeping both branches and BCE + 0.10 BF-JS fixed."""

from dataclasses import replace

import torch

from audio_deepfake_detection.experiments.lacf_moe_ablations.loss_model import LossAblation
from audio_deepfake_detection.lacf.model import LACFLoss, RelationFeatures, relation_classifier
from audio_deepfake_detection.lacf_moe.model import LACFMoE

STUDY = 'lacf_moe_js_ablations'
OBJECTIVE = 'detection BCE + 0.10 bona-fide JS'
NAMES = {
    'R0': 'full_relations_reference',
    'R1': 'anchor_pair',
    'R2': 'anchor_pair_entropies',
    'R3': 'anchor_pair_js',
    'R4': 'agreement_difference',
}
VARIANTS = ('R1', 'R2', 'R3', 'R4')
GROUPS = {
    'R0': ('p_w', 'p_c', 'difference', 'agreement', 'js', 'entropy_w', 'entropy_c'),
    'R1': ('p_w', 'p_c'),
    'R2': ('p_w', 'p_c', 'entropy_w', 'entropy_c'),
    'R3': ('p_w', 'p_c', 'js'),
    'R4': ('p_w', 'p_c', 'difference', 'agreement'),
}
DIMENSIONS = {'R0': 35, 'R1': 16, 'R2': 18, 'R3': 17, 'R4': 32}
PARAMETERS = {key: 967338 - 66 * (35 - dim) for key, dim in DIMENSIONS.items()}
FEATURE_INPUTS = {key: 'concat' for key in NAMES}


class JSRelationAblation(LossAblation):
    def __init__(self, variant, prototypes):
        if variant not in NAMES:
            raise ValueError('Expected a fixed JS relation ablation R0-R4')
        # Preserve common freshly seeded weights and the historical C2 RNG state.
        super().__init__('C2', prototypes)
        self.variant = variant
        self.backend.config = replace(self.backend.config, feature_groups=GROUPS[variant])
        self.backend.fusion = RelationFeatures(GROUPS[variant])
        self.backend.objective = LACFLoss(self.backend.config)
        if variant != 'R0':
            original = self.backend.classifier
            with torch.random.fork_rng(devices=[]):
                self.backend.classifier = relation_classifier(DIMENSIONS[variant])
                for index in range(4, len(original)):
                    self.backend.classifier[index].load_state_dict(original[index].state_dict())
        if sum(p.numel() for p in self.parameters()) != PARAMETERS[variant]:
            raise ValueError('JS relation ablation parameter inventory changed')

    def configuration(self):
        config = LACFMoE.configuration(self)
        config.pop('condition')
        config.update(
            study=STUDY, variant=self.variant, name=NAMES[self.variant],
            objective=OBJECTIVE, trainable_parameters=PARAMETERS[self.variant],
            feature_groups=list(GROUPS[self.variant]), relation_dimension=DIMENSIONS[self.variant],
            semantic_loss=False, semantic_weight=0.0, bonafide_loss=True, bonafide_weight=0.10,
            bonafide_definition='mean JS(p_W,p_C) on bona-fide samples; zero for all-spoof batches',
            js_feature_and_js_loss_independent=True,
            score_precision='BF16 autocast scalar logit exported as float32; sensitive FP32',
            common_initialization='same freshly seeded C2 adapter/experts/router/head tail; new head input in isolated RNG',
            foundation_encoders_loaded=False,
        )
        return config


def build_model(variant, prototypes):
    return JSRelationAblation(variant, prototypes)
