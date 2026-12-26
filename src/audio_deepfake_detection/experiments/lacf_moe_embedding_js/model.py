"""Both auxiliary branches remain; classifier inputs contain no anchor features."""

from dataclasses import replace

import torch
from torch import nn

from audio_deepfake_detection.lacf.model import (
    CONCEPTS, TEMPLATES, LACFLoss, anchor_distribution, relation_classifier, unit_vectors,
)
from audio_deepfake_detection.lacf_moe.model import GROUPS, LACFMoE

STUDY = 'lacf_moe_embedding_js'
OBJECTIVE = 'detection BCE + 0.10 bona-fide JS'
NAMES = {'E1': 'wavlm_embedding', 'E2': 'clap_embedding', 'E3': 'embedding_concat'}
VARIANTS = tuple(NAMES)
DIMENSIONS = {'E1': 512, 'E2': 512, 'E3': 1024}
PARAMETERS = {'E1': 998820, 'E2': 998820, 'E3': 1032612}
FEATURE_INPUTS = {v: 'concat' for v in VARIANTS}  # Both views required by the loss.


class EmbeddingJS(nn.Module):
    def __init__(self, variant, prototypes):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError('Expected fixed embedding-JS control E1/E2/E3')
        reference = LACFMoE(prototypes)
        self.variant = variant
        self.layer_fusion = reference.layer_fusion
        self.backend = nn.Module()
        self.backend.adapter = reference.backend.adapter
        self.backend.register_buffer('prototypes', reference.backend.prototypes.clone())
        self.backend.objective = LACFLoss(replace(reference.backend.config,
            semantic_loss=False, semantic_weight=0., bonafide_loss=True, bonafide_weight=.10))
        with torch.random.fork_rng(devices=[]):
            self.backend.classifier = relation_classifier(DIMENSIONS[variant])
            for index in range(4, len(reference.backend.classifier)):
                self.backend.classifier[index].load_state_dict(reference.backend.classifier[index].state_dict())
        if sum(p.numel() for p in self.parameters()) != PARAMETERS[variant]:
            raise ValueError('Embedding-JS parameter inventory changed')

    @property
    def objective(self):
        return self.backend.objective

    def forward(self, batch):
        pooled, routing = self.layer_fusion(batch['wavlm'])
        v_w = unit_vectors(self.backend.adapter(pooled))
        v_c = unit_vectors(unit_vectors(batch['clap']))
        p_w = anchor_distribution(v_w, self.backend.prototypes, .07)
        p_c = anchor_distribution(v_c, self.backend.prototypes, .07)
        features = v_w if self.variant == 'E1' else v_c if self.variant == 'E2' else torch.cat((v_w, v_c), -1)
        return dict(v_w=v_w, v_c=v_c, p_w=p_w, p_c=p_c, routing=routing,
                    features=features, logit=self.backend.classifier(features).squeeze(-1))

    def configuration(self):
        return dict(study=STUDY, variant=self.variant, name=NAMES[self.variant], objective=OBJECTIVE,
            trainable_parameters=PARAMETERS[self.variant], classifier=[DIMENSIONS[self.variant], 64, 16, 1],
            classifier_input={'E1': 'normalized WavLM embedding', 'E2': 'normalized CLAP embedding',
                              'E3': 'concatenated normalized WavLM and CLAP embeddings'}[self.variant],
            relation_dimension=0, relation_features_computed=False, anchors_fed_to_classifier=False,
            both_audio_branches_retained=True, anchor_distributions_used_for_auxiliary_loss_only=True,
            semantic_loss=False, semantic_weight=0., bonafide_loss=True, bonafide_weight=.10,
            bonafide_definition='mean JS(p_W,p_C) on bona-fide samples; zero for all-spoof batches',
            backbone='original three-expert input-dependent WavLM layer MoE',
            expert_groups_half_open=[list(g) for g in GROUPS], adapter=[768,512,512],
            concepts=list(CONCEPTS), templates=list(TEMPLATES), temperature=.07,
            dropout=.2, classifier_normalization='pre_linear_first_two_layers',
            foundation_encoders_loaded=False, feature_inputs='concat', sensitive_dtype='float32',
            score_precision='reference BF16 autocast scalar logit, exported float32',
            common_initialization='original fresh adapter/experts/router/head tail; changed head input in isolated RNG',
            comparison_disclosure='classifier-input ablation; both branches remain for common JS supervision; '
                'CLAP is frozen, so E2 JS trains only the auxiliary WavLM path, not its classifier; '
                'not the earlier single-branch BCE control; prior target exposure; single seed')


def build_model(variant, prototypes):
    return EmbeddingJS(variant, prototypes)
