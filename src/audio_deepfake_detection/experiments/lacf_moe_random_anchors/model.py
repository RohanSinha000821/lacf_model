"""Replace only the fixed shared anchors; retain the main BCE-only detector."""

import hashlib

import torch
from torch.nn import functional as F

from audio_deepfake_detection.lacf_moe.model import LACFMoE, TRAINABLE_PARAMETERS

STUDY = 'lacf_moe_random_anchors'
ANCHOR_SEEDS = {'RA1': 202601, 'RA2': 202602, 'RA3': 202603}
VARIANTS = tuple(ANCHOR_SEEDS)
NAMES = {key: f'random_bank_{seed}' for key, seed in ANCHOR_SEEDS.items()}
PARAMETERS = {key: TRAINABLE_PARAMETERS for key in VARIANTS}
FEATURE_INPUTS = {key: 'concat' for key in VARIANTS}
OBJECTIVE = 'detection BCE only'


def random_prototypes(variant):
    if variant not in ANCHOR_SEEDS:
        raise ValueError('Expected a predefined random bank RA1, RA2 or RA3')
    generator = torch.Generator(device='cpu').manual_seed(ANCHOR_SEEDS[variant])
    # The private generator must not consume model/dropout/sampling RNG state.
    with torch.autocast('cpu', enabled=False):
        values = torch.randn((8, 512), generator=generator, dtype=torch.float32)
        return F.normalize(values, dim=-1)


def prototype_digest(values):
    return hashlib.sha256(values.detach().float().cpu().contiguous().numpy().tobytes()).hexdigest()


class RandomAnchorMoE(LACFMoE):
    def __init__(self, variant, prototypes):
        expected = random_prototypes(variant)
        if not torch.equal(prototypes.detach().float().cpu(), expected):
            raise ValueError('Random prototype bank differs from the predefined draw')
        super().__init__(prototypes)
        self.variant = variant

    def configuration(self):
        config = super().configuration()
        config.pop('condition')
        labels = [f'random_anchor_{i}' for i in range(8)]
        # Random directions are not descriptions encoded by a text model.
        config['backend'].update(concepts=labels, templates=[],
            prototype_kind='fixed random Gaussian unit vectors', text_encoder_used=False)
        config.update(study=STUDY, variant=self.variant, name=NAMES[self.variant],
            objective=OBJECTIVE, anchor_seed=ANCHOR_SEEDS[self.variant], training_seed=1234,
            prototype_shape=[8, 512], prototype_dtype='float32',
            prototype_bytes_sha256=prototype_digest(self.backend.prototypes),
            prototype_generation='independent N(0,1) coordinates; FP32 row L2 normalization once',
            prototypes_shared_across_branches=True, prototypes_shared_across_folds=True,
            prototypes_frozen=True, prototype_selection='predefined seeds; no resampling or target selection',
            semantic_loss=False, semantic_weight=0, bonafide_loss=False, bonafide_weight=0,
            original_index_partition='indices0:3/3:8 retained only as bookkeeping; no semantic supervision',
            common_initialization='identical to freshly seeded main BCE-only LACF-MoE except prototype buffer',
            score_precision='BF16 autocast scalar logit exported float32; sensitive FP32',
            comparison_limits='random versus semantic banks also differ in geometry; one training seed',
        )
        return config


def build_model(variant, prototypes):
    return RandomAnchorMoE(variant, prototypes)
