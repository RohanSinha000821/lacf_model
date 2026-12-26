"""Paper IDs are explicit: A1=historical A3, A4=historical B1, A7=new JS scalar."""
from dataclasses import replace

import torch
from torch import nn

from audio_deepfake_detection.lacf.model import LACFLoss, RelationFeatures, relation_classifier
from audio_deepfake_detection.lacf_moe.model import LACFMoE
from audio_deepfake_detection.experiments.lacf_moe_ablations.model import Ablation
from audio_deepfake_detection.experiments.lacf_moe_ablations.additional_model import AdditionalAblation

STUDY = 'lacf_moe_seed_robustness'
MODELS = ('LACF', 'A1', 'A4', 'A7')
SEEDS = (1234, 42, 2026)
PARAMETERS = dict(LACF=967338, A1=965556, A4=998820, A7=965092)
INPUTS = dict(LACF='concat', A1='weighted', A4='weighted', A7='concat')
HISTORICAL = dict(LACF='full three-expert LACF-MoE', A1='A3_wavlm_anchors', A4='B1_wavlm_embedding', A7=None)


class JSOnly(LACFMoE):
    """Both branches/anchors remain; only JS reaches the BCE classifier."""
    def __init__(self, prototypes):
        super().__init__(prototypes)
        self.backend.config = replace(self.backend.config, feature_groups=('js',),
            semantic_loss=False, bonafide_loss=False, semantic_weight=0., bonafide_weight=0.)
        self.backend.fusion = RelationFeatures(('js',))
        self.backend.objective = LACFLoss(self.backend.config)
        original = self.backend.classifier
        with torch.random.fork_rng(devices=[]):
            self.backend.classifier = relation_classifier(1)
            self.backend.classifier[0] = nn.Identity()  # LayerNorm(1) erases scalar JS.
            for index in range(4, len(original)):
                self.backend.classifier[index].load_state_dict(original[index].state_dict())

    def configuration(self):
        result = super().configuration()
        result.update(study=STUDY, paper_variant='A7', classifier_input='JS(pW,pC) only',
            classifier_dimension=1, first_classifier_normalization='identity; scalar preserved',
            classifier_normalization='LayerNorm64 only', trainable_parameters=PARAMETERS['A7'],
            objective='detection BCE only', auxiliary_js_loss=False,
            common_initialization='original fresh adapter/experts/router/head tail; input linear in isolated RNG')
        result['backend']['classifier_normalization'] = 'LayerNorm64 only; no LayerNorm1'
        return result


def factory(model, prototypes):
    if model == 'LACF': result = LACFMoE(prototypes)
    elif model == 'A1': result = Ablation('A3', prototypes)
    elif model == 'A4': result = AdditionalAblation('B1', prototypes)
    elif model == 'A7': result = JSOnly(prototypes)
    else: raise ValueError('Only LACF/paper A1/A4/A7 are authorized')
    if sum(p.numel() for p in result.parameters() if p.requires_grad) != PARAMETERS[model]:
        raise ValueError('Trainable parameter inventory changed')
    return result


def fresh_cases(host, fold):
    if host not in ('ssh1', 'ssh2') or fold not in ('f1', 'f2', 'f3', 'f4'):
        raise ValueError('Unknown host/fold')
    cases = [(m, 42 if host == 'ssh1' else 2026) for m in MODELS]
    if host == 'ssh1': cases.append(('A7', 1234))
    return [(m, fold, s) for m, s in cases]
