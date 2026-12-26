"""Manuscript A7: the original 17-D [pW,pC,JS] BCE-only detector."""
from audio_deepfake_detection.experiments.lacf_moe_relation_bce.model import BCERelationAblation
STUDY = 'lacf_paper_a7_robustness'
MODELS = ('A7',)
SEEDS = (1234, 42, 2026)
PARAMETERS = {'A7': 966150}
INPUTS = {'A7': 'concat'}
HISTORICAL = {'A7': 'B7_anchor_pair_js; manuscript A7, [pW,pC,JS], 17-D'}

def factory(model, prototypes):
    if model != 'A7':raise ValueError('Only manuscript A7 is authorized')
    return BCERelationAblation('B7', prototypes)

def fresh_cases(host, fold):
    if host not in ('ssh1','ssh2') or fold not in ('f1','f2','f3','f4'):
        raise ValueError('Unknown host/fold')
    return [('A7', fold, 42 if host == 'ssh1' else 2026)]
