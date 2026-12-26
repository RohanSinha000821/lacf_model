"""Bind completed source fits to the actual feature set, loss, and exports."""

import json

import torch

from audio_deepfake_detection.experiments.lacf_moe_embedding_js import model as models
from scripts.experiments.lacf_moe_ablations import train as core


def verify_completion(run, fold, variant, expected_labels):
    done, digest = core.verify_completed_run(run, fold, 1234)
    config = core.read(run / 'config.json')
    if (done['study'] != models.STUDY or config['study'] != models.STUDY
            or done['variant'] != variant or config['variant'] != variant
            or config['seed_plan'] != [1234]
            or config['sources'] != list(core.FOLDS[fold]['sources'])
            or config['target_access'] is not False or done['target_access'] is not False
            or config['model']['objective'] != models.OBJECTIVE
            or config['model']['trainable_parameters'] != models.PARAMETERS[variant]
            or done['best_checkpoint_sha256'] != digest
            or done['selected_checkpoint_reloaded_and_source_verified'] is not True):
        raise ValueError('Embedding-JS ablation completion identity differs')
    for filename, field in (
        ('config.json', 'config_sha256'), ('metrics.json', 'metrics_sha256'),
        ('routing.json', 'routing_sha256'), ('source_calibration.json', 'calibration_sha256'),
    ):
        if core.checkpoint_digest(run / filename) != done[field]:
            raise ValueError('Completion artifact changed: ' + filename)
    state = torch.load(run / 'best.pt', map_location='cpu', weights_only=True)
    if (state['epoch'] != done['best_epoch'] or state['config_sha256'] != done['config_sha256']
            or state['source_dev'] != core.read(run / 'metrics.json')['source_dev']):
        raise ValueError('Selected checkpoint/config/source result differs')
    with torch.random.fork_rng(devices=[]):
        model = models.build_model(variant, state['model_state_dict']['backend.prototypes'])
        model.load_state_dict(state['model_state_dict'], strict=True)
        expected = model.configuration()
    if json.loads(json.dumps(expected)) != config['model']:
        raise ValueError('Embedding-JS ablation architecture or loss weights differ')
    inputs = {}
    for domain in core.FOLDS[fold]['sources']:
        filename = f'source_dev_{domain}.csv'
        if core.checkpoint_digest(run / filename) != done['source_scores_sha256'][filename]:
            raise ValueError('Source export changed')
        inputs[domain] = core.read_score_csv(run / filename, domain, expected_labels=expected_labels[domain])
    calibration = core.calibrate_source_scores(inputs)
    if calibration != core.read(run / 'source_calibration.json'):
        raise ValueError('Canonical source calibration differs')
    core.verify_source_macro(calibration['source_dev']['macro_eer'], done['best_macro_source_dev_eer'])
    manifest = core.read(run / 'score_manifest.json')
    if (manifest['study'] != models.STUDY or manifest['variant'] != variant
            or manifest['fold'] != fold or manifest['seed'] != 1234
            or manifest['sources'] != list(core.FOLDS[fold]['sources'])
            or manifest['target_access'] is not False or manifest['checkpoint_sha256'] != digest
            or manifest['training_completion_sha256'] != core.checkpoint_digest(run / 'training_complete.json')
            or manifest['score_sha256'] != done['source_scores_sha256']):
        raise ValueError('Source provenance manifest differs')
    return done
