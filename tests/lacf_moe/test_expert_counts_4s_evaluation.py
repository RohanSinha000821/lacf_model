"""Fixed-checkpoint cached evaluation for the two/four-expert4s controls."""
import json

import numpy as np
import pytest
import torch

from audio_deepfake_detection.lacf.model import unit_vectors
from audio_deepfake_detection.protocol import checkpoint_digest
from scripts.feature_cache import evaluate_4s as matched
from scripts.feature_cache import train_heads_4s as core
from scripts.lacf_moe import evaluate_experts_4s as runner
from scripts.lacf_moe import train_experts_4s as trainer
from tests.shared.features.test_train_heads_4s import bank


@pytest.mark.parametrize('count', [2, 4])
def test_actual_checkpoint_source_parity_cached_scores_and_intervals(tmp_path, monkeypatch, count):
    from scripts import evaluate_scores
    monkeypatch.setattr(runner, 'FAMILY', tmp_path/'family')
    b = bank(); prototypes = unit_vectors(torch.randn(8, 512))
    family = runner.FAMILY/trainer.NAMES[count]; run = family/'f1/1234'
    source = tmp_path/'source'; source.mkdir()
    for filename in ['config.json', 'complete.json']:
        (source/filename).write_text('{}')
    np.save(source/'prototypes.npy', prototypes.numpy())
    provenance = {'cache': str(source), 'config_sha256': checkpoint_digest(source/'config.json'),
                  'completion_sha256': checkpoint_digest(source/'complete.json')}
    with trainer.bindings(count):
        done = core.fit(b, prototypes, 'lacf_moe', 'f1', 1234, run, provenance, 'cpu', max_epochs=1)
    monkeypatch.setattr(matched, 'SOURCE', source)
    monkeypatch.setattr(matched, 'verify_cache_header', lambda *a: ({}, {}))
    monkeypatch.setattr(runner, 'guards', lambda: None)
    monkeypatch.setattr(runner, 'progress', lambda **k: None)
    monkeypatch.setattr(matched, 'load_local_model', lambda *a, **k: pytest.fail('Encoder executed'))
    monkeypatch.setattr(matched, 'extract_target', lambda *a, **k: pytest.fail('Cache regenerated'))
    expected = {f't{i}.wav': i % 2 for i in range(8)}
    def canonical(domain, split, *a, **k):
        return expected if split == 'test' else dict(zip(b[domain, 'dev'].ids, b[domain, 'dev'].labels.tolist()))
    monkeypatch.setattr(matched, 'canonical_score_labels', canonical)
    monkeypatch.setattr(evaluate_scores, 'canonical_score_labels', canonical)
    directory = tmp_path/'target'; directory.mkdir()
    matched.save_json(directory/'complete.json', {'records': 8})
    rng = np.random.default_rng(77)
    arrays = {'wavlm_layers': rng.normal(size=(8, 13, 768)).astype(np.float32),
              'clap_projected': rng.normal(size=(8, 512)).astype(np.float32)}
    monkeypatch.setattr(matched, 'iter_target', lambda *a: iter([(list(expected), arrays)]))
    old = {key: getattr(matched, key) for key in ['factory', 'recipe', 'FAMILIES', 'EVALUATIONS', 'guards', 'progress']}
    with runner.bindings(count) as name:
        model, config, verified = matched.verify_training(name, 'f1')
        assert config['expert_count'] == count
        assert config['trainable_parameters'] == trainer.PARAMETERS[count]
        validation = matched.verify_source_head(model, run, 'f1', config, b, 'cpu')
        assert validation['passed'] and all(x['score_bit_exact'] for x in validation['checks'])
        scores = matched.score_arrays(model, arrays, config, 'cpu')
        matched.evaluate_case(name, 'f1', (model, config, verified, validation), directory,
                              device='cpu', bootstrap_resamples=3)
        p = run/'source_dev_asv2019.csv'; p.write_text(p.read_text()+'\n')
        with pytest.raises(ValueError, match='Source score changed'):
            matched.verify_training(name, 'f1')
    assert all(getattr(matched, key) is value for key, value in old.items())
    out = family/'evaluations_center4s/f1/1234'
    report = matched.read(out/'metrics.json')
    assert len(report['confidence_intervals']['intervals']) == 20
    assert checkpoint_digest(out/'source_calibration.json') == done['source_calibration_sha256']
    _, exported = matched.read_score_csv(out/'target_scores.csv', 'speechfake', expected_labels=expected)
    assert np.array_equal(exported, scores)
    assert matched.read(out/'score_manifest.json')['model_family'] == f'lacf_moe_{count}experts_4s_center4s'
    assert matched.read(out/'evaluation_complete.json')['metrics_sha256'] == checkpoint_digest(out/'metrics.json')


def test_bindings_restore_on_failure():
    old = matched.factory, matched.recipe, core.factory, core.recipe
    with pytest.raises(RuntimeError):
        with runner.bindings(2):
            raise RuntimeError('test')
    assert old == (matched.factory, matched.recipe, core.factory, core.recipe)
    with pytest.raises(ValueError):
        with runner.bindings(3):
            pass


def test_failed_producer_blocks_evaluation(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, 'PRODUCER', tmp_path)
    (tmp_path/'exit.json').write_text(json.dumps({'trainer_exit': 1, 'logger_exit': 0, 'verified_complete': True}))
    with pytest.raises(ValueError, match='Unsuccessful producer'):
        runner.verify_producers()
