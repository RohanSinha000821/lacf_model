"""Ten-second selected-model gates and real synthetic cached score/CI export."""

import hashlib
import json

import numpy as np
import pytest
import torch

from audio_deepfake_detection.lacf.model import unit_vectors
from audio_deepfake_detection.protocol import checkpoint_digest
from scripts.experiments.lacf_layer_average import evaluate_10s as runner
from scripts.experiments.lacf_layer_average import train_10s as trainer
from scripts.feature_cache import train_heads_4s as core
from tests.experiments.lacf_layer_average.test_ten_second import source_bank


@pytest.mark.parametrize('fail_source', [False, True])
def test_full_checkpoint_source_reload_target_scores_and_intervals(tmp_path, monkeypatch, fail_source):
    from scripts import evaluate_scores
    torch.set_num_threads(2)
    family = tmp_path / 'family'
    monkeypatch.setattr(runner, 'FAMILY', family)
    monkeypatch.setattr(runner, 'OUTPUT', family / 'evaluations')
    monkeypatch.setattr(runner, 'LAUNCH', family / 'evaluations/launch')
    runner.LAUNCH.mkdir(parents=True)
    monkeypatch.setattr(runner, 'guards', lambda **k: None)
    source = tmp_path / 'source'
    source.mkdir()
    for filename in ['config.json', 'complete.json', 'execution_accelerated.json']:
        (source / filename).write_text('{}')
    monkeypatch.setattr(runner, 'CACHE', source)
    b = source_bank()
    prototypes = unit_vectors(torch.randn(8, 512))
    provenance = {'cache': str(source), 'config_sha256': checkpoint_digest(source / 'config.json'),
                  'completion_sha256': checkpoint_digest(source / 'complete.json'),
                  'accelerated_execution_sha256': checkpoint_digest(source / 'execution_accelerated.json'),
                  'prototypes': {'prototype_bytes_sha256': hashlib.sha256(prototypes.numpy().tobytes()).hexdigest()}}
    run = family / 'f1/1234'
    with trainer.bindings():
        core.fit(b, prototypes, 'lacf_moe', 'f1', 1234, run, provenance, 'cpu', max_epochs=1)
    expected = {f't{i}.wav': i % 2 for i in range(8)}

    def canonical(domain, split, *a, **k):
        return expected if split == 'test' else dict(zip(b[domain, 'dev'].ids, b[domain, 'dev'].labels.tolist()))

    monkeypatch.setattr(runner, 'canonical_score_labels', canonical)
    monkeypatch.setattr(evaluate_scores, 'canonical_score_labels', canonical)
    target = tmp_path / 'target'
    features = target / 'target_features'
    features.mkdir(parents=True)
    (features / 'complete.json').write_text('{}')
    rng = np.random.default_rng(77)
    arrays = {'wavlm_layers': rng.normal(size=(8, 13, 768)).astype(np.float32),
              'clap_projected': rng.normal(size=(8, 512)).astype(np.float32)}

    def producer(*a):
        assert not fail_source, 'Target accessed after failed source gate'
        return target, features

    monkeypatch.setattr(runner.shared, 'verify_producer', producer)
    monkeypatch.setattr(runner.shared, 'f1_chunks', lambda *a: iter([(list(expected), arrays)]))
    if fail_source:
        def failed(*a, **k):
            raise ValueError('Fresh full source scores differ')
        monkeypatch.setattr(runner, 'source_reload', failed)
        with pytest.raises(ValueError, match='Fresh full source scores differ'):
            runner.evaluate_fold('f1', b, {'code_sha256': {}}, device='cpu', bootstrap_resamples=3)
        assert not (runner.OUTPUT / 'f1/1234').exists()
        return
    report = runner.evaluate_fold('f1', b, {'code_sha256': {}}, device='cpu', bootstrap_resamples=3)
    output = runner.OUTPUT / 'f1/1234'
    assert len(report['confidence_intervals']['intervals']) == 20
    assert report['model_family'] == 'lacf_layer_average_10s'
    assert report['inference']['encoder_execution'] is False
    model, config, done = runner.verify_training('f1')
    predicted = runner.score_arrays(model, arrays, config, 'cpu')
    _, exported = runner.read_score_csv(output / 'target_scores.csv', 'speechfake', expected_labels=expected)
    assert np.array_equal(predicted, exported)
    assert checkpoint_digest(output / 'source_calibration.json') == done['source_calibration_sha256']
    with pytest.raises(FileExistsError):
        runner.evaluate_fold('f1', b, {}, device='cpu')
    p = run / 'source_dev_asv2019.csv'
    p.write_text(p.read_text() + '\n')
    with pytest.raises(ValueError, match='Source score changed'):
        runner.verify_training('f1')


def test_failed_producer_refuses_evaluation(tmp_path, monkeypatch):
    monkeypatch.setattr(trainer, 'LAUNCH', tmp_path)
    (tmp_path / 'exit.json').write_text(json.dumps({'trainer_exit': 1, 'logger_exit': 0, 'verified_complete': True}))
    (tmp_path / 'complete.json').write_text('{}')
    with pytest.raises(ValueError, match='Successful complete'):
        runner.verify_producer()
