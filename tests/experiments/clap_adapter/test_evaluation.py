"""Adapter selected-checkpoint gates, every seed and real synthetic score/CI export."""

import hashlib
import json

import numpy as np
import pytest
import torch

from audio_deepfake_detection.lacf.model import unit_vectors
from audio_deepfake_detection.protocol import checkpoint_digest
from scripts.experiments.clap_adapter import evaluate as runner
from scripts.experiments.clap_adapter import train as trainer
from scripts.feature_cache import train_heads_4s as core
from tests.experiments.lacf_layer_average.test_ten_second import source_bank


@pytest.mark.parametrize('variant', trainer.VARIANTS)
@pytest.mark.parametrize('seed', trainer.SEEDS)
@pytest.mark.parametrize('fail_source', [False, True])
def test_full_checkpoint_source_reload_target_scores_and_intervals(tmp_path, monkeypatch, fail_source, variant, seed):
    from scripts import evaluate_scores
    torch.set_num_threads(2)
    family = tmp_path / 'family'
    monkeypatch.setattr(runner, 'FAMILY', family)
    monkeypatch.setattr(runner, 'OUTPUT', family / 'evaluations')
    monkeypatch.setattr(runner, 'LAUNCH', family / 'evaluations/launch')
    runner.LAUNCH.mkdir(parents=True)
    monkeypatch.setattr(runner, 'guards', lambda **k: None)
    monkeypatch.setattr(runner, 'producer_ready', lambda *a: True)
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
    run = family / variant / 'f1' / str(seed)
    with trainer.bindings(variant):
        core.fit(b, prototypes, 'lacf_moe', 'f1', seed, run, provenance, 'cpu', max_epochs=1)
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
            runner.evaluate_fold(variant, 'f1', seed, b, {'code_sha256': {}}, device='cpu', bootstrap_resamples=3)
        assert not (runner.OUTPUT / variant / 'f1' / str(seed)).exists()
        return
    report = runner.evaluate_fold(variant, 'f1', seed, b, {'code_sha256': {}}, device='cpu', bootstrap_resamples=3)
    output = runner.OUTPUT / variant / 'f1' / str(seed)
    assert len(report['confidence_intervals']['intervals']) == 20
    assert report['model_family'] == 'lacf_moe_clap_adapter'
    assert report['inference']['encoder_execution'] is False
    model, config, done = runner.verify_training(variant, 'f1', seed)
    predicted = runner.score_arrays(model, arrays, config, 'cpu')
    _, exported = runner.read_score_csv(output / 'target_scores.csv', 'speechfake', expected_labels=expected)
    assert np.array_equal(predicted, exported)
    assert checkpoint_digest(output / 'source_calibration.json') == done['source_calibration_sha256']
    with pytest.raises(FileExistsError):
        runner.evaluate_fold(variant, 'f1', seed, b, {}, device='cpu')
    p = run / 'source_dev_asv2019.csv'
    p.write_text(p.read_text() + '\n')
    with pytest.raises(ValueError, match='Source score changed'):
        runner.verify_training(variant, 'f1', seed)


def test_producer_published_completion_binding_and_pending_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, 'FAMILY', tmp_path)
    launch = tmp_path / 'launch/a'
    launch.mkdir(parents=True)
    (launch / 'source_guards.json').write_text('{}')
    (launch / 'started.json').write_text(json.dumps({'pid': 123}))
    monkeypatch.setattr(runner.os, 'kill', lambda *args: None)
    assert runner.producer_ready('clap_adapter', 'f1', 1234) is False
    (launch / 'exit_code').write_text('1')
    with pytest.raises(RuntimeError, match='exited without'):
        runner.producer_ready('clap_adapter', 'f1', 1234)
    run = tmp_path / 'clap_adapter/f1/1234'
    run.mkdir(parents=True)
    (run / 'training_complete.json').write_text('{}')
    item = {'variant': 'clap_adapter', 'fold': 'f1', 'seed': 1234,
            'completion_sha256': checkpoint_digest(run / 'training_complete.json')}
    (launch / 'status.json').write_text(json.dumps({'runs': [item]}))
    assert runner.producer_ready('clap_adapter', 'f1', 1234)
    (run / 'training_complete.json').write_text('{"changed":true}')
    with pytest.raises(ValueError, match='completion changed'):
        runner.producer_ready('clap_adapter', 'f1', 1234)


def test_reject_unknown_variant_and_seed_before_access():
    with pytest.raises(ValueError, match='Unknown'):
        runner.verify_training('unknown', 'f1', 1234)
    with pytest.raises(ValueError, match='Unknown'):
        runner.verify_training('clap_adapter', 'f1', 9999)
