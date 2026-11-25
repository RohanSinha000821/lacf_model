"""Real synthetic score/export parity and fail-closed queue dependencies."""

import json

import numpy as np
import pytest
import torch

from audio_deepfake_detection.lacf.model import unit_vectors
from audio_deepfake_detection.protocol import checkpoint_digest
from scripts.experiments.lacf_layer_average import run_all as queue
from scripts.experiments.lacf_layer_average import train as trainer
from scripts.feature_cache import evaluate_4s as matched
from scripts.feature_cache import train_heads_4s as core
from tests.shared.features.test_train_heads_4s import bank


def test_real_synthetic_selected_source_gate_and_cached_target_export(tmp_path, monkeypatch):
    from scripts import evaluate_scores
    torch.set_num_threads(2)
    family = tmp_path / 'family'
    monkeypatch.setattr(queue, 'FAMILY', family)
    source = tmp_path / 'source'
    source.mkdir()
    for filename in ['config.json', 'complete.json']:
        (source / filename).write_text('{}')
    b = bank()
    prototypes = unit_vectors(torch.randn(8, 512))
    np.save(source / 'prototypes.npy', prototypes.numpy())
    provenance = {'cache': str(source), 'config_sha256': checkpoint_digest(source / 'config.json'),
                  'completion_sha256': checkpoint_digest(source / 'complete.json')}
    run = family / 'f1/1234'
    with trainer.bindings():
        core.fit(b, prototypes, 'lacf_moe', 'f1', 1234, run, provenance, 'cpu', max_epochs=1)
    monkeypatch.setattr(matched, 'SOURCE', source)
    monkeypatch.setattr(matched, 'verify_cache_header', lambda *a: ({}, {}))
    monkeypatch.setattr(queue, 'guards', lambda: None)
    monkeypatch.setattr(queue, 'progress', lambda **k: None)
    monkeypatch.setattr(matched, 'load_local_model', lambda *a, **k: pytest.fail('Encoder executed'))
    expected = {f't{i}.wav': i % 2 for i in range(8)}

    def canonical(domain, split, *a, **k):
        return expected if split == 'test' else dict(zip(b[domain, 'dev'].ids, b[domain, 'dev'].labels.tolist()))

    monkeypatch.setattr(matched, 'canonical_score_labels', canonical)
    monkeypatch.setattr(evaluate_scores, 'canonical_score_labels', canonical)
    target = tmp_path / 'target'
    target.mkdir()
    (target / 'complete.json').write_text('{}')
    rng = np.random.default_rng(77)
    arrays = {'wavlm_layers': rng.normal(size=(8, 13, 768)).astype(np.float32),
              'clap_projected': rng.normal(size=(8, 512)).astype(np.float32)}
    monkeypatch.setattr(matched, 'iter_target', lambda *a: iter([(list(expected), arrays)]))
    original = matched.factory, matched.recipe, core.factory, core.recipe
    with queue.evaluation_bindings():
        model, config, done = matched.verify_training(queue.NAME, 'f1')
        validation = matched.verify_source_head(model, run, 'f1', config, b, 'cpu')
        assert validation['passed']
        predicted = matched.score_arrays(model, arrays, config, 'cpu')
        matched.evaluate_case(queue.NAME, 'f1', (model, config, done, validation), target,
                              device='cpu', bootstrap_resamples=3)
        path = run / 'source_dev_asv2019.csv'
        path.write_text(path.read_text() + '\n')
        with pytest.raises(ValueError, match='Source score changed'):
            matched.verify_training(queue.NAME, 'f1')
    assert original == (matched.factory, matched.recipe, core.factory, core.recipe)
    output = family / 'evaluations_center4s/f1/1234'
    report = json.loads((output / 'metrics.json').read_text())
    assert len(report['confidence_intervals']['intervals']) == 20
    _, exported = matched.read_score_csv(output / 'target_scores.csv', 'speechfake', expected_labels=expected)
    assert np.array_equal(exported, predicted)


def test_failed_target_cache_producer_and_incomplete_training_block_evaluation(tmp_path, monkeypatch):
    monkeypatch.setattr(queue, 'TARGET_PRODUCER', tmp_path)
    (tmp_path / 'exit.json').write_text(json.dumps({'evaluator_exit': 1, 'logger_exit': 0, 'verified_complete': True}))
    with pytest.raises(ValueError, match='producer'):
        queue.verify_target_producer()
    monkeypatch.setattr(queue, 'LAUNCH', tmp_path)
    (tmp_path / 'training_complete.json').write_text(json.dumps({'target_access': False, 'completed_fits': 3, 'runs': []}))
    with pytest.raises(ValueError, match='Four source-only fits'):
        queue.verify_training_queue()


def test_training_failure_never_advances_to_later_fold_or_queue_completion(tmp_path, monkeypatch):
    monkeypatch.setattr(queue, 'LAUNCH', tmp_path / 'launch')
    queue.LAUNCH.mkdir()
    monkeypatch.setattr(queue, 'FAMILY', tmp_path / 'family')
    source = tmp_path / 'source'
    source.mkdir()
    for name in ['config.json', 'complete.json']:
        (source / name).write_text('{}')
    monkeypatch.setattr(core, 'CACHE', source)
    monkeypatch.setattr(queue, 'guards', lambda: None)
    monkeypatch.setattr(queue, 'select_bank', lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)
    calls = []

    def fit(bank, prototypes, name, fold, seed, output, *a, **k):
        calls.append(fold)
        if fold == 'f2':
            raise ValueError('source validation failed')
        done = {'target_access': False, 'full_source_scores_bit_exact': True,
                'selected_checkpoint_reloaded_and_source_verified': True,
                'best_epoch': 1, 'final_epoch': 1, 'best_macro_source_dev_eer': .1}
        output.mkdir(parents=True)
        (output / 'training_complete.json').write_text(json.dumps(done))
        return done

    monkeypatch.setattr(core, 'fit', fit)
    with pytest.raises(ValueError, match='source validation failed'):
        queue.run_training({}, unit_vectors(torch.randn(8, 512)))
    assert calls == ['f1', 'f2']
    assert not (queue.LAUNCH / 'training_complete.json').exists()


def test_evaluation_bindings_restore_after_failure():
    original = matched.factory, matched.recipe, core.factory, core.recipe
    with pytest.raises(RuntimeError):
        with queue.evaluation_bindings():
            raise RuntimeError('failure')
    assert original == (matched.factory, matched.recipe, core.factory, core.recipe)
