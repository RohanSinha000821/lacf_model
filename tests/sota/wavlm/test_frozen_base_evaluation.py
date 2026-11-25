"""Frozen Base evaluation identity, dependency/resource and export gates."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from audio_deepfake_detection.protocol import FOLDS, checkpoint_digest
from audio_deepfake_detection.sota.wavlm_wa_frozen_base import FrozenWavLMBaseWA
from scripts.wavlm_frozen_base import common as c, train, evaluate as evaluator


def head():
    model = FrozenWavLMBaseWA.__new__(FrozenWavLMBaseWA)
    nn.Module.__init__(model)
    model.wavlm = nn.Identity()
    model.layer_weights = nn.Parameter(torch.zeros(13))
    model.classifier = nn.Linear(768, 2)
    return model


@pytest.fixture
def completed(tmp_path, monkeypatch):
    torch.set_num_threads(2)
    monkeypatch.setattr(c, 'FAMILY', tmp_path / 'family')
    monkeypatch.setattr(c, 'LAUNCH', tmp_path / 'training_launch')
    monkeypatch.setattr(c, 'CACHE', tmp_path / 'source_cache')
    monkeypatch.setattr(c, 'ROOT', tmp_path)
    c.LAUNCH.mkdir()
    c.CACHE.mkdir()
    monkeypatch.setattr(c, 'guards', lambda: None)
    monkeypatch.setattr(c, 'weights', lambda: {'config.json': 'a' * 64, 'pytorch_model.bin': 'b' * 64})
    c.save_json(c.LAUNCH / 'source_guards.json', {})
    c.save_json(c.LAUNCH / 'source_validation.json', {'passed': True, 'probe_weights_discarded': True})
    rng = np.random.default_rng(1)
    bank = {d: (rng.normal(size=(4, 13, 768)).astype(np.float32),
                [[f'{i}.wav', i % 2] for i in range(4)], f'cache_{d}') for d in FOLDS['f1']['sources']}
    c.save_json(c.CACHE / 'complete.json', {'schema': c.SCHEMA, 'pretrained_sha256': c.weights(),
                                           'domains': {d: data[2] for d, data in bank.items()}})
    c.save_json(c.LAUNCH / 'source_cache_complete.json', {'producer_exit': 0,
                'completion_sha256': checkpoint_digest(c.CACHE / 'complete.json')})
    monkeypatch.setattr(c, 'source_features', lambda d: bank[d])
    monkeypatch.setattr(evaluator, 'FrozenWavLMBaseWA', head)
    monkeypatch.setattr(train, 'train_epoch', lambda *a: (.1, 0))
    model = head()
    config = {**train.recipe(), 'fold': 'f1', 'seed': 1234, 'sources': list(bank),
              'excluded_target': FOLDS['f1']['target'], 'model': model.configuration(),
              'source_cache': str(c.CACHE), 'source_cache_sha256': {d: data[2] for d, data in bank.items()},
              'pretrained_sha256': c.weights(), 'code_sha256': {},
              'source_validation_sha256': checkpoint_digest(c.LAUNCH / 'source_validation.json')}
    run = c.FAMILY / 'f1/1234'
    done = train.fit(model, [], bank, 'f1', run, config, 'cpu', max_epochs=1)
    return bank, run, done


def test_completed_sparse_selected_head_and_source_gate_tamper(completed):
    bank, run, done = completed
    model, config, checked, loaded = evaluator.verify_training('f1')
    assert checked == done
    scores, _ = train.source_scores(model, loaded, 'cpu')
    assert set(scores) == set(FOLDS['f1']['sources'])
    path = run / 'source_dev_asv2019.csv'
    path.write_text(path.read_text() + '\n')
    with pytest.raises(ValueError, match='Training source scores changed'):
        evaluator.verify_training('f1')


def test_failed_dependency_and_pending_cpu_wait_never_initialize_cuda(tmp_path, monkeypatch):
    monkeypatch.setattr(c, 'LAUNCH', tmp_path)
    c.save_json(tmp_path / 'exit.json', {'queue_exit': 1, 'logger_exit': 0, 'verified_complete': True})
    with pytest.raises(RuntimeError, match='producer failed'):
        evaluator.producer_status()
    monkeypatch.setattr(evaluator, 'producer_status', lambda: {'completed': []})
    monkeypatch.setattr(evaluator, 'guards', lambda: None)
    monkeypatch.setattr(evaluator, 'progress', lambda **k: None)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: pytest.fail('CUDA during dependency wait'))
    monkeypatch.setattr(evaluator.time, 'sleep', lambda *a: (_ for _ in ()).throw(RuntimeError('pending')))
    with pytest.raises(RuntimeError, match='pending'):
        evaluator.wait_training('f4')


def test_resource_reservation_accounts_for_possible_training_launch():
    state = {'pending': ['f4'], 'running': {'f3': 77}, 'worker_allocator_budget_gib': 9}
    assert evaluator.resource_requirement(state, {77: 8.3}) == pytest.approx(27.1)
    state['pending'] = []
    assert evaluator.resource_requirement(state, {77: 8.3}) == pytest.approx(17.4)
    assert evaluator.resource_requirement({'pending': [], 'running': {}}, {}) == 16


def test_failed_source_gate_never_reads_targets(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluator, 'read_dataset', lambda *a: pytest.fail('Target accessed'))
    with pytest.raises(ValueError, match='Passed source validation'):
        list(evaluator.target_rows(None, 'f1', {'passed': False}, device='cpu'))
    with pytest.raises(ValueError, match='Failed source gate'):
        evaluator.evaluate_case(None, {}, {}, 'f1', {'passed': False}, device='cpu')


def test_source_direct_feature_and_score_checks(completed, monkeypatch):
    bank, run, done = completed
    model, _, _, _ = evaluator.verify_training('f1')
    records = {d: [(f'{d}/{i}.wav', i % 2) for i in range(4)] for d in bank}
    monkeypatch.setattr(evaluator, 'read_dataset', lambda d, *a: records[d])
    checks = {'splits': {f'{d}/dev': {'longest': [10., records[d][1][0], 1]} for d in bank}}
    path = c.ROOT / 'docs/local/lacf_part2_20261008/source_checks.json'
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(checks))

    class Audio:
        def __init__(self, rows, **kwargs):
            self.rows = rows

        def __getitem__(self, index):
            name, label = self.rows[index]
            domain, identifier = name.split('/')
            values = torch.from_numpy(bank[domain][0][int(identifier.split('.')[0])]).flatten()
            return values, torch.ones_like(values, dtype=torch.bool), label

    monkeypatch.setattr(evaluator, 'WavLMDataset', Audio)
    model.pooled_layers = lambda waves, masks: waves.reshape(-1, 13, 768)
    proof = evaluator.source_validation(model, 'f1', bank, 'cpu')
    assert proof['passed'] and proof['full_source_score_bit_exact']
    assert len(proof['raw_source_checks']) == 7
    assert proof['target_access'] is False


def test_actual_common_metrics_and_score_precision_exports(completed, tmp_path, monkeypatch):
    from scripts import evaluate_scores
    bank, run, done = completed
    model, config, _, _ = evaluator.verify_training('f1')
    monkeypatch.setattr(evaluator, 'OUTPUT', tmp_path / 'evaluations')
    monkeypatch.setattr(evaluator, 'LAUNCH', tmp_path / 'evaluation_launch')
    monkeypatch.setattr(evaluator, 'TARGET_CACHE', tmp_path / 'targets')
    evaluator.LAUNCH.mkdir()
    c.save_json(evaluator.LAUNCH / 'source_guards.json', {})
    monkeypatch.setattr(evaluator, 'guards', lambda: None)
    monkeypatch.setattr(evaluator, 'progress', lambda **k: None)
    target = {f't{i}.wav': i % 2 for i in range(8)}

    def canonical(domain, split, *a, **k):
        return target if split == 'test' else dict(bank[domain][1])

    monkeypatch.setattr(evaluate_scores, 'canonical_score_labels', canonical)
    features = np.random.default_rng(2).normal(size=(8, 13, 768)).astype(np.float32)
    expected = []
    with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16):
        for row in features:
            logits = model.forward_features(torch.from_numpy(row[None]))
            assert logits.dtype == torch.bfloat16
            expected.append(float(model.spoof_score(logits).float().item()))

    def rows(*a, **k):
        directory = evaluator.TARGET_CACHE / 'speechfake/test'
        directory.mkdir(parents=True)
        c.save_json(directory / 'complete.json', {'schema': evaluator.SCHEMA})
        yield from ((key, 'speechfake', label, score)
                    for (key, label), score in zip(target.items(), expected))

    monkeypatch.setattr(evaluator, 'target_rows', rows)
    report = evaluator.evaluate_case(model, config, done, 'f1', {'passed': True},
                                     device='cpu', bootstrap_resamples=3)
    output = evaluator.OUTPUT / 'f1/1234'
    assert len(report['confidence_intervals']['intervals']) == 20
    assert report['model_family'] == 'wavlm_wa_frozen_base'
    assert checkpoint_digest(output / 'source_calibration.json') == done['source_calibration_sha256']
    _, scores = evaluator.read_score_csv(output / 'target_scores.csv', 'speechfake', expected_labels=target)
    assert np.array_equal(scores, expected)
    assert c.read(output / 'evaluation_complete.json')['metrics_sha256'] == checkpoint_digest(output / 'metrics.json')
    with pytest.raises(FileExistsError):
        evaluator.evaluate_case(model, config, done, 'f1', {'passed': True}, device='cpu', bootstrap_resamples=3)
