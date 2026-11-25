"""Unchanged native scores without feature retention, and safe F1 handoff gates."""

import json

import numpy as np
import pytest
import torch

from audio_deepfake_detection.protocol import checkpoint_digest
from scripts.wavlm_frozen_base import common as c, evaluate as original
from scripts.wavlm_frozen_base import evaluate_scores_only as scorer
from tests.sota.wavlm.test_frozen_base_evaluation import completed


def test_streaming_matches_original_scores_without_writing_features(completed, tmp_path, monkeypatch):
    _, _, _ = completed
    model, _, _, _ = original.verify_training('f1')
    arrays = np.random.default_rng(5).normal(size=(8, 13, 768)).astype(np.float32)
    records = [(f't{i}.wav', i % 2) for i in range(8)]
    expected = dict(records)
    for module in [original, scorer]:
        monkeypatch.setattr(module, 'guards', lambda: None)
        monkeypatch.setattr(module, 'read_dataset', lambda *a: records)
        monkeypatch.setattr(module, 'canonical_score_labels', lambda *a, **k: expected)
    monkeypatch.setattr(original, 'LAUNCH', tmp_path / 'old_launch')
    original.LAUNCH.mkdir()
    c.save_json(original.LAUNCH / 'source_validation_f1.json', {'passed': True})
    monkeypatch.setattr(original, 'TARGET_COUNTS', {'f1': 8})
    monkeypatch.setattr(original, 'TARGET_CACHE', tmp_path / 'old_cache')
    monkeypatch.setattr(original, 'WavLMDataset', lambda rows, **k: rows)

    def loader(*a, **k):
        return [(torch.from_numpy(row[None]).reshape(1, -1),
                 torch.ones((1, 13 * 768), dtype=torch.bool), torch.tensor([i % 2]))
                for i, row in enumerate(arrays)]

    monkeypatch.setattr(original, 'make_wavlm_eval_loader', loader)
    model.pooled_layers = lambda waves, masks: waves.reshape(-1, 13, 768)
    previous = list(original.target_rows(model, 'f1', {'passed': True}, device='cpu'))
    monkeypatch.setattr(original, 'TARGET_CACHE', tmp_path / 'scores_only_must_not_exist')
    monkeypatch.setattr(np.lib.format, 'open_memmap', lambda *a, **k: pytest.fail('Feature file opened'))
    current = list(scorer.target_rows(model, 'f1', {'passed': True}, device='cpu'))
    assert current == previous
    assert not original.TARGET_CACHE.exists()


def test_metrics_intervals_and_sources_preserved_without_cache_claim(completed, tmp_path, monkeypatch):
    from scripts import evaluate_scores
    bank, run, done = completed
    model, config, _, _ = original.verify_training('f1')
    monkeypatch.setattr(scorer, 'OUTPUT', tmp_path / 'evaluations')
    monkeypatch.setattr(scorer, 'LAUNCH', tmp_path / 'launch')
    scorer.LAUNCH.mkdir()
    c.save_json(scorer.LAUNCH / 'source_guards.json', {})
    monkeypatch.setattr(scorer, 'guards', lambda: None)
    monkeypatch.setattr(scorer, 'progress', lambda **k: None)
    expected = {f't{i}.wav': i % 2 for i in range(8)}
    def canonical(domain, split, *a, **k):
        return expected if split == 'test' else dict(bank[domain][1])
    monkeypatch.setattr(evaluate_scores, 'canonical_score_labels', canonical)
    rows = [(key, 'speechfake', label, float(i - 4)) for i, (key, label) in enumerate(expected.items())]
    monkeypatch.setattr(scorer, 'target_rows', lambda *a, **k: iter(rows))
    report = scorer.evaluate_case(model, config, done, 'f1', {'passed': True},
                                  device='cpu', bootstrap_resamples=3)
    output = scorer.OUTPUT / 'f1/1234'
    assert len(report['confidence_intervals']['intervals']) == 20
    assert report['inference']['target_feature_cache'] is None
    assert report['inference']['target_features_retained'] is False
    assert checkpoint_digest(output / 'source_calibration.json') == done['source_calibration_sha256']
    marker = c.read(output / 'evaluation_complete.json')
    assert marker['target_features_retained'] is False
    assert 'target_features_sha256' not in marker
    assert marker['metrics_sha256'] == checkpoint_digest(output / 'metrics.json')
    with pytest.raises(FileExistsError):
        scorer.evaluate_case(model, config, done, 'f1', {'passed': True}, device='cpu', bootstrap_resamples=3)


def test_source_failure_never_opens_target(monkeypatch):
    monkeypatch.setattr(scorer, 'read_dataset', lambda *a: pytest.fail('Target opened'))
    with pytest.raises(ValueError, match='Passed source'):
        list(scorer.target_rows(None, 'f2', {'passed': False}, device='cpu'))
    with pytest.raises(ValueError, match='Failed source'):
        scorer.evaluate_case(None, {}, {}, 'f2', {'passed': False}, device='cpu')


def test_failed_predecessor_blocks_handoff_without_cuda_or_signals(tmp_path, monkeypatch):
    monkeypatch.setattr(scorer, 'PREDECESSOR', tmp_path / 'old')
    monkeypatch.setattr(scorer, 'OUTPUT', tmp_path / 'outputs')
    scorer.PREDECESSOR.mkdir()
    c.save_json(scorer.PREDECESSOR / 'started.json', {'pid': 12345})
    c.save_json(scorer.PREDECESSOR / 'exit.json', {'evaluator_exit': 1})
    monkeypatch.setattr(scorer, 'guards', lambda: None)
    monkeypatch.setattr(scorer.os, 'kill', lambda *a: pytest.fail('Unexpected signal'))
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: pytest.fail('CUDA while waiting'))
    with pytest.raises(RuntimeError, match='stopped before verified F1'):
        scorer.handoff_after_f1()


def test_handoff_occurs_only_after_verified_f1_and_preserves_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(scorer, 'PREDECESSOR', tmp_path / 'old')
    monkeypatch.setattr(scorer, 'OUTPUT', tmp_path / 'outputs')
    monkeypatch.setattr(scorer, 'LAUNCH', tmp_path / 'new')
    monkeypatch.setattr(original, 'TARGET_CACHE', tmp_path / 'cache')
    scorer.PREDECESSOR.mkdir()
    scorer.LAUNCH.mkdir()
    p = scorer.OUTPUT / 'f1/1234'
    p.mkdir(parents=True)
    c.save_json(p / 'evaluation_complete.json', {'fold': 'f1'})
    c.save_json(scorer.PREDECESSOR / 'started.json', {'pid': 12345})
    cache = original.TARGET_CACHE / 'speechfake/test'
    cache.mkdir(parents=True)
    (cache / 'layers.npy').write_bytes(b'preserve F1')
    monkeypatch.setattr(scorer, 'guards', lambda: None)
    verified = []
    def verify():
        verified.append(True)
        return {'checkpoint_sha256': 'selected_f1'}
    monkeypatch.setattr(scorer, 'verify_f1', verify)
    monkeypatch.setattr(scorer, 'predecessor_alive', lambda pid: True)
    signals = []
    def stop(pid, sig):
        assert verified and (scorer.LAUNCH / 'handoff_requested.json').exists()
        signals.append((pid, sig))
        c.save_json(scorer.PREDECESSOR / 'exit.json', {'evaluator_exit': 130, 'logger_exit': 0})
    monkeypatch.setattr(scorer.os, 'kill', stop)
    scorer.handoff_after_f1()
    assert signals == [(12345, scorer.signal.SIGINT)]
    assert (cache / 'layers.npy').read_bytes() == b'preserve F1'
    assert c.read(scorer.LAUNCH / 'handoff_complete.json')['owner_requested_transition']
