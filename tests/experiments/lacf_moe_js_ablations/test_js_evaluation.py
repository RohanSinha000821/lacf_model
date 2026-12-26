"""Fixed selection/producer gates precede every JS target read; CPU-only checks."""

import hashlib
import json
import logging
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from audio_deepfake_detection.lacf.model import unit_vectors
from audio_deepfake_detection.lacf.probes import FeatureBatches, FeatureSplit, score_probe
from scripts.experiments.lacf_moe_js_ablations import evaluate as ev


@pytest.fixture(autouse=True)
def threads():
    torch.set_num_threads(2)


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


@pytest.fixture
def published(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, 'FAMILY', tmp_path)
    run = ev.run_path('f2', 'R1')
    write(run / 'training_complete.json', {'source': 'selected'})
    base = tmp_path / 'launch/ssh1'
    write(base / 'provenance.json', {'folds': ['f2', 'f4']})
    write(base / 'complete.json', {'completed_fits': 8, 'target_access': False})
    write(base / 'exit.json', {'process_exit': 0, 'logger_exit': 0, 'verified_complete': True})
    write(base / 'f2_exit.json', {'process_exit': 0, 'verified_complete': True})
    write(base / 'f2/complete.json', {'fold': 'f2', 'completed_fits': 4, 'target_access': False,
        'runs': [{'fold': 'f2', 'variant': 'R1',
                  'completion_sha256': ev.shared.checkpoint_digest(run / 'training_complete.json')}]})
    return run, base


def test_successful_original_producer_and_fixed_scope(published):
    run, _ = published
    ev.verify_producer('f2', 'R1', run)
    assert ev.producer_group('f1') == ev.producer_group('f3') == 'ssh2'
    assert ev.producer_group('f2') == ev.producer_group('f4') == 'ssh1'
    for fold, variant in [('f5', 'R1'), ('f1', 'R0'), ('f1', 'C2')]:
        with pytest.raises(ValueError):
            ev.run_path(fold, variant)


@pytest.mark.parametrize('change', ['exit', 'logger', 'fold_exit', 'count', 'target', 'duplicate', 'hash'])
def test_failed_changed_or_unpublished_source_fit_blocks_target(published, change):
    run, base = published
    if change in ('exit', 'logger'):
        path = base / 'exit.json'; d = ev.shared.read(path)
        d['process_exit' if change == 'exit' else 'logger_exit'] = 1
    elif change == 'fold_exit':
        path = base / 'f2_exit.json'; d = {'process_exit': 1, 'verified_complete': False}
    else:
        path = base / 'f2/complete.json'; d = ev.shared.read(path)
        if change == 'count': d['completed_fits'] = 3
        if change == 'target': d['target_access'] = True
        if change == 'duplicate': d['runs'] *= 2
        if change == 'hash': d['runs'][0]['completion_sha256'] = 'changed'
    write(path, d)
    with pytest.raises(ValueError):
        ev.verify_producer('f2', 'R1', run)


@pytest.fixture
def selected(published, monkeypatch, tmp_path):
    run, _ = published
    model = ev.train.models.build_model('R1', unit_vectors(torch.randn(8, 512))).eval()
    torch.save({'model_state_dict': model.state_dict()}, run / 'best.pt')
    cache = tmp_path / 'cache'; write(cache / 'complete.json', {})
    monkeypatch.setattr(ev, 'CACHE', cache)
    config = dict(ev.RECIPE, fold='f2', seed=1234, excluded_target='cfad',
        precision='BF16 mixed; sensitive FP32; reference BF16-rounded logits',
        model=model.configuration(), provenance={'cache': str(cache),
            'cache_completion_sha256': ev.shared.checkpoint_digest(cache / 'complete.json'),
            'prototypes': {'prototype_bytes_sha256': hashlib.sha256(
                model.state_dict()['backend.prototypes'].numpy().tobytes()).hexdigest()}})
    config = json.loads(json.dumps(config))
    write(run / 'config.json', config)
    monkeypatch.setattr(ev, 'canonical_score_labels', lambda *a: {'a': 0, 'b': 1})
    monkeypatch.setattr(ev.train, 'verify_completion', lambda *a: {'best_checkpoint_sha256': 'selected'})
    monkeypatch.setattr(ev.train.core, 'guards', lambda *a: None)
    monkeypatch.setattr(ev.train.core, 'validate_preflight', lambda *a: None)
    return run, config


def test_selected_detector_is_frozen_and_configuration_retained(selected):
    run, config = selected
    _, actual, _, model = ev.verify_fit('f2', 'R1')
    assert actual == config and not model.training
    assert not any(p.requires_grad for p in model.parameters())


@pytest.mark.parametrize('field,value', [
    ('seed', 1235), ('fold', 'f4'), ('excluded_target', 'speechfake'),
    ('batch_size', 24), ('lr', 1e-4), ('max_epochs', 10), ('patience', 3),
    ('precision', 'FP32'),
])
def test_frozen_recipe_cannot_be_changed_for_target_testing(selected, field, value):
    run, config = selected; config[field] = value; write(run / 'config.json', config)
    with pytest.raises(ValueError):
        ev.verify_fit('f2', 'R1')


def test_wrong_original_prototypes_block_target(selected):
    run, config = selected
    config['provenance']['prototypes']['prototype_bytes_sha256'] = 'different'
    write(run / 'config.json', config)
    with pytest.raises(ValueError, match='prototypes'):
        ev.verify_fit('f2', 'R1')


@pytest.mark.parametrize('proof', [{}, {'passed': True, 'full_source_score_bit_exact': False}])
def test_failed_fresh_source_gpu_gate_prevents_target_reads(tmp_path, monkeypatch, proof):
    monkeypatch.setattr(ev, 'FAMILY', tmp_path / 'training')
    monkeypatch.setattr(ev, 'OUTPUT', tmp_path / 'eval')
    monkeypatch.setattr(ev, 'guards', lambda *a: None)
    monkeypatch.setattr(ev, 'wait_resources', lambda *a: None)
    monkeypatch.setattr(ev.shared, 'runtime', lambda: None)
    model = SimpleNamespace(to=lambda *a: None)
    monkeypatch.setattr(ev, 'verify_fit', lambda *a: (tmp_path, {}, {}, model))
    monkeypatch.setattr(ev.shared, 'source_reload', lambda *a: proof)
    monkeypatch.setattr(ev.shared, 'finish_evaluation', lambda *a, **k: pytest.fail('target reached before parity'))
    with pytest.raises(ValueError, match='ALL-source GPU parity'):
        ev.evaluate_one('f2', 'R1', {}, logging.getLogger('test'), {})
    assert not (tmp_path / 'eval').exists()


def test_existing_attempt_never_overwritten(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, 'FAMILY', tmp_path / 'training')
    monkeypatch.setattr(ev, 'OUTPUT', tmp_path / 'eval')
    output = ev.OUTPUT / 'R1_anchor_pair/f2/1234'; output.mkdir(parents=True)
    monkeypatch.setattr(ev, 'guards', lambda *a: pytest.fail('existing attempt not rejected first'))
    with pytest.raises(FileExistsError):
        ev.evaluate_one('f2', 'R1', {}, logging.getLogger('test'), {})


@pytest.mark.parametrize('blocked', ['RAM', 'GPU', 'unknown_compute'])
def test_resource_wait_retains_reserve_and_other_jobs(monkeypatch, blocked):
    stage = [0]
    monkeypatch.setattr(ev.shared, 'check_guards', lambda *a: None)
    monkeypatch.setattr(ev.shared, 'read', lambda *a: {f'f{i}': {'pid': i} for i in range(1, 5)})
    monkeypatch.setattr(ev.train, 'ram_available', lambda: (13 if blocked == 'RAM' and not stage[0] else 32) * 1024**3)
    def query(args, **kwargs):
        if '--query-gpu=memory.free' in args:
            return str((9 if blocked == 'GPU' and not stage[0] else 12) * 1024)
        return '999, 1024\n' if blocked == 'unknown_compute' and not stage[0] else ''
    monkeypatch.setattr(ev.subprocess, 'check_output', query)
    monkeypatch.setattr(ev.time, 'sleep', lambda seconds: stage.__setitem__(0, stage[0] + 1))
    ev.wait_resources({}, 'test', additional_ram=3 * 1024**3)
    assert stage[0] == 1


@pytest.mark.parametrize('variant', ('R1', 'R2', 'R3', 'R4'))
def test_actual_js_target_head_matches_saved_source_precision_and_tail(variant):
    model = ev.train.models.build_model(variant, unit_vectors(torch.randn(8, 512))).eval()
    n = 135
    data = FeatureSplit([], list(map(str, range(n))), torch.arange(n) % 2,
        torch.arange(n)[:, None], torch.randn(n, 13, 768), torch.randn(n, 512))
    expected, _ = score_probe(model, FeatureBatches([data], 'concat', 'cpu', training=False, seed=1234))
    actual = ev.shared.score_arrays(model, {'wavlm_layers': data.wavlm.numpy(),
        'clap_projected': data.clap.numpy()}, 'cpu', 'concat', batch_size=132)
    assert np.array_equal(actual, expected.numpy())
    assert np.array_equal(actual, torch.from_numpy(actual).to(torch.bfloat16).float().numpy())
