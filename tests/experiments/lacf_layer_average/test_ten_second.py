"""Ten-second view/sampling parity and source-selected fresh fit gates."""

import json

import pytest
import torch

from audio_deepfake_detection.lacf.model import unit_vectors
from audio_deepfake_detection.lacf.probes import FeatureBatches
from scripts.experiments.lacf_layer_average import train_10s as runner
from scripts.feature_cache import train_heads_4s as core
from tests.shared.features.test_train_heads_4s import bank


def source_bank():
    data = bank()
    for (domain, split), dataset in data.items():
        if split == 'train':
            n = len(dataset.ids)
            dataset.wavlm = dataset.wavlm.repeat_interleave(3, dim=0)
            dataset.clap = dataset.clap.repeat_interleave(3, dim=0)
            dataset.wavlm += torch.arange(3).repeat(n)[:, None, None]
            dataset.clap += torch.arange(3).repeat(n)[:, None]
            dataset.view_rows = torch.arange(3 * n).reshape(n, 3)
    return data


def test_exact_old_ten_second_view_sampler_and_persistent_epoch_rng():
    torch.set_num_threads(2)
    data = source_bank()
    old = FeatureBatches([data[d, 'train'] for d in core.FOLDS['f1']['sources']],
                         'concat', 'cpu', training=True, seed=1234, batch_size=132)
    with runner.bindings():
        config = core.recipe('lacf_moe')
        new = core.batches(data, 'f1', config, 'cpu', training=True, seed=1234)
        for _ in range(2):
            a, b = list(old), list(new)
            assert len(a) == len(b)
            assert all(torch.equal(x[k], y[k]) for x, y in zip(a, b) for k in x)
        assert config['segment_seconds'] == 10
        assert config['batch_size'] == 132 and config['loss'] == 'detection BCE only'
        assert config['sampling'] == 'domain_class'


def test_full_selected_reload_and_source_exports_on_three_view_inputs(tmp_path):
    torch.set_num_threads(2)
    original = core.factory, core.recipe, core.batches, core.train_epoch
    out = tmp_path / 'f1/1234'
    with runner.bindings():
        done = core.fit(source_bank(), unit_vectors(torch.randn(8, 512)), 'lacf_moe',
                        'f1', 1234, out, {'cache': 'synthetic10s'}, 'cpu', max_epochs=1)
    assert original == (core.factory, core.recipe, core.batches, core.train_epoch)
    assert done['target_access'] is False and done['full_source_scores_bit_exact']
    assert done['selected_checkpoint_reloaded_and_source_verified']
    config = json.loads((out / 'config.json').read_text())
    assert config['segment_seconds'] == 10
    assert config['model']['trainable_parameters'] == 661492
    assert 'two fixed random' in config['train_views']
    assert len(done['source_scores_sha256']) == 3


def test_binding_guard_and_restore_on_failure():
    original = core.factory, core.recipe, core.batches, core.train_epoch
    def fail():
        raise RuntimeError('Guard changed')
    with pytest.raises(RuntimeError, match='Guard changed'):
        with runner.bindings(guard=fail):
            core.train_epoch(None, None, None, None, None)
    assert original == (core.factory, core.recipe, core.batches, core.train_epoch)


def test_incompatible_cache_refused_before_loading(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, 'CACHE', tmp_path)
    (tmp_path / 'complete.json').write_text(json.dumps({'step': 1, 'splits': {}}))
    (tmp_path / 'config.json').write_text('{}')
    with pytest.raises(ValueError, match='Incompatible'):
        runner.verify_cache()
