"""Fusion replacement, unchanged backend and source-only fitting checks."""

import json

import pytest
import torch

from audio_deepfake_detection.experiments.lacf_layer_average.model import (
    LACFLayerAverage, LearnedLayerAverage, TRAINABLE_PARAMETERS,
)
from audio_deepfake_detection.lacf.model import unit_vectors
from audio_deepfake_detection.lacf_moe.model import LACFMoE
from scripts.experiments.lacf_layer_average import train as runner
from scripts.feature_cache import train_heads_4s as core
from tests.shared.features.test_train_heads_4s import bank


def test_global_layer_weights_preserve_dimensions_and_match_weighted_sum():
    fusion = LearnedLayerAverage()
    layers = torch.randn(4, 13, 768)
    pooled, weights = fusion(layers)
    assert pooled.shape == (4, 768)
    assert weights.shape == (13,)
    assert torch.allclose(pooled, layers.mean(1), atol=1e-6)
    with torch.no_grad():
        fusion.layer_weights.copy_(torch.arange(13).float() / 2)
    pooled, weights = fusion(layers)
    assert torch.equal(pooled, (layers * weights[None, :, None]).sum(1))
    assert torch.equal(fusion(layers.flip(0))[1], weights)
    with pytest.raises(ValueError, match='13,768'):
        fusion(torch.zeros(4, 12, 768))


def test_backend_initialization_precision_objective_and_reload_unchanged():
    torch.set_num_threads(2)
    prototypes = unit_vectors(torch.randn(8, 512))
    torch.manual_seed(1234)
    reference = LACFMoE(prototypes)
    after_reference = torch.random.get_rng_state()
    torch.manual_seed(1234)
    candidate = LACFLayerAverage(prototypes)
    assert torch.equal(after_reference, torch.random.get_rng_state())
    assert all(torch.equal(v, candidate.backend.state_dict()[k])
               for k, v in reference.backend.state_dict().items())
    assert candidate.backend.config == reference.backend.config
    assert sum(p.numel() for p in candidate.parameters()) == TRAINABLE_PARAMETERS == 661492
    inputs = {'wavlm': torch.randn(8, 13, 768), 'clap': torch.randn(8, 512)}
    labels = torch.tensor([0, 1] * 4)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        out = candidate(inputs)
    assert out['logit'].dtype == torch.bfloat16
    assert out['features'].shape == (8, 35)
    assert out['layer_weights'].dtype == torch.float32
    losses = candidate.objective(out, labels)
    assert losses['semantic'] == losses['bonafide'] == 0
    losses['total'].backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in candidate.parameters())
    assert candidate.layer_fusion.layer_weights.grad.abs().sum() > 0
    assert candidate.backend.prototypes.requires_grad is False
    candidate.eval()
    fresh = LACFLayerAverage(prototypes).eval()
    fresh.load_state_dict(candidate.state_dict())
    with torch.autocast('cpu', dtype=torch.bfloat16):
        assert torch.equal(candidate(inputs)['logit'], fresh(inputs)['logit'])


def test_one_epoch_fit_retains_recipe_and_source_verification(tmp_path):
    torch.set_num_threads(2)
    old_factory, old_recipe = core.factory, core.recipe
    original = core.recipe('lacf_moe')
    out = tmp_path / 'f1/1234'
    with runner.bindings():
        config = core.recipe('lacf_moe')
        for key in set(original) - {'name', 'trainable_parameters', 'groups'}:
            assert config[key] == original[key]
        done = core.fit(bank(), unit_vectors(torch.randn(8, 512)), 'lacf_moe',
                        'f1', 1234, out, {'cache': 'synthetic4s'}, 'cpu', max_epochs=1)
    assert (core.factory, core.recipe) == (old_factory, old_recipe)
    assert done['full_source_scores_bit_exact']
    assert done['selected_checkpoint_reloaded_and_source_verified']
    assert done['target_access'] is False and len(done['source_scores_sha256']) == 3
    config = json.loads((out / 'config.json').read_text())
    assert config['model']['condition'] == 'lacf_layer_average'
    assert config['model']['trainable_parameters'] == TRAINABLE_PARAMETERS
    with runner.bindings(), pytest.raises(FileExistsError):
        core.fit(bank(), unit_vectors(torch.randn(8, 512)), 'lacf_moe', 'f1',
                 1234, out, {}, 'cpu', max_epochs=1)


def test_bindings_restore_on_failure_and_reject_wrong_model():
    original = (core.factory, core.recipe)
    with pytest.raises(RuntimeError):
        with runner.bindings():
            raise RuntimeError('synthetic failure')
    assert (core.factory, core.recipe) == original
    with runner.bindings():
        with pytest.raises(ValueError):
            core.factory('wavlm_wa', None)
        with pytest.raises(ValueError):
            core.recipe('wavlm_wa')
