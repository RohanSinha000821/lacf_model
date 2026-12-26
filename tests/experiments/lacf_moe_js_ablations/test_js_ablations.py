"""Feature/loss isolation, initialization, four-fold fits and provenance gates."""

import json
import logging
import sys
from types import ModuleType

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from audio_deepfake_detection.experiments.lacf_moe_ablations.loss_model import LossAblation
from audio_deepfake_detection.experiments.lacf_moe_js_ablations import model as models
from audio_deepfake_detection.lacf.model import entropy, js_divergence, unit_vectors
from audio_deepfake_detection.lacf.probes import FeatureBatches, FeatureSplit, score_probe
from scripts.experiments.lacf_moe_ablations import train as core
from scripts.experiments.lacf_moe_js_ablations import train as runner


@pytest.fixture(autouse=True)
def cpu_threads():
    torch.set_num_threads(2)


def prototypes():
    return unit_vectors(torch.randn(8, 512))


def synthetic_bank(fold):
    result = {}
    for domain in core.FOLDS[fold]['sources']:
        for split in ('train', 'dev'):
            n = 9
            labels = torch.arange(n) % 2
            result[domain, split] = FeatureSplit(
                [(str(i), int(y)) for i, y in enumerate(labels)],
                [f'{domain}_{split}_{n-i}' for i in range(n)], labels,
                torch.arange(n)[:, None].repeat(1, 3 if split == 'train' else 1),
                torch.randn(n, 13, 768), torch.randn(n, 512))
    return result


@pytest.mark.parametrize('variant', tuple(models.NAMES))
@pytest.mark.parametrize('kind', ['mixed', 'bonafide', 'spoof'])
def test_exact_feature_blocks_bf16_and_bonafide_only_loss(variant, kind):
    labels = {'mixed': torch.tensor([0, 1, 0, 1]), 'bonafide': torch.zeros(4),
              'spoof': torch.ones(4)}[kind]
    model = models.build_model(variant, prototypes())
    batch = {'wavlm': torch.randn(4, 13, 768), 'clap': torch.randn(4, 512)}
    with torch.autocast('cpu', dtype=torch.bfloat16):
        out = model(batch)
        losses = model.objective(out, labels)
    p, q = out['p_w'], out['p_c']
    blocks = {'p_w': p, 'p_c': q, 'difference': (p - q).abs(), 'agreement': p * q,
              'js': js_divergence(p, q)[:, None], 'entropy_w': entropy(p)[:, None],
              'entropy_c': entropy(q)[:, None]}
    torch.testing.assert_close(out['features'], torch.cat([blocks[k] for k in models.GROUPS[variant]], -1))
    assert out['features'].shape == (4, models.DIMENSIONS[variant])
    assert out['logit'].dtype == torch.bfloat16
    assert all(value.dtype == torch.float32 for value in losses.values())
    mask = labels == 0
    expected_js = (js_divergence(p, q) * mask).sum() / mask.sum().clamp_min(1)
    bce = F.binary_cross_entropy_with_logits(out['logit'].float(), labels.float())
    torch.testing.assert_close(losses['bonafide'], expected_js)
    torch.testing.assert_close(losses['total'], bce + 0.10 * expected_js)
    assert losses['semantic'] == 0
    if kind == 'spoof':
        assert losses['bonafide'] == 0
    losses['total'].backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert sum(p.numel() for p in model.parameters()) == models.PARAMETERS[variant]
    assert not any(key in dict(model.named_modules()) for key in ('wavlm', 'clap'))


def test_js_loss_still_updates_wavlm_without_js_classifier_feature():
    model = models.build_model('R1', prototypes())
    out = model({'wavlm': torch.randn(4, 13, 768), 'clap': torch.randn(4, 512)})
    model.objective(out, torch.zeros(4))['bonafide'].backward()
    assert model.backend.adapter[1].weight.grad.abs().sum() > 0
    assert model.backend.classifier[1].weight.grad is None


def test_common_weights_rng_and_full_reference_are_preserved():
    fixed = prototypes()
    torch.manual_seed(1234)
    reference = LossAblation('C2', fixed).eval()
    rng = torch.get_rng_state()
    batch = {'wavlm': torch.randn(7, 13, 768), 'clap': torch.randn(7, 512)}
    for variant in models.NAMES:
        torch.manual_seed(1234)
        model = models.build_model(variant, fixed).eval()
        assert torch.equal(torch.get_rng_state(), rng)
        for key, value in reference.state_dict().items():
            if key.startswith(('backend.classifier.0.', 'backend.classifier.1.')) and variant != 'R0':
                continue
            assert torch.equal(value, model.state_dict()[key]), key
        if variant == 'R0':
            with torch.autocast('cpu', dtype=torch.bfloat16):
                expected, actual = reference(batch), model(batch)
            assert expected.keys() == actual.keys()
            assert all(torch.equal(value, actual[key]) for key, value in expected.items())


@pytest.mark.parametrize('variant', models.VARIANTS)
@pytest.mark.parametrize('fold', tuple(core.FOLDS))
def test_fresh_fit_source_selection_reload_and_exact_calibration(tmp_path, variant, fold):
    bank = synthetic_bank(fold)
    proof = tmp_path / f'proof_{variant}_{fold}.json'
    core.save_json(proof, {'passed': True, 'fold': fold, 'variant': variant, 'device': 'cpu',
        'trainable_parameters': models.PARAMETERS[variant], 'full_source_dev_reload_bit_exact': True,
        'probe_weights_used_for_final_training': False, 'target_access': False,
        'code_sha256': {}, 'cache_completion_sha256': None})
    provenance = {'code_sha256': {}, 'source_validation_record': str(proof),
                  'source_validation_sha256': core.checkpoint_digest(proof)}
    run = tmp_path / variant / fold / '1234'
    with runner.js_controls():
        done = core.fit(bank, prototypes(), run, fold, variant, provenance, 'cpu',
                        logging.getLogger('js_test'), max_epochs=1, patience=1)
        assert done == runner.verify_completion(run, fold, variant, core.labels_for(bank, fold))
        cfg = core.read(run / 'config.json')
        assert cfg['study'] == models.STUDY and cfg['target_access'] is False
        assert cfg['model']['backend']['bonafide_weight'] == 0.10
        assert cfg['model']['backend']['semantic_weight'] == 0
        assert cfg['model']['relation_dimension'] == models.DIMENSIONS[variant]
        assert cfg['train_records'] == 27
        with pytest.raises(FileExistsError):
            core.fit(bank, prototypes(), run, fold, variant, provenance, 'cpu', logging.getLogger('retry'))
        # Rehash all affected bindings: semantic tampering must still fail.
        cfg['model']['backend']['bonafide_weight'] = 0
        (run / 'config.json').write_text(json.dumps(cfg))
        done['config_sha256'] = core.checkpoint_digest(run / 'config.json')
        state = torch.load(run / 'best.pt', weights_only=True)
        state['config_sha256'] = done['config_sha256']
        torch.save(state, run / 'best.pt')
        done['best_checkpoint_sha256'] = core.checkpoint_digest(run / 'best.pt')
        (run / 'training_complete.json').write_text(json.dumps(done))
        with pytest.raises(ValueError, match='architecture or loss'):
            runner.verify_completion(run, fold, variant, core.labels_for(bank, fold))


def test_registry_restores_shared_objects_and_scope_on_error():
    names = ('STUDY', 'CORE', 'NAMES', 'PARAMETERS', 'FEATURE_INPUTS', 'build_model', 'FAMILY', 'verify_completion')
    before = {k: getattr(core, k) for k in names}
    with pytest.raises(RuntimeError):
        with runner.js_controls():
            assert core.STUDY == models.STUDY
            assert core.CORE[1:] == models.VARIANTS
            raise RuntimeError('test restoration')
    assert all(getattr(core, k) is value for k, value in before.items())
    bank = synthetic_bank('f1')
    bank['speechfake', 'dev'] = bank['asv2019', 'dev']
    with pytest.raises(ValueError, match='Only this fold source'):
        core.assert_bank(bank, 'f1')


@pytest.mark.parametrize('variant', models.VARIANTS)
def test_scoring_batch_tail_is_reference_bf16(variant):
    n = 135
    data = FeatureSplit([], list(map(str, range(n))), torch.arange(n) % 2,
                        torch.arange(n)[:, None], torch.randn(n, 13, 768), torch.randn(n, 512))
    model = models.build_model(variant, prototypes()).eval()
    actual, _ = score_probe(model, FeatureBatches([data], 'concat', 'cpu', training=False, seed=1234))
    assert len(actual) == n and torch.isfinite(actual).all()
    assert np.array_equal(actual.numpy(), actual.to(torch.bfloat16).float().numpy())


def test_group_assignments_disjoint_full_folds_and_ram_count():
    groups = runner.ASSIGNMENTS
    assert set(groups['ssh1']).isdisjoint(groups['ssh2'])
    assert set(groups['ssh1'] + groups['ssh2']) == set(core.FOLDS)
    manifest = {'splits': {f'{d}/{s}': {'unique_rows': 10}
                          for d in ('asv2019', 'asv5', 'cfad', 'speechfake') for s in ('train', 'dev')}}
    assert runner.required_cache_bytes('f1', manifest) == 6 * 10 * (13 * 768 + 512) * 4


def test_finite_check_and_rejected_unknown_variant():
    assert runner.finite_features(torch.ones(5000, 2))
    value = torch.ones(5000, 2)
    value[-1, 0] = float('nan')
    assert not runner.finite_features(value)
    with pytest.raises(ValueError):
        models.build_model('A1', prototypes())


def test_manifest_includes_real_sources_and_ignores_synthetic_module_paths(monkeypatch):
    fake = ModuleType('js_test_synthetic_module')
    fake.__file__ = str(runner.ROOT / '_not_a_real_module.py')
    monkeypatch.setitem(sys.modules, fake.__name__, fake)
    hashes = runner.source_code_hashes()
    assert 'scripts/experiments/lacf_moe_js_ablations/train.py' in hashes
    assert 'src/audio_deepfake_detection/experiments/lacf_moe_js_ablations/model.py' in hashes
    assert '_not_a_real_module.py' not in hashes


def test_fixed_prototypes_reused_exactly_with_hash_bound_identity(tmp_path, monkeypatch):
    fixed = prototypes()
    model = LossAblation('C2', fixed)
    run = tmp_path / 'f1/1234'
    run.mkdir(parents=True)
    torch.save({'model_state_dict': model.state_dict()}, run / 'best.pt')
    core.save_json(run / 'config.json', {'model': model.configuration()})
    provenance = {'reference_sha256': {'f1': {name: core.checkpoint_digest(run / name)
                                             for name in ('best.pt', 'config.json')}}}
    monkeypatch.setattr(runner, 'REFERENCE', tmp_path)
    actual, evidence = runner.reference_prototypes('f1', provenance)
    assert torch.equal(actual, fixed)
    assert not evidence['learned_checkpoint_parameters_used_for_fresh_training']
    (run / 'config.json').write_text('{}')
    with pytest.raises(ValueError, match='prototype source changed'):
        runner.reference_prototypes('f1', provenance)
