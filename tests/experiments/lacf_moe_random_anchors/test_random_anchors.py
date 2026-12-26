"""Bank independence, unchanged BCE-only detector, export and target gates."""

import json
import logging
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from audio_deepfake_detection.lacf.model import unit_vectors
from audio_deepfake_detection.lacf.probes import FeatureBatches, FeatureSplit, score_probe
from audio_deepfake_detection.lacf_moe.model import LACFMoE
from scripts.experiments.lacf_moe_random_anchors import train, evaluate as ev


@pytest.fixture(autouse=True)
def threads():
    torch.set_num_threads(2)


@pytest.mark.parametrize('variant', train.models.VARIANTS)
def test_fixed_gaussian_bank_does_not_consume_training_rng(variant):
    torch.manual_seed(1234)
    before = torch.get_rng_state()
    actual = train.models.random_prototypes(variant)
    assert torch.equal(before, torch.get_rng_state())
    generator = torch.Generator().manual_seed(train.models.ANCHOR_SEEDS[variant])
    expected = F.normalize(torch.randn(8, 512, generator=generator), dim=-1)
    assert torch.equal(actual, expected)
    assert actual.shape == (8, 512) and actual.dtype == torch.float32
    assert torch.allclose(actual.norm(dim=-1), torch.ones(8), atol=2e-7, rtol=0)
    torch.manual_seed(22)
    assert torch.equal(actual, train.models.random_prototypes(variant))
    assert not actual.requires_grad


def test_three_predeclared_banks_differ_and_invalid_ids_rejected():
    assert len({train.models.prototype_digest(train.models.random_prototypes(v))
                for v in train.models.VARIANTS}) == 3
    with pytest.raises(ValueError, match='predefined random bank'):
        train.models.random_prototypes('new_draw')


@pytest.mark.parametrize('variant', train.models.VARIANTS)
@pytest.mark.parametrize('labels', [[0, 1, 0, 1, 0], [1]*5, [0]*5])
def test_same_full_relation_model_and_exact_bce_only(variant, labels):
    fixed = train.models.random_prototypes(variant)
    model = train.models.build_model(variant, fixed)
    batch = dict(wavlm=torch.randn(5, 13, 768), clap=torch.randn(5, 512))
    y = torch.tensor(labels)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        out = model(batch)
        loss = model.objective(out, y)
    assert out['features'].shape == (5, 35)
    assert out['p_w'].shape == out['p_c'].shape == (5, 8)
    assert out['logit'].dtype == torch.bfloat16
    assert out['features'].dtype == loss['total'].dtype == torch.float32
    assert torch.equal(loss['total'], F.binary_cross_entropy_with_logits(out['logit'].float(), y.float()))
    assert loss['semantic'] == loss['bonafide'] == 0
    loss['total'].backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert sum(p.numel() for p in model.parameters()) == 967338
    assert torch.equal(model.backend.prototypes, fixed)
    assert 'backend.prototypes' in dict(model.named_buffers())
    assert 'backend.prototypes' not in dict(model.named_parameters())
    config = model.configuration()
    assert config['objective'] == 'detection BCE only'
    assert config['semantic_weight'] == config['bonafide_weight'] == 0
    assert not config['semantic_loss'] and not config['bonafide_loss']
    assert config['prototypes_shared_across_branches'] and config['prototypes_shared_across_folds']
    assert config['backend']['temperature'] == 0.07
    assert config['backend']['templates'] == []


def test_all_trainable_initial_values_and_rng_match_main_reference():
    semantic = unit_vectors(torch.randn(8, 512))
    torch.manual_seed(1234)
    reference = LACFMoE(semantic)
    expected_rng = torch.get_rng_state()
    for variant in train.models.VARIANTS:
        torch.manual_seed(1234)
        model = train.models.build_model(variant, train.models.random_prototypes(variant))
        assert torch.equal(torch.get_rng_state(), expected_rng)
        assert reference.state_dict().keys() == model.state_dict().keys()
        for key, values in reference.state_dict().items():
            if key != 'backend.prototypes':
                assert torch.equal(values, model.state_dict()[key]), key
        assert not torch.equal(semantic, model.backend.prototypes)


@pytest.mark.parametrize('variant', train.models.VARIANTS)
def test_wrong_or_modified_bank_refused(variant):
    values = train.models.random_prototypes(variant).clone()
    values[0, 0] += 1e-6
    with pytest.raises(ValueError, match='predefined draw'):
        train.models.build_model(variant, values)


def test_registry_restored_even_on_failure():
    before = {k: getattr(train.core, k) for k in ('STUDY', 'CORE', 'FAMILY', 'build_model', 'verify_completion')}
    with pytest.raises(RuntimeError):
        with train.controls():
            assert train.core.CORE[1:] == ('RA1', 'RA2', 'RA3')
            raise RuntimeError('synthetic')
    for key, value in before.items():
        assert getattr(train.core, key) is value


def bank(fold):
    result = {}
    for domain in train.core.FOLDS[fold]['sources']:
        for split in ('train', 'dev'):
            y = torch.arange(7) % 2
            ids = [f'{domain}_{split}_{7-i}' for i in range(7)]
            result[domain, split] = FeatureSplit(list(zip(ids, y.tolist())), ids, y,
                torch.arange(7)[:, None].repeat(1, 3 if split == 'train' else 1),
                torch.randn(7, 13, 768), torch.randn(7, 512))
    return result


@pytest.mark.parametrize('variant', train.models.VARIANTS)
def test_discarded_preflight_updates_check_bce_and_reload(variant):
    with train.controls():
        proof = train.core.preflight(bank('f1'), train.models.random_prototypes(variant),
            'f1', variant, {'code_sha256': {}}, 'cpu', logging.getLogger('random_preflight'))
    assert proof['passed'] and proof['full_source_dev_reload_bit_exact']
    assert proof['losses']['semantic'] == proof['losses']['bonafide'] == 0
    assert proof['probe_weights_used_for_final_training'] is False


@pytest.mark.parametrize('fold', tuple(train.core.FOLDS))
@pytest.mark.parametrize('variant', train.models.VARIANTS)
def test_all_twelve_fresh_fit_exports_calibration_and_tamper(tmp_path, fold, variant):
    data = bank(fold)
    proof = tmp_path/'preflight.json'
    train.core.save_json(proof, dict(passed=True, fold=fold, variant=variant, device='cpu',
        trainable_parameters=967338, full_source_dev_reload_bit_exact=True,
        probe_weights_used_for_final_training=False, target_access=False,
        code_sha256={}, cache_completion_sha256=None))
    provenance = dict(code_sha256={}, source_validation_record=str(proof),
                      source_validation_sha256=train.core.checkpoint_digest(proof))
    run = tmp_path/variant/fold/'1234'
    fixed = train.models.random_prototypes(variant)
    with train.controls():
        done = train.core.fit(data, fixed, run, fold, variant, provenance, 'cpu',
                             logging.getLogger('random_fit'), max_epochs=1, patience=1)
        assert train.verify_completion(run, fold, variant, train.core.labels_for(data, fold)) == done
        assert done['selected_checkpoint_reloaded_and_source_verified'] and not done['target_access']
        with pytest.raises(FileExistsError):
            train.core.fit(data, fixed, run, fold, variant, provenance, 'cpu', logging.getLogger('repeat'), max_epochs=1)
        (run/'source_calibration.json').write_text('{}')
        with pytest.raises(ValueError):
            train.verify_completion(run, fold, variant, train.core.labels_for(data, fold))


@pytest.mark.parametrize('variant', train.models.VARIANTS)
def test_source_and_target_bf16_precision_match_including_tail(variant):
    model = train.models.build_model(variant, train.models.random_prototypes(variant)).eval()
    n = 135
    data = FeatureSplit([], list(map(str, range(n))), torch.arange(n)%2, torch.arange(n)[:, None],
                        torch.randn(n, 13, 768), torch.randn(n, 512))
    expected, _ = score_probe(model, FeatureBatches([data], 'concat', 'cpu', training=False, seed=1234))
    actual = ev.shared.score_arrays(model, dict(wavlm_layers=data.wavlm.numpy(), clap_projected=data.clap.numpy()),
                                   'cpu', batch_size=132)
    assert np.array_equal(expected.numpy(), actual)


def test_failed_fresh_source_parity_blocks_target_access(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, 'OUTPUT', tmp_path/'eval')
    monkeypatch.setattr(ev, 'guards', lambda *a: None)
    monkeypatch.setattr(ev, 'verify_fit', lambda *a: (tmp_path, {}, {}, SimpleNamespace(to=lambda *a: None)))
    monkeypatch.setattr(train, 'wait_resources', lambda *a, **k: None)
    monkeypatch.setattr(ev.shared, 'runtime', lambda: None)
    monkeypatch.setattr(ev.shared, 'source_reload', lambda *a: {'passed': False})
    monkeypatch.setattr(ev.shared, 'finish_evaluation', lambda *a, **k: pytest.fail('target reached before source gate'))
    with pytest.raises(ValueError, match='ALL-source parity'):
        ev.evaluate_one('f1', 'RA1', {}, None, {})
    assert not (tmp_path/'eval').exists()


def test_existing_target_attempt_preserved(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, 'OUTPUT', tmp_path)
    (tmp_path/'RA1_random_bank_202601/f1/1234').mkdir(parents=True)
    monkeypatch.setattr(ev, 'guards', lambda *a: pytest.fail('existing output not checked first'))
    with pytest.raises(FileExistsError):
        ev.evaluate_one('f1', 'RA1', {}, None, {})


@pytest.mark.parametrize('bad', ['exit', 'logger', 'unverified', 'incomplete'])
def test_failed_source_producer_blocks_target(tmp_path, monkeypatch, bad):
    monkeypatch.setattr(train, 'LAUNCH', tmp_path)
    record = dict(process_exit=0, logger_exit=0, verified_complete=True)
    if bad == 'exit': record['process_exit'] = 1
    if bad == 'logger': record['logger_exit'] = 1
    if bad == 'unverified': record['verified_complete'] = False
    train.core.save_json(tmp_path/'exit.json', record)
    train.core.save_json(tmp_path/'complete.json', dict(completed_fits=11 if bad == 'incomplete' else 12))
    monkeypatch.setattr(ev, 'canonical_score_labels', lambda *a: pytest.fail('source producer gate bypassed'))
    with pytest.raises(ValueError, match='producer required'):
        ev.verify_fit('f1', 'RA1')


def test_prepared_bank_artifact_hash_and_draw_checked(tmp_path, monkeypatch):
    monkeypatch.setattr(train, 'FAMILY', tmp_path)
    path = tmp_path/'anchors/RA1'
    path.mkdir(parents=True)
    expected = train.models.random_prototypes('RA1')
    torch.save(expected, path/'prototypes.pt')
    (path/'bank.json').write_text('{}')
    # Artifact paths must use the same repository-relative identity as production.
    monkeypatch.setattr(train, 'ROOT', tmp_path)
    p = {'anchor_artifact_sha256': {str(f.relative_to(tmp_path)): train.core.checkpoint_digest(f)
                                  for f in path.iterdir()}}
    actual, evidence = train.prototypes('RA1', p)
    assert torch.equal(actual, expected)
    assert evidence['anchor_seed'] == 202601
    (path/'bank.json').write_text('{"changed":true}')
    with pytest.raises(ValueError, match='artifact changed'):
        train.prototypes('RA1', p)


def test_launch_and_chain_scripts_guarded_and_fake_module_skipped(monkeypatch):
    monkeypatch.setitem(train.sys.modules, 'fake_for_test', SimpleNamespace(__file__='/no/such/module.py'))
    hashes = train.code_hashes()
    for name in ('all.sh', 'run.sh', 'README.md'):
        assert str((train.Path(train.__file__).parent/name).relative_to(train.ROOT)) in hashes
