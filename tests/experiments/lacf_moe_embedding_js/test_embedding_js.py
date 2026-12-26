"""Embedding-only classification, common JS regularization and source gates."""

import hashlib
import logging
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from audio_deepfake_detection.experiments.lacf_moe_ablations.loss_model import LossAblation
from audio_deepfake_detection.lacf.model import js_divergence, unit_vectors
from audio_deepfake_detection.lacf.probes import FeatureBatches, FeatureSplit, score_probe
from scripts.experiments.lacf_moe_embedding_js import train, evaluate as ev


@pytest.fixture(autouse=True)
def threads():torch.set_num_threads(2)


@pytest.mark.parametrize('variant',train.models.VARIANTS)
@pytest.mark.parametrize('labels',[[0,1,0,1,0],[0,0,0,0,0],[1,1,1,1,1]])
def test_exact_features_loss_and_finite_gradients(variant,labels):
    model=train.models.build_model(variant,unit_vectors(torch.randn(8,512)))
    with torch.autocast('cpu',dtype=torch.bfloat16):
        out=model(dict(wavlm=torch.randn(5,13,768),clap=torch.randn(5,512)))
        loss=model.objective(out,torch.tensor(labels))
    expected=out['v_w'] if variant=='E1' else out['v_c'] if variant=='E2' else torch.cat((out['v_w'],out['v_c']),-1)
    assert torch.equal(out['features'],expected)
    assert out['features'].shape==(5,train.models.DIMENSIONS[variant])
    y=torch.tensor(labels);mask=y==0
    js=(js_divergence(out['p_w'],out['p_c'])*mask).sum()/mask.sum().clamp_min(1)
    bce=F.binary_cross_entropy_with_logits(out['logit'].float(),y.float())
    assert torch.equal(loss['total'],bce+.1*js) and torch.equal(loss['bonafide'],js)
    assert loss['semantic']==0 and loss['total'].dtype==torch.float32
    assert out['logit'].dtype==torch.bfloat16
    loss['total'].backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert sum(p.numel() for p in model.parameters())==train.models.PARAMETERS[variant]
    config=model.configuration()
    assert config['relation_dimension']==0 and not config['anchors_fed_to_classifier']
    assert not config['relation_features_computed'] and config['both_audio_branches_retained']
    assert config['bonafide_weight']==.1 and config['semantic_weight']==0
    assert not hasattr(model.backend,'fusion')


def test_clap_classifier_and_auxiliary_wavlm_have_separate_gradient_paths():
    model=train.models.build_model('E2',unit_vectors(torch.randn(8,512))).eval()
    out=model(dict(wavlm=torch.randn(5,13,768),clap=torch.randn(5,512)));labels=torch.zeros(5)
    loss=model.objective(out,labels)
    loss['detection'].backward(retain_graph=True)
    assert all(p.grad is None for p in model.backend.adapter.parameters())
    assert all(p.grad is None for p in model.layer_fusion.parameters())
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in model.backend.classifier.parameters())
    model.zero_grad(set_to_none=True);loss['bonafide'].backward()
    assert all(p.grad is None for p in model.backend.classifier.parameters())
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in model.backend.adapter.parameters())
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in model.layer_fusion.parameters())


def test_common_fresh_initialization_and_anchor_distributions():
    fixed=unit_vectors(torch.randn(8,512));batch=dict(wavlm=torch.randn(7,13,768),clap=torch.randn(7,512))
    torch.manual_seed(1234);reference=LossAblation('C2',fixed).eval();rng=torch.get_rng_state()
    with torch.autocast('cpu',dtype=torch.bfloat16):expected=reference(batch)
    for variant in train.models.VARIANTS:
        torch.manual_seed(1234);model=train.models.build_model(variant,fixed).eval()
        assert torch.equal(torch.get_rng_state(),rng)
        for k,v in reference.backend.adapter.state_dict().items():assert torch.equal(v,model.backend.adapter.state_dict()[k])
        for k,v in reference.layer_fusion.state_dict().items():assert torch.equal(v,model.layer_fusion.state_dict()[k])
        for i in range(4,len(reference.backend.classifier)):
            for k,v in reference.backend.classifier[i].state_dict().items():assert torch.equal(v,model.backend.classifier[i].state_dict()[k])
        with torch.autocast('cpu',dtype=torch.bfloat16):out=model(batch)
        for key in ('v_w','v_c','p_w','p_c','routing'):assert torch.equal(out[key],expected[key])


def bank(fold):
    result={}
    for domain in train.core.FOLDS[fold]['sources']:
        for split in ('train','dev'):
            ids=[f'{domain}_{split}_{7-i}' for i in range(7)];labels=torch.arange(7)%2
            result[domain,split]=FeatureSplit(list(zip(ids,labels.tolist())),ids,labels,
                torch.arange(7)[:,None].repeat(1,3 if split=='train' else 1),torch.randn(7,13,768),torch.randn(7,512))
    return result


@pytest.mark.parametrize('variant',train.models.VARIANTS)
@pytest.mark.parametrize('fold',tuple(train.core.FOLDS))
def test_twelve_fits_selected_reload_canonical_export_and_calibration(tmp_path,monkeypatch,variant,fold):
    data=bank(fold);fixed=unit_vectors(torch.randn(8,512));run=tmp_path/variant/fold/'1234'
    monkeypatch.setattr(train,'PROTOTYPE_SHA256',hashlib.sha256(fixed.numpy().tobytes()).hexdigest())
    proof=tmp_path/'proof.json'
    train.core.save_json(proof,dict(passed=True,fold=fold,variant=variant,device='cpu',
        trainable_parameters=train.models.PARAMETERS[variant],full_source_dev_reload_bit_exact=True,
        probe_weights_used_for_final_training=False,target_access=False,code_sha256={},cache_completion_sha256=None))
    p=dict(code_sha256={},source_validation_record=str(proof),source_validation_sha256=train.core.checkpoint_digest(proof))
    with train.controls():
        done=train.core.fit(data,fixed,run,fold,variant,p,'cpu',logging.getLogger('fit'),max_epochs=1,patience=1)
        assert train.verify_completion(run,fold,variant,train.core.labels_for(data,fold))==done
        assert done['selected_checkpoint_reloaded_and_source_verified'] and not done['target_access']
        with pytest.raises(FileExistsError):train.core.fit(data,fixed,run,fold,variant,p,'cpu',logging.getLogger('fit'))
        (run/'source_calibration.json').write_text('{}')
        with pytest.raises(ValueError):train.verify_completion(run,fold,variant,train.core.labels_for(data,fold))


@pytest.mark.parametrize('variant',train.models.VARIANTS)
def test_discarded_cpu_preflight(variant):
    with train.controls():
        p=train.core.preflight(bank('f1'),unit_vectors(torch.randn(8,512)),'f1',variant,{'code_sha256':{}},'cpu',logging.getLogger('preflight'))
    assert p['passed'] and p['full_source_dev_reload_bit_exact'] and not p['probe_weights_used_for_final_training']
    assert p['losses']['semantic']==0 and p['losses']['bonafide']>=0


@pytest.mark.parametrize('variant',train.models.VARIANTS)
def test_target_head_matches_source_bf16_precision_including_tail(variant):
    model=train.models.build_model(variant,unit_vectors(torch.randn(8,512))).eval();n=135
    d=FeatureSplit([],list(map(str,range(n))),torch.arange(n)%2,torch.arange(n)[:,None],torch.randn(n,13,768),torch.randn(n,512))
    expected,_=score_probe(model,FeatureBatches([d],'concat','cpu',training=False,seed=1234))
    actual=ev.shared.score_arrays(model,dict(wavlm_layers=d.wavlm.numpy(),clap_projected=d.clap.numpy()),'cpu',batch_size=132)
    assert np.array_equal(actual,expected.numpy())


def test_source_parity_failure_blocks_target(tmp_path,monkeypatch):
    monkeypatch.setattr(ev,'OUTPUT',tmp_path/'eval');monkeypatch.setattr(ev,'guards',lambda *a:None)
    monkeypatch.setattr(ev,'verify_fit',lambda *a:(tmp_path,{}, {},SimpleNamespace(to=lambda *a:None)))
    monkeypatch.setattr(train,'wait_resources',lambda *a,**k:None);monkeypatch.setattr(ev.shared,'runtime',lambda:None)
    monkeypatch.setattr(ev.shared,'source_reload',lambda *a:{'passed':False})
    monkeypatch.setattr(ev.shared,'finish_evaluation',lambda *a,**k:pytest.fail('target reached before source parity'))
    with pytest.raises(ValueError,match='ALL-source parity'):ev.evaluate_one('f1','E1',{},None,{})
    assert not (tmp_path/'eval').exists()


def test_existing_target_attempt_and_failed_producer_preserved(tmp_path,monkeypatch):
    monkeypatch.setattr(ev,'OUTPUT',tmp_path)
    (tmp_path/'E1_wavlm_embedding/f1/1234').mkdir(parents=True)
    with pytest.raises(FileExistsError):ev.evaluate_one('f1','E1',{},None,{})
    monkeypatch.setattr(train,'LAUNCH',tmp_path)
    train.core.save_json(tmp_path/'exit.json',dict(verified_complete=False,process_exit=1))
    monkeypatch.setattr(ev,'canonical_score_labels',lambda *a:pytest.fail('producer gate bypassed'))
    with pytest.raises(ValueError,match='producer required'):ev.verify_fit('f1','E1')


def test_registry_restored_on_exception():
    before={k:getattr(train.core,k) for k in ('STUDY','CORE','FAMILY','build_model','verify_completion')}
    with pytest.raises(RuntimeError):
        with train.controls():
            assert train.core.CORE[1:]==('E1','E2','E3')
            raise RuntimeError('synthetic')
    for key,value in before.items():assert getattr(train.core,key) is value
