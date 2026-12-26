"""BCE-only math, common initialization, all-fold export and target gates."""

import hashlib
import json
import logging
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from audio_deepfake_detection.experiments.lacf_moe_ablations.additional_model import build_model as historical
from audio_deepfake_detection.lacf.model import entropy, js_divergence, unit_vectors
from audio_deepfake_detection.lacf.probes import FeatureBatches, FeatureSplit, score_probe
from scripts.experiments.lacf_moe_relation_bce import train, evaluate as ev


@pytest.fixture(autouse=True)
def threads():torch.set_num_threads(2)


@pytest.mark.parametrize('variant', train.models.VARIANTS)
@pytest.mark.parametrize('labels', [[0,1,0,1,0], [1,1,1,1,1], [0,0,0,0,0]])
def test_features_gradients_and_exact_bce_without_auxiliary_losses(variant, labels):
    model=train.models.build_model(variant,unit_vectors(torch.randn(8,512)))
    batch=dict(wavlm=torch.randn(5,13,768),clap=torch.randn(5,512))
    with torch.autocast('cpu',dtype=torch.bfloat16):out=model(batch);loss=model.objective(out,torch.tensor(labels))
    p,q=out['p_w'],out['p_c']
    extra=[js_divergence(p,q)[:,None]] if variant=='B7' else [entropy(p)[:,None],entropy(q)[:,None]]
    assert torch.equal(out['features'],torch.cat([p,q,*extra],-1))
    assert out['features'].shape==(5,train.models.DIMENSIONS[variant])
    assert out['logit'].dtype==torch.bfloat16 and loss['total'].dtype==torch.float32
    assert loss['semantic']==loss['bonafide']==0
    assert torch.equal(loss['total'],F.binary_cross_entropy_with_logits(out['logit'].float(),torch.tensor(labels).float()))
    loss['total'].backward()
    assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in model.parameters())
    assert sum(p.numel() for p in model.parameters())==train.models.PARAMETERS[variant]
    config=model.configuration();assert config['objective']=='detection BCE only'
    assert config['semantic_weight']==config['bonafide_weight']==0
    assert not config['semantic_loss'] and not config['bonafide_loss']


def test_same_b3_initialization_branches_and_rng():
    fixed=unit_vectors(torch.randn(8,512));batch=dict(wavlm=torch.randn(7,13,768),clap=torch.randn(7,512))
    torch.manual_seed(1234);reference=historical('B3',fixed).eval();rng=torch.get_rng_state()
    with torch.autocast('cpu',dtype=torch.bfloat16):expected=reference(batch)
    for variant in train.models.VARIANTS:
        torch.manual_seed(1234);model=train.models.build_model(variant,fixed).eval()
        assert torch.equal(torch.get_rng_state(),rng)
        for k,v in reference.adapter.state_dict().items():assert torch.equal(v,model.backend.adapter.state_dict()[k])
        for k,v in reference.layer_fusion.state_dict().items():assert torch.equal(v,model.layer_fusion.state_dict()[k])
        for i in range(4,len(reference.classifier)):
            for k,v in reference.classifier[i].state_dict().items():assert torch.equal(v,model.backend.classifier[i].state_dict()[k])
        with torch.autocast('cpu',dtype=torch.bfloat16):actual=model(batch)
        for k in ('p_w','p_c','v_w','v_c','routing'):assert torch.equal(expected[k],actual[k])


def test_registry_restored_even_on_failure():
    before={k:getattr(train.core,k) for k in ('STUDY','CORE','FAMILY','build_model','verify_completion')}
    with pytest.raises(RuntimeError):
        with train.controls():
            assert train.core.CORE[1:]==('B7','B8')
            raise RuntimeError('synthetic')
    for k,v in before.items():assert getattr(train.core,k) is v


@pytest.mark.parametrize('variant',train.models.VARIANTS)
def test_discarded_source_preflight_checks_bce_and_reload(variant):
    data=bank('f1');fixed=unit_vectors(torch.randn(8,512))
    with train.controls():
        proof=train.core.preflight(data,fixed,'f1',variant,{'code_sha256':{}},'cpu',logging.getLogger('preflight'))
    assert proof['passed'] and proof['full_source_dev_reload_bit_exact']
    assert proof['losses']['semantic']==proof['losses']['bonafide']==0
    assert proof['probe_weights_used_for_final_training'] is False


def bank(fold):
    result={}
    for d in train.core.FOLDS[fold]['sources']:
        for split in ('train','dev'):
            y=torch.arange(7)%2;ids=[f'{d}_{split}_{7-i}' for i in range(7)]
            result[d,split]=FeatureSplit(list(zip(ids,y.tolist())),ids,y,
                torch.arange(7)[:,None].repeat(1,3 if split=='train' else 1),torch.randn(7,13,768),torch.randn(7,512))
    return result


@pytest.mark.parametrize('fold',tuple(train.core.FOLDS))
@pytest.mark.parametrize('variant',train.models.VARIANTS)
def test_fresh_all_fold_fit_export_calibration_and_tamper(tmp_path,monkeypatch,fold,variant):
    data=bank(fold);fixed=unit_vectors(torch.randn(8,512))
    monkeypatch.setattr(train,'PROTOTYPE_SHA256',hashlib.sha256(fixed.numpy().tobytes()).hexdigest())
    proof=tmp_path/'preflight.json'
    report=dict(passed=True,fold=fold,variant=variant,device='cpu',trainable_parameters=train.models.PARAMETERS[variant],
        full_source_dev_reload_bit_exact=True,probe_weights_used_for_final_training=False,target_access=False,
        code_sha256={},cache_completion_sha256=None)
    train.core.save_json(proof,report)
    provenance=dict(code_sha256={},source_validation_record=str(proof),source_validation_sha256=train.core.checkpoint_digest(proof))
    run=tmp_path/variant/fold/'1234'
    with train.controls():
        done=train.core.fit(data,fixed,run,fold,variant,provenance,'cpu',logging.getLogger('bce_test'),max_epochs=1,patience=1)
        assert train.verify_completion(run,fold,variant,train.core.labels_for(data,fold))==done
        assert done['selected_checkpoint_reloaded_and_source_verified'] and not done['target_access']
        with pytest.raises(FileExistsError):train.core.fit(data,fixed,run,fold,variant,provenance,'cpu',logging.getLogger('bce_test'),max_epochs=1)
        p=run/'source_calibration.json';p.write_text('{}')
        with pytest.raises(ValueError):train.verify_completion(run,fold,variant,train.core.labels_for(data,fold))


@pytest.mark.parametrize('variant',train.models.VARIANTS)
def test_cached_target_head_preserves_source_precision_and_tail(variant):
    model=train.models.build_model(variant,unit_vectors(torch.randn(8,512))).eval();n=135
    data=FeatureSplit([],list(map(str,range(n))),torch.arange(n)%2,torch.arange(n)[:,None],torch.randn(n,13,768),torch.randn(n,512))
    expected,_=score_probe(model,FeatureBatches([data],'concat','cpu',training=False,seed=1234))
    actual=ev.shared.score_arrays(model,dict(wavlm_layers=data.wavlm.numpy(),clap_projected=data.clap.numpy()),'cpu',batch_size=132)
    assert np.array_equal(expected.numpy(),actual)


def test_failed_fresh_source_parity_blocks_any_target_read(tmp_path,monkeypatch):
    monkeypatch.setattr(ev,'OUTPUT',tmp_path/'eval');monkeypatch.setattr(ev,'guards',lambda *a:None)
    monkeypatch.setattr(ev,'verify_fit',lambda *a:(tmp_path,{}, {},SimpleNamespace(to=lambda *a:None)))
    monkeypatch.setattr(train,'wait_resources',lambda *a,**k:None);monkeypatch.setattr(ev.shared,'runtime',lambda:None)
    monkeypatch.setattr(ev.shared,'source_reload',lambda *a:{'passed':False})
    monkeypatch.setattr(ev.shared,'finish_evaluation',lambda *a,**k:pytest.fail('target reached before source gate'))
    with pytest.raises(ValueError,match='ALL-source parity'):ev.evaluate_one('f1','B7',{},None,{})
    assert not (tmp_path/'eval').exists()


def test_existing_target_attempt_preserved(tmp_path,monkeypatch):
    monkeypatch.setattr(ev,'OUTPUT',tmp_path)
    (tmp_path/'B7_anchor_pair_js/f1/1234').mkdir(parents=True)
    monkeypatch.setattr(ev,'guards',lambda *a:pytest.fail('existing output not checked first'))
    with pytest.raises(FileExistsError):ev.evaluate_one('f1','B7',{},None,{})


@pytest.mark.parametrize('bad', ['exit','logger','unverified','incomplete'])
def test_failed_or_incomplete_producer_blocks_target(tmp_path,monkeypatch,bad):
    monkeypatch.setattr(train,'LAUNCH',tmp_path)
    record=dict(process_exit=0,logger_exit=0,verified_complete=True)
    if bad=='exit':record['process_exit']=1
    if bad=='logger':record['logger_exit']=1
    if bad=='unverified':record['verified_complete']=False
    train.core.save_json(tmp_path/'exit.json',record)
    train.core.save_json(tmp_path/'complete.json',dict(completed_fits=7 if bad=='incomplete' else 8))
    monkeypatch.setattr(ev,'canonical_score_labels',lambda *a:pytest.fail('producer gate bypassed'))
    with pytest.raises(ValueError,match='producer required'):ev.verify_fit('f1','B7')


def test_unknown_compute_job_and_ram_reserve_wait(monkeypatch):
    stage=[0];monkeypatch.setattr(train.core,'guards',lambda *a:None)
    monkeypatch.setattr(train.core,'read',lambda *a:{'a':{'pid':1},'b':{'pid':2}})
    monkeypatch.setattr(train,'ram_available',lambda:(10 if stage[0]==0 else 80)*1024**3)
    def query(args,**kwargs):
        if '--query-gpu=memory.free' in args:return '35000'
        return '99, 1000\n' if not stage[0] else ''
    monkeypatch.setattr(train.subprocess,'check_output',query)
    monkeypatch.setattr(train.time,'sleep',lambda *a:stage.__setitem__(0,stage[0]+1))
    train.wait_resources({},additional_ram=50*1024**3);assert stage[0]==1
