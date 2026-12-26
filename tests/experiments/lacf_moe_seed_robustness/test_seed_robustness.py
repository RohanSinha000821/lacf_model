"""Synthetic CPU checks; these do not establish real-source CUDA parity."""
import hashlib
import json
import logging
import statistics
from pathlib import Path
import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F
from audio_deepfake_detection.lacf.model import js_divergence,unit_vectors
from audio_deepfake_detection.lacf.probes import FeatureSplit
from scripts.experiments.lacf_moe_seed_robustness import engine as e,train,evaluate,reuse,report

@pytest.fixture(autouse=True)
def threads():torch.set_num_threads(2)

def bank(fold,n=7):
    return {(d,s):FeatureSplit([(str(i),i%2)for i in range(n)], [f'{d}_{s}_{n-i}'for i in range(n)],torch.arange(n)%2,
        torch.arange(n)[:,None].repeat(1,3 if s=='train'else 1),torch.randn(n,13,768),torch.randn(n,512))
        for d in e.FOLDS[fold]['sources']for s in ('train','dev')}

def test_authorized_matrix_exactly36_plus12_reuse():
    cases=[c for h in ('ssh1','ssh2')for f in e.FOLDS for c in e.fresh_cases(h,f)]
    assert len(cases)==len(set(cases))==36
    historical={(m,f,1234)for m in ('LACF','A1','A4')for f in e.FOLDS}
    assert not set(cases)&historical
    assert set(cases)|historical=={(m,f,s)for m in e.MODELS for f in e.FOLDS for s in e.SEEDS}
    assert sum(c[2]==1234 for c in cases)==4

@pytest.mark.parametrize('model',e.MODELS)
def test_exact_bce_gradients_and_inventory(model):
    fixed=unit_vectors(torch.randn(8,512));net=e.factory(model,fixed)
    b=dict(wavlm=torch.randn(7,13,768),clap=torch.randn(7,512));y=torch.arange(7)%2
    with torch.autocast('cpu',dtype=torch.bfloat16):out=net(b);loss=net.objective(out,y)
    assert out['logit'].dtype==torch.bfloat16 and loss['total'].dtype==torch.float32
    assert loss['semantic']==loss['bonafide']==0
    assert torch.equal(loss['total'],F.binary_cross_entropy_with_logits(out['logit'].float(),y.float()))
    loss['total'].backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all()for p in net.parameters())
    assert sum(p.numel()for p in net.parameters())==e.PARAMETERS[model]
    if model=='A7':
        assert isinstance(net.backend.classifier[0],nn.Identity)
        assert torch.equal(out['features'],js_divergence(out['p_w'],out['p_c'])[:,None])
        assert out['features'].shape==(7,1) and out['features'].std()>0
        assert net.backend.classifier[1].weight.grad.abs().sum()>0
    if model in ('A1','A4'):
        assert 'p_c'not in out and 'v_c'not in out
        changed=net.eval()({**b,'clap':b['clap']*0})['logit'];original=net(b)['logit']
        assert torch.equal(changed,original)

@pytest.mark.parametrize('model',e.MODELS)
def test_seed_controls_init_dropout_sampler_and_logical_views(model):
    b=bank('f1');fixed=unit_vectors(torch.randn(8,512));records=[]
    for seed in e.SEEDS:
        e.seed_all(seed);net=e.build_model(model,fixed,'cpu');stream=e.loader(b,'f1',seed,'cpu',training=True)
        assert stream.sampler.generator.initial_seed()==seed and stream.view_generator.initial_seed()==seed+1
        records.append((net.state_dict(),torch.get_rng_state().clone(),next(iter(stream))['wavlm'].clone()))
        e.seed_all(seed);fresh=e.build_model(model,fixed,'cpu')
        assert all(torch.equal(v,fresh.state_dict()[k])for k,v in records[-1][0].items())
    for i in (1,2):
        assert any(not torch.equal(v,records[i][0][k])for k,v in records[0][0].items())
        assert not torch.equal(records[0][1],records[i][1])
        assert not torch.equal(records[0][2],records[i][2])

@pytest.mark.parametrize('model',('LACF','A1','A4'))
def test_historical_factory_and_training_math_unchanged(model):
    b=bank('f1');fixed=unit_vectors(torch.randn(8,512))
    e.seed_all(1234);old=e.factory(model,fixed)
    oldloss=e.train_epoch(old,e.loader(b,'f1',1234,'cpu',training=True),e.make_optimizer(old),'cpu',accumulation_steps=1)
    e.seed_all(1234);new=e.build_model(model,fixed,'cpu')
    newloss=e.train_epoch(new,e.loader(b,'f1',1234,'cpu',training=True),e.make_optimizer(new),'cpu',accumulation_steps=1)
    assert oldloss==newloss and all(torch.equal(v,new.state_dict()[k])for k,v in old.state_dict().items())

@pytest.mark.parametrize('model,fold,seed',sorted(e.AUTHORIZED_FRESH))
def test_fresh_source_fit_reload_export_calibration_and_tamper(tmp_path,monkeypatch,fold,model,seed):
    b=bank(fold);fixed=unit_vectors(torch.randn(8,512));logger=logging.getLogger('synthetic')
    if model=='A7':
        # Span low/high JS deliberately; tiny random-only BF16 toy samples can
        # quantize to a constant score, for which z-transfer is undefined.
        e.seed_all(seed);initial=e.factory(model,fixed).eval()
        for ds in b.values():
            with torch.no_grad(),torch.autocast('cpu',dtype=torch.bfloat16):v=initial(dict(wavlm=ds.wavlm,clap=ds.clap))['v_w']
            ds.clap.copy_(v);ds.clap[1::2]=fixed[0]
    cache=tmp_path/'cache';cache.mkdir();(cache/'complete.json').write_text('{}');monkeypatch.setattr(e,'CACHE',cache)
    monkeypatch.setattr(e,'fixed_prototypes',lambda p:(fixed,{}))
    # The constructor stores the exact normalized fixed prototype buffer.
    values=e.factory('LACF',fixed).backend.prototypes
    monkeypatch.setattr(e,'PROTOTYPE_SHA256',hashlib.sha256(values.numpy().tobytes()).hexdigest())
    p=dict(code_sha256={},cache=str(cache),cache_completion_sha256=e.checkpoint_digest(cache/'complete.json'))
    proof=e.preflight(b,fixed,model,fold,seed,p,'cpu',logger);assert proof['passed'] and proof['serialized_full_source_reload_bit_exact']
    path=tmp_path/'preflight.json';e.save_json(path,proof);p.update(source_validation_record=str(path),source_validation_sha256=e.checkpoint_digest(path))
    run=tmp_path/model/fold/str(seed);done=e.fit(b,fixed,run,model,fold,seed,p,'cpu',logger,max_epochs=1)
    cfg,verified,state=e.verify_training(run,model,fold,seed,e.labels_for(b,fold))
    assert done==verified and cfg['seed']==seed and cfg['physical_cache_crop_seed']==1234
    assert cfg['seed_plan']==[1234,42,2026] and not done['target_access']
    with pytest.raises(FileExistsError):e.fit(b,fixed,run,model,fold,seed,p,'cpu',logger,max_epochs=1)
    (run/'source_calibration.json').write_text('{}')
    with pytest.raises(ValueError):e.verify_training(run,model,fold,seed,e.labels_for(b,fold))

@pytest.mark.parametrize('model',e.MODELS)
def test_source_and_target_cached_batch_geometry_bitexact_with_tail(model):
    b=bank('f1',135);fixed=unit_vectors(torch.randn(8,512));net=e.build_model(model,fixed,'cpu')
    scores,_=e.score_sources(net,b,'f1',2026,'cpu')
    for d in e.FOLDS['f1']['sources']:
        data=b[d,'dev'];actual=e.target_helpers.score_arrays(net,dict(wavlm_layers=data.wavlm.numpy(),clap_projected=data.clap.numpy()),'cpu',e.INPUTS[model])
        assert np.array_equal(scores[d].numpy(),actual)

def test_oldseed_fit_is_rejected_before_creating_any_output(tmp_path):
    for m in ('LACF','A1','A4'):
        with pytest.raises(ValueError,match='historical'):e.fit({},None,tmp_path/m,m,'f1',1234,{},'cpu',None)
    assert not list(tmp_path.iterdir())

def test_fresh_source_failure_holds_target(tmp_path,monkeypatch):
    fixed=unit_vectors(torch.randn(8,512));state=dict(model_state_dict=e.factory('A7',fixed).state_dict())
    monkeypatch.setattr(e,'verify_training',lambda *args:({'provenance':{}},{},state))
    monkeypatch.setattr(e,'fixed_prototypes',lambda *args:(fixed,{}))
    def fail(*a,**k):raise ValueError('source parity failed')
    monkeypatch.setattr(e,'score_sources',fail)
    monkeypatch.setattr(e.target_helpers,'verify_producer',lambda *a:pytest.fail('target touched'))
    with pytest.raises(ValueError,match='source parity'):e.evaluate(tmp_path,tmp_path/'target','A7','f1',2026,bank('f1'),{},'cpu',None)
    assert not (tmp_path/'target').exists()

def test_failed_source_controller_holds_target(tmp_path,monkeypatch):
    monkeypatch.setattr(train,'LAUNCH',tmp_path)
    root=tmp_path/'ssh1';root.mkdir();e.save_json(root/'exit.json',dict(process_exit=1,logger_exit=0,verified_complete=False))
    e.save_json(root/'complete.json',dict(completed_fits=20))
    with pytest.raises(ValueError,match='Successful source'):evaluate.verify_producer('A7','f1',1234)

def test_summary_sample_sd_is_across_seed_means_not_domains(monkeypatch):
    monkeypatch.setattr(report,'flat_metrics',lambda r:{'target.eer':r['v']})
    reports={(m,f,s):{'v':.1*i+.01*j}for m in e.MODELS for i,f in enumerate(e.FOLDS)for j,s in enumerate(e.SEEDS)}
    result=report.aggregate(reports)
    for model in e.MODELS:
        x=result['models'][model]
        assert x['by_fold']['f1']['target.eer']['mean']==pytest.approx(.01)
        assert x['by_fold']['f1']['target.eer']['sample_std']==pytest.approx(.01)
        assert x['equal_fold_mean']['target.eer']['mean']==pytest.approx(.16)
        assert x['equal_fold_mean']['target.eer']['sample_std']==pytest.approx(.01)
    reports.pop(('A7','f4',2026))
    with pytest.raises(ValueError,match='48'):report.aggregate(reports)

def test_random_anchor_wait_never_initializes_cuda_and_rejects_reused_pid(tmp_path,monkeypatch):
    monkeypatch.setattr(train,'guard_random',lambda p:None);monkeypatch.setattr(train,'ticks',lambda p:'different')
    monkeypatch.setattr(torch.cuda,'is_available',lambda:pytest.fail('CUDA touched in CPU wait'))
    with pytest.raises(ValueError,match='PID reused'):train.wait_random(dict(host_key='ssh2',random_anchor_original=dict(pid=12,start_ticks='original')))


def test_reuse_preparation_creates_only_missing_parent(tmp_path,monkeypatch):
    path=tmp_path/'new_study/reuse_index.json'
    monkeypatch.setattr(reuse,'INDEX',path)
    monkeypatch.setattr(reuse,'inspect_case',lambda m,f:dict(model=m,fold=f,seed=1234))
    reuse.prepare()
    assert len(json.loads(path.read_text())['cases'])==12
    with pytest.raises(FileExistsError):reuse.prepare()
