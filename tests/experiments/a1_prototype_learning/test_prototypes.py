"""CPU-only paired model, source/export, dependency and target hold contracts."""
import hashlib
import json
import logging
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from audio_deepfake_detection.lacf.probes import FeatureSplit
from audio_deepfake_detection.experiments.lacf_moe_ablations.model import Ablation
from audio_deepfake_detection.experiments.a1_prototype_learning.model import *
from scripts.experiments.a1_prototype_learning import engine as e,common,prior,train,evaluate,report,reuse

@pytest.fixture(autouse=True)
def threads():torch.set_num_threads(2)

def bank(fold,n=9):
    g=torch.Generator().manual_seed(123)
    return {(d,s):FeatureSplit([(str(i),i%2)for i in range(n)],[f'{d}_{s}_{n-i}'for i in range(n)],torch.arange(n)%2,
        torch.arange(n)[:,None].repeat(1,3 if s=='train'else 1),torch.randn(n,13,768,generator=g),torch.randn(n,512,generator=g))
        for d in e.FOLDS[fold]['sources']for s in('train','dev')}

def test_exact_twenty_four_case_matrix():
    cases=[c for h in ASSIGNMENTS for f in e.FOLDS for c in fresh_cases(h,f)]
    assert len(cases)==len(set(cases))==24
    assert set(cases)=={(m,f,s)for m in MODELS for f in e.FOLDS for s in SEEDS}
    assert all(len([c for f in ASSIGNMENTS[h]for c in fresh_cases(h,f)])==12 for h in ASSIGNMENTS)
    assert PARAMETERS==dict(random_fixed_A1=965556,random_learnable_A1=969652)

@pytest.mark.parametrize('seed',SEEDS)
def test_private_bank_rng_pair_and_semantic_common_initialization(seed):
    e.seed_all(seed);before=torch.get_rng_state().clone();fixed=random_prototypes()
    assert torch.equal(before,torch.get_rng_state())
    models=[]
    for arm in MODELS:
        e.seed_all(seed);models.append(factory(arm,fixed))
    a,b=models
    assert all(torch.equal(v,b.state_dict()[k])for k,v in a.state_dict().items())
    e.seed_all(seed);semantic=Ablation('A3',fixed)
    for k,v in semantic.named_parameters():assert torch.equal(v,dict(a.named_parameters())[k])
    assert not a.prototypes.requires_grad and b.prototypes.requires_grad
    assert sum(p.numel()for p in a.parameters())==965556 and sum(p.numel()for p in b.parameters())==969652
    batch=next(iter(e.loader(bank('f1'),'f1',seed,'cpu',training=True)))
    e.seed_all(999)
    with torch.autocast('cpu',dtype=torch.bfloat16):out_a=a(batch);loss_a=a.objective(out_a,batch['labels'])
    e.seed_all(999)
    with torch.autocast('cpu',dtype=torch.bfloat16):out_b=b(batch);loss_b=b.objective(out_b,batch['labels'])
    assert torch.equal(out_a['logit'],out_b['logit'])and torch.equal(out_a['features'],out_b['features'])
    assert out_a['features'].shape[-1]==8 and loss_a['semantic']==loss_a['bonafide']==0
    assert torch.equal(loss_a['total'],loss_b['total'])
    loss_a['total'].backward();loss_b['total'].backward()
    for k,v in a.named_parameters():assert torch.equal(v.grad,dict(b.named_parameters())[k].grad)
    assert b.prototypes.grad is not None and b.prototypes.grad.abs().sum()>0 and torch.isfinite(b.prototypes.grad).all()
    assert a.prototypes.grad is None
    before=a.prototypes.clone();e.make_optimizer(a).step();e.make_optimizer(b).step()
    assert torch.equal(before,a.prototypes)and not torch.equal(before,b.prototypes)
    assert torch.allclose(b.effective_prototypes().norm(dim=-1),torch.ones(8),atol=1e-6,rtol=1e-6)
    # CLAP cannot affect this WavLM-only condition.
    a.eval();changed={**batch,'clap':batch['clap']*1000}
    with torch.autocast('cpu',dtype=torch.bfloat16):assert torch.equal(a(batch)['logit'],a(changed)['logit'])

@pytest.mark.parametrize('seed',SEEDS)
def test_sampler_and_shared_weights_are_paired_across_arms(seed):
    data=bank('f1');a=e.loader(data,'f1',seed,'cpu',training=True);b=e.loader(data,'f1',seed,'cpu',training=True)
    for _ in range(3):assert torch.equal(next(iter(a))['wavlm'],next(iter(b))['wavlm'])
    assert a.sampler.generator.initial_seed()==seed and a.view_generator.initial_seed()==seed+1

@pytest.mark.parametrize('model,fold,seed',sorted(e.AUTHORIZED_FRESH))
def test_all24_source_preflight_fit_selected_reload_canonical_calibration_and_tamper(tmp_path,monkeypatch,model,fold,seed):
    data=bank(fold);fixed=random_prototypes();cache=tmp_path/'cache';cache.mkdir();(cache/'complete.json').write_text('{}')
    monkeypatch.setattr(e,'CACHE',cache);monkeypatch.setattr(e,'fixed_prototypes',lambda p:(fixed,{}))
    p=dict(code_sha256={},cache=str(cache),cache_completion_sha256=e.checkpoint_digest(cache/'complete.json'))
    proof=e.preflight(data,fixed,model,fold,seed,p,'cpu',logging.getLogger('test'))
    assert proof['serialized_full_source_reload_bit_exact']and proof['prototype_updated']==(model=='random_learnable_A1')
    path=tmp_path/'proof.json';e.save_json(path,proof);p.update(source_validation_record=str(path),source_validation_sha256=e.checkpoint_digest(path))
    run=tmp_path/model/fold/str(seed);done=e.fit(data,fixed,run,model,fold,seed,p,'cpu',logging.getLogger('test'),max_epochs=1)
    cfg,verified,state=e.verify_training(run,model,fold,seed,e.labels_for(data,fold))
    assert done==verified and cfg['seed_plan']==[1234,42,2026]and cfg['model']['classifier']==[8,64,16,1]
    assert cfg['model']['clap_audio_enabled']is False and cfg['model']['trainable_parameters']==PARAMETERS[model]
    assert not cfg['resume']and not cfg['target_access']and cfg['physical_cache_crop_seed']==1234
    with pytest.raises(FileExistsError):e.fit(data,fixed,run,model,fold,seed,p,'cpu',None,max_epochs=1)
    (run/'prototype_state.json').write_text('{}')
    with pytest.raises(ValueError):e.verify_training(run,model,fold,seed,e.labels_for(data,fold))

@pytest.mark.parametrize('model',MODELS)
def test_native_source_target_scores_bit_exact_with_incomplete_batch(model):
    data=bank('f1',135);net=e.build_model(model,random_prototypes(),'cpu');scores,_=e.score_sources(net,data,'f1',42,'cpu')
    for domain in e.FOLDS['f1']['sources']:
        ds=data[domain,'dev'];other=e.target_helpers.score_arrays(net,dict(wavlm_layers=ds.wavlm.numpy(),clap_projected=ds.clap.numpy()),'cpu','weighted')
        assert np.array_equal(scores[domain].numpy(),other)

def test_bank_identity_and_nonfinite_checks():
    for arm in MODELS:
        with pytest.raises(ValueError):factory(arm,torch.eye(8,512))
    net=factory(MODELS[1],random_prototypes())
    with torch.no_grad():net.prototypes.zero_()
    with pytest.raises(ValueError):net.effective_prototypes()

def test_failed_source_gate_never_accesses_target(tmp_path,monkeypatch):
    model=MODELS[0];fixed=random_prototypes();state=dict(model_state_dict=factory(model,fixed).state_dict())
    monkeypatch.setattr(e,'verify_training',lambda *a:({'provenance':{}},{},state));monkeypatch.setattr(e,'fixed_prototypes',lambda p:(fixed,{}))
    monkeypatch.setattr(e,'score_sources',lambda *a:(_ for _ in()).throw(ValueError('source parity failed')))
    monkeypatch.setattr(e.target_helpers,'verify_producer',lambda *a:pytest.fail('Target accessed early'))
    with pytest.raises(ValueError,match='source parity'):e.evaluate(tmp_path,tmp_path/'target',model,'f1',42,bank('f1'),{},'cpu',None)
    assert not(tmp_path/'target').exists()

def test_transferred_source_pid_not_interpreted_locally(tmp_path,monkeypatch):
    monkeypatch.setattr(e,'FAMILY',tmp_path);root=tmp_path/'launch/ssh1';root.mkdir(parents=True)
    e.save_json(root/'provenance.json',dict(host='remote-source-host'))
    e.save_json(root/'started.json',dict(pid=123,start_ticks='456'))
    e.save_json(root/'exit.json',dict(verified_complete=True,process_exit=0,logger_exit=0));e.save_json(root/'complete.json',dict(completed_fits=12,runs=[dict(model=m,fold=f,seed=s,completion_sha256='digest')for f in e.ASSIGNMENTS['ssh1']for m,_,s in e.fresh_cases('ssh1',f)]))
    monkeypatch.setattr(e,'checkpoint_digest',lambda p:'digest')
    monkeypatch.setattr(common,'ticks',lambda pid:pytest.fail('Remote PID checked locally'))
    assert common.source_exit('ssh1')['completed_fits']==12

@pytest.mark.parametrize('used_live',(0,8,13,26,28))
def test_resource_admission_reserves_live_peak_and_host_ram(used_live):
    g=common.GiB;free=(34-used_live)*g
    assert common.admission(free,100*g,used_live*g,0,True,70*g)
    assert not common.admission(free-3*g,100*g,used_live*g,0,True,70*g)
    assert not common.admission(free,81*g,used_live*g,0,True,70*g)
    assert not common.admission(free,100*g,used_live*g,0,True,0,[999])

@pytest.mark.parametrize('failure',('failed_exit','reused_pid','changed_guard','missing_exit'))
def test_original_a7_failure_holds_before_gpu(tmp_path,monkeypatch,failure):
    root=tmp_path/'outputs/experiments/prior';base=root/'launch/ssh1';base.mkdir(parents=True)
    provenance=base/'provenance.json';provenance.write_text('{}');code=tmp_path/'code.py';code.write_text('original')
    bound=dict(host=prior.socket.gethostname(),host_key='ssh1',root=str(root),code_sha256={'code.py':hashlib.sha256(code.read_bytes()).hexdigest()},
        provenance_sha256=hashlib.sha256(provenance.read_bytes()).hexdigest(),stages={'launch/ssh1':dict(worker={'pid':123,'start_ticks':'456'},pipeline=None)})
    if failure=='changed_guard':code.write_text('changed')
    if failure=='failed_exit':(base/'exit.json').write_text(json.dumps(dict(verified_complete=False,process_exit=1,logger_exit=0)))
    monkeypatch.setattr(prior,'ticks',lambda pid:'wrong'if failure=='reused_pid'else None)
    with pytest.raises(ValueError):prior.state(bound)

def test_successful_source_exit_alone_cannot_release_prior_target_pipeline(tmp_path,monkeypatch):
    root=tmp_path/'outputs/experiments/prior';base=root/'launch/ssh2';base.mkdir(parents=True);(base/'provenance.json').write_text('{}')
    ev=root/'evaluations/launch';ev.mkdir(parents=True)
    (base/'exit.json').write_text(json.dumps(dict(verified_complete=True,process_exit=0,logger_exit=0)));(base/'complete.json').write_text(json.dumps(dict(completed_fits=4)))
    bound=dict(host=prior.socket.gethostname(),host_key='ssh2',root=str(root),code_sha256={},provenance_sha256=hashlib.sha256((base/'provenance.json').read_bytes()).hexdigest(),stages={'launch/ssh2':dict(worker={'pid':1,'start_ticks':'a'},pipeline=None),'evaluations/launch':dict(worker={'pid':2,'start_ticks':'b'},pipeline=None)})
    monkeypatch.setattr(prior,'ticks',lambda pid:'b'if pid==2 else None)
    assert prior.state(bound)['ready']is False

def test_final_aggregation_seed_sd_and_complete_matrix(monkeypatch):
    monkeypatch.setattr(report,'flat_metrics',lambda r:{'target.eer':r['v']})
    reports={(m,f,s):{'v':.1*i+.01*j}for m in report.MODELS for i,f in enumerate(e.FOLDS)for j,s in enumerate(SEEDS)}
    result=report.aggregate(reports);x=result['models'][MODELS[0]]['equal_fold_mean']['target.eer']
    assert x['mean']==pytest.approx(.16)and x['sample_std']==pytest.approx(.01)and result['fresh_fits']==24
    reports.pop((MODELS[1],'f4',2026))
    with pytest.raises(ValueError):report.aggregate(reports)


def test_incomplete_source_matrix_holds_all_targets(tmp_path,monkeypatch):
    monkeypatch.setattr(e,'FAMILY',tmp_path);root=tmp_path/'launch/ssh1';root.mkdir(parents=True)
    e.save_json(root/'exit.json',dict(verified_complete=True,process_exit=0,logger_exit=0));e.save_json(root/'complete.json',dict(completed_fits=12,runs=[]))
    with pytest.raises(ValueError,match='twelve-case'):common.source_exit('ssh1')


def test_effective_prototype_direction_not_norm_controls_temperature():
    a=factory(MODELS[1],random_prototypes());a.eval()
    initial=a.effective_prototypes().detach().clone()
    with torch.no_grad():a.prototypes.mul_(torch.arange(1,9)[:,None])
    assert torch.allclose(initial,a.effective_prototypes(),atol=1e-7,rtol=1e-6)


def test_target_waits_for_full_transfer_not_early_exit_record(tmp_path,monkeypatch):
    monkeypatch.setattr(e,'FAMILY',tmp_path);seen=[];monkeypatch.setattr(common,'source_exit',lambda h:seen.append(h))
    for host in('ssh1','ssh2'):
        p=tmp_path/'launch'/host;p.mkdir(parents=True);e.save_json(p/'exit.json',{})
    def stop(_):
        assert seen==['ssh2'];raise RuntimeError('transfer incomplete')
    monkeypatch.setattr(evaluate.time,'sleep',stop)
    with pytest.raises(RuntimeError,match='transfer incomplete'):evaluate.wait_sources()
