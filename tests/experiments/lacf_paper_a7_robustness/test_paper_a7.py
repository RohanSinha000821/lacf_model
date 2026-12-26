"""Synthetic CPU contracts; not a substitute for actual-source GPU gates."""
import hashlib
import json
import logging
from pathlib import Path
import statistics
import numpy as np
import pytest
import torch
from torch.nn import functional as F
from audio_deepfake_detection.lacf.model import unit_vectors,js_divergence
from audio_deepfake_detection.lacf.probes import FeatureSplit
from audio_deepfake_detection.experiments.lacf_moe_relation_bce.model import BCERelationAblation
from scripts.experiments.lacf_paper_a7_robustness import engine as e,common,evaluate,report,reuse,train

@pytest.fixture(autouse=True)
def threads():torch.set_num_threads(2)

def bank(fold,n=9):
    g=torch.Generator().manual_seed(123)
    return {(d,s):FeatureSplit([(str(i),i%2)for i in range(n)],[f'{d}_{s}_{n-i}'for i in range(n)],torch.arange(n)%2,
        torch.arange(n)[:,None].repeat(1,3 if s=='train'else 1),torch.randn(n,13,768,generator=g),torch.randn(n,512,generator=g))
        for d in e.FOLDS[fold]['sources']for s in('train','dev')}

def test_exact_authorized_matrix_and_paper_mapping():
    cases=[c for h in('ssh1','ssh2')for f in e.FOLDS for c in e.fresh_cases(h,f)]
    assert len(cases)==len(set(cases))==8
    assert set(cases)=={('A7',f,s)for f in e.FOLDS for s in(42,2026)}
    assert e.PARAMETERS=={'A7':966150}
    assert set(reuse.ROOTS)=={'A7'} and 'B7_anchor_pair_js'in reuse.ROOTS['A7'][0]

@pytest.mark.parametrize('seed',e.SEEDS)
def test_matches_original_B7_init_features_gradients_and_bce(seed):
    fixed=unit_vectors(torch.randn(8,512));b=bank('f1')[e.FOLDS['f1']['sources'][0],'dev'];batch=dict(wavlm=b.wavlm,clap=b.clap);labels=b.labels
    e.seed_all(seed);old=BCERelationAblation('B7',fixed)
    e.seed_all(seed);new=e.factory('A7',fixed)
    assert old.configuration()==new.configuration()
    assert all(torch.equal(v,new.state_dict()[k])for k,v in old.state_dict().items())
    assert isinstance(new.backend.classifier[0],torch.nn.LayerNorm) and new.backend.classifier[0].normalized_shape==(17,)
    with torch.autocast('cpu',dtype=torch.bfloat16):out=new(batch);loss=new.objective(out,labels)
    expected=torch.cat((out['p_w'],out['p_c'],js_divergence(out['p_w'],out['p_c'])[:,None]),-1)
    assert torch.equal(out['features'],expected)and expected.shape==(9,17)
    assert loss['semantic']==loss['bonafide']==0 and torch.equal(loss['total'],F.binary_cross_entropy_with_logits(out['logit'].float(),labels.float()))
    loss['total'].backward();assert all(p.grad is not None and torch.isfinite(p.grad).all()for p in new.parameters())
    assert sum(p.numel()for p in new.parameters())==966150

def test_seeded_sampler_and_initialization_change_but_repeat_exactly():
    fixed=unit_vectors(torch.randn(8,512));b=bank('f1');states=[];selected=[]
    for seed in(42,2026):
        e.seed_all(seed);m=e.build_model('A7',fixed,'cpu');stream=e.loader(b,'f1',seed,'cpu',training=True)
        assert stream.sampler.generator.initial_seed()==seed and stream.view_generator.initial_seed()==seed+1
        states.append({k:v.clone()for k,v in m.state_dict().items()});selected.append(next(iter(stream))['wavlm'])
        e.seed_all(seed);again=e.build_model('A7',fixed,'cpu');assert all(torch.equal(v,again.state_dict()[k])for k,v in states[-1].items())
    assert any(not torch.equal(v,states[1][k])for k,v in states[0].items())and not torch.equal(selected[0],selected[1])

@pytest.mark.parametrize('model,fold,seed',sorted(e.AUTHORIZED_FRESH))
def test_all_eight_fresh_fit_reload_export_calibration_and_tamper(tmp_path,monkeypatch,model,fold,seed):
    b=bank(fold);fixed=unit_vectors(torch.randn(8,512));cache=tmp_path/'cache';cache.mkdir();(cache/'complete.json').write_text('{}')
    monkeypatch.setattr(e,'CACHE',cache);monkeypatch.setattr(e,'fixed_prototypes',lambda p:(fixed,{}));monkeypatch.setattr(e,'PROTOTYPE_SHA256',hashlib.sha256(fixed.numpy().tobytes()).hexdigest())
    p=dict(code_sha256={},cache=str(cache),cache_completion_sha256=e.checkpoint_digest(cache/'complete.json'))
    proof=e.preflight(b,fixed,model,fold,seed,p,'cpu',logging.getLogger('test'));assert proof['serialized_full_source_reload_bit_exact']
    path=tmp_path/'proof.json';e.save_json(path,proof);p.update(source_validation_record=str(path),source_validation_sha256=e.checkpoint_digest(path))
    run=tmp_path/fold/str(seed);done=e.fit(b,fixed,run,model,fold,seed,p,'cpu',logging.getLogger('test'),max_epochs=1)
    cfg,verified,state=e.verify_training(run,model,fold,seed,e.labels_for(b,fold))
    assert done==verified and cfg['model']['relation_dimension']==17 and cfg['seed_plan']==[1234,42,2026]
    assert cfg['model']['feature_groups']==['p_w','p_c','js']and not cfg['target_access']and cfg['physical_cache_crop_seed']==1234
    with pytest.raises(FileExistsError):e.fit(b,fixed,run,model,fold,seed,p,'cpu',None,max_epochs=1)
    (run/'source_calibration.json').write_text('{}')
    with pytest.raises(ValueError):e.verify_training(run,model,fold,seed,e.labels_for(b,fold))

@pytest.mark.parametrize('seed',(1234,0,1235))
def test_rejects_unapproved_fits_without_creating_output(tmp_path,seed):
    with pytest.raises(ValueError):e.fit({},None,tmp_path/'fit','A7','f1',seed,{},'cpu',None)
    assert not list(tmp_path.iterdir())

def test_source_failure_holds_target_before_any_target_access(tmp_path,monkeypatch):
    fixed=unit_vectors(torch.randn(8,512));state=dict(model_state_dict=e.factory('A7',fixed).state_dict())
    monkeypatch.setattr(e,'verify_training',lambda *a:({'provenance':{}},{},state));monkeypatch.setattr(e,'fixed_prototypes',lambda p:(fixed,{}))
    monkeypatch.setattr(e,'score_sources',lambda *a:(_ for _ in()).throw(ValueError('source parity failed')))
    monkeypatch.setattr(e.target_helpers,'verify_producer',lambda *a:pytest.fail('target accessed'))
    with pytest.raises(ValueError,match='source parity'):e.evaluate(tmp_path,tmp_path/'target','A7','f1',42,bank('f1'),{},'cpu',None)
    assert not(tmp_path/'target').exists()

def test_native_source_target_geometry_bitexact_with_tail():
    b=bank('f1',135);m=e.build_model('A7',unit_vectors(torch.randn(8,512)),'cpu');scores,_=e.score_sources(m,b,'f1',42,'cpu')
    for d in e.FOLDS['f1']['sources']:
        ds=b[d,'dev'];other=e.target_helpers.score_arrays(m,dict(wavlm_layers=ds.wavlm.numpy(),clap_projected=ds.clap.numpy()),'cpu')
        assert np.array_equal(scores[d].numpy(),other)

@pytest.mark.parametrize('live_used',(0,8,13,26,28))
def test_admission_preserves_full_live_allowance(live_used):
    g=common.GiB;free=34*g-live_used*g
    assert common.admission(free,100*g,live_used*g,0,True,70*g)
    assert not common.admission(free-3*g,100*g,live_used*g,0,True,70*g)
    assert not common.admission(free,81*g,live_used*g,0,True,70*g)
    assert not common.admission(free,100*g,live_used*g,0,True,0,[999])

def test_failed_source_exit_holds_target(tmp_path,monkeypatch):
    monkeypatch.setattr(e,'FAMILY',tmp_path);root=tmp_path/'launch/ssh1';root.mkdir(parents=True)
    e.save_json(root/'exit.json',dict(process_exit=1,logger_exit=0,verified_complete=False));e.save_json(root/'complete.json',dict(completed_fits=4))
    with pytest.raises(ValueError,match='Successful original'):evaluate.verify_producer('f1',42)

def test_summary_requires_correct_full_matrix_and_seed_sd(monkeypatch):
    monkeypatch.setattr(report,'flat_metrics',lambda r:{'target.eer':r['v']})
    reports={(m,f,s):{'v':.1*i+.01*j}for m in report.MODELS for i,f in enumerate(e.FOLDS)for j,s in enumerate(e.SEEDS)}
    result=report.aggregate(reports);a=result['models']['A7']['equal_fold_mean']['target.eer']
    assert a['mean']==pytest.approx(.16)and a['sample_std']==pytest.approx(.01)
    assert '17-D'in result['model_mapping']['A7']and result['fresh_correction_fits']==8
    reports.pop(('A7','f4',2026))
    with pytest.raises(ValueError,match='48'):report.aggregate(reports)

def test_transferred_source_guards_do_not_interpret_remote_pid_locally(monkeypatch):
    monkeypatch.setattr(e.original3,'guards',lambda p:None)
    monkeypatch.setattr(common,'live_active',lambda p:pytest.fail('Remote producer PID used on this host'))
    e.guards({'host':'different-source-host','protected_live':{'worker':{'pid':123,'start_ticks':'456'}}})

def test_evaluation_waits_for_transfer_before_reading_partial_source(tmp_path,monkeypatch):
    monkeypatch.setattr(e,'FAMILY',tmp_path);seen=[]
    monkeypatch.setattr(evaluate.common,'source_exit',lambda h:seen.append(h))
    (tmp_path/'launch/ssh2').mkdir(parents=True)
    e.save_json(tmp_path/'launch/ssh2/exit.json',{})
    # An early copied SSH1 exit record must not release the remaining partial copy.
    (tmp_path/'launch/ssh1').mkdir(parents=True);e.save_json(tmp_path/'launch/ssh1/exit.json',{})
    def stop(_):
        assert seen==['ssh2']
        raise RuntimeError('still waiting for complete transfer')
    monkeypatch.setattr(evaluate.time,'sleep',stop)
    with pytest.raises(RuntimeError,match='complete transfer'):evaluate.wait_sources()
