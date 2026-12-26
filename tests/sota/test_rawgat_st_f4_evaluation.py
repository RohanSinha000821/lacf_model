"""CUDA-hidden successful-fit, immutable-source and target-gate regressions."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from audio_deepfake_detection.protocol import dataset_root
from scripts.rawgat_st import evaluate_f4 as f4
from test_rawgat_st_f2_recovery import Tiny


@pytest.fixture
def completed(tmp_path, monkeypatch):
    ev = f4.ev
    monkeypatch.setattr(f4, 'ROOT', tmp_path)
    monkeypatch.setattr(f4, 'CODE_FILES', ())
    monkeypatch.setattr(ev.core, 'ROOT', tmp_path)
    monkeypatch.setattr(ev.core, 'check_guards', lambda c: None)
    monkeypatch.setattr(ev.core, 'source_guards', lambda: {})
    root = tmp_path/'data'
    records = {d: {s: [(dataset_root(root,d)/s/n,y) for n,y in
        [('z.wav',0),('a.wav',1),('m.wav',1),('b.wav',0)]] for s in ['train','dev']}
        for d in ev.FOLDS['f4']['sources']}
    args = SimpleNamespace(fold='f4',seed=1234,data_root=root,num_workers=0,
        eval_workers=0,prefetch_factor=2,cpu_threads=2,gpu_memory_budget_gib=15.,bootstrap_resamples=8)
    config = f4.train_f4.make_config(args,records,'synthetic CPU')
    config['source_sha256'] = {}
    scores = {d:(np.array([0,1,1,0]), np.array([-1.,2.,.5,-2.],dtype=np.float32)) for d in records}
    metrics = ev.core.source_metrics(scores)
    cp = dict(config=config,format=ev.core.FORMAT,fold='f4',seed=1234,epoch=1,
        model_state_dict={},source_dev=metrics,source_dev_scores={d:torch.from_numpy(s.copy())
        for d,(_,s) in scores.items()},bad_epochs=0,optimizer_updates=2)
    last = dict(cp,epoch=6,bad_epochs=5,optimizer_updates=12)
    history = [dict(epoch=i,source_dev=metrics,best_epoch=1,bad_epochs=i-1) for i in range(1,7)]
    run = tmp_path/'outputs/rawgat_st/f4/1234';run.mkdir(parents=True)
    launch = run.parent/'launch';launch.mkdir()
    torch.save(cp,run/'best.pt');torch.save(last,run/'last.pt')
    (run/'config.json').write_text(json.dumps(config))
    (run/'history.jsonl').write_text('\n'.join(json.dumps(r) for r in history)+'\n')
    (run/'source_preflight.json').write_text(json.dumps(dict(config_sha256=ev.checkpoint_digest(run/'config.json'),
        first_middle_tail_source_reload_bit_exact=True,full_training_batch_size=10)))
    values = {p:float(s) for d,parts in records.items() for rows in parts.values()
              for (p,_),s in zip(rows,scores[d][1])}
    monkeypatch.setattr(ev,'RawGATDataset',lambda rows:[(torch.tensor([values[p]]),y) for p,y in rows])
    monkeypatch.setattr(ev.core,'source_records',lambda fold,data:records)
    monkeypatch.setattr(ev.core,'score_sources',lambda *a:scores)
    monkeypatch.setattr(ev,'read_dataset',lambda *a:pytest.fail('Premature target access'))
    with f4.evaluation_scope():
        done = ev.verify_fit_history(config,cp,last,history)
        ev.core.finalize(Tiny(),{},'cpu',run,config,records,done)
    (launch/'source_guards.json').write_text('{}')
    (launch/'run.py').write_text('# synthetic launcher')
    (launch/'run.sh').write_text('# synthetic launcher')
    (launch/'training_producer.json').write_text(json.dumps(dict(pid=999999999,proc_start_ticks='0')))
    (launch/'exit.json').write_text(json.dumps(dict(code=0,target_access=False)))
    (launch/'complete.json').write_text(json.dumps(dict(completion_sha256=ev.checkpoint_digest(run/'training_complete.json'),
        target_access=False)))
    return run,root,args,values


def test_successful_fit_cpu_verification_is_read_only(completed,monkeypatch):
    run,root,*_ = completed
    before = {p:p.read_bytes() for p in run.parent.rglob('*') if p.is_file()}
    monkeypatch.setattr(torch.cuda,'is_available',lambda:pytest.fail('CUDA queried'))
    f4.main(['--verify-only','--data-root',str(root)])
    assert before == {p:p.read_bytes() for p in run.parent.rglob('*') if p.is_file()}
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('name',['training_complete.json','source_validation.json','source_calibration.json',
    'score_manifest.json','source_dev_cfad.csv','history.jsonl','best.pt','last.pt'])
def test_changed_training_artifact_blocks_target(completed,name):
    run,root,*_ = completed
    if name=='last.pt':
        cp=torch.load(run/name,weights_only=True);cp['bad_epochs']=4;torch.save(cp,run/name)
    else:
        with (run/name).open('ab') as h:h.write(b' ')
    with f4.evaluation_scope(),pytest.raises((ValueError,RuntimeError)):
        f4.prepare_completed(root)


@pytest.mark.parametrize('name',['exit.json','complete.json'])
def test_failed_producer_blocks_target(completed,name):
    run,root,*_ = completed
    (run.parent/'launch'/name).write_text('{}')
    with f4.evaluation_scope(),pytest.raises(ValueError):f4.prepare_completed(root)


@pytest.mark.parametrize('change',['missing','checkpoint','indices'])
def test_fresh_parity_required_before_target(completed,change):
    run,root,args,_ = completed
    with f4.evaluation_scope():
        p,s,c = f4.prepare_completed(root)
        fresh = dict(passed=True,target_access=False,checkpoint_sha256=p['digest'],
            indices={d:[0,2,3] for d in s})
        if change=='missing':fresh={}
        elif change=='checkpoint':fresh['checkpoint_sha256']='other'
        else:fresh['indices'].pop('cfad')
        out = f4.ROOT/'outputs/rawgat_st/evaluations/f4/1234'
        with pytest.raises(ValueError,match='Fresh source parity'):
            f4.evaluate_target(p,out,out.parent,Tiny(),s,c,args,torch.device('cpu'),fresh,{})
        assert not out.exists()


def test_target_export_keeps_source_proofs_and_correct_provenance(completed,monkeypatch):
    run,root,args,values = completed
    ev = f4.ev
    with f4.evaluation_scope():
        p,s,c = f4.prepare_completed(root)
        target = [(dataset_root(root,'asv2019')/'eval'/f'{i}.wav',y) for i,y in enumerate([0,1,1,0])]
        values.update({path:score for (path,_),score in zip(target,[-1.,2.,.5,-2.])})
        def read(domain,split,data):
            assert (domain,split,data)==('asv2019','eval',root)
            return target
        monkeypatch.setattr(ev,'read_dataset',read)
        fresh = dict(passed=True,target_access=False,checkpoint_sha256=p['digest'],
            indices=ev.bounded_parity(Tiny(),p['records'],s,'cpu'))
        before = {path:path.read_bytes() for path in run.parent.rglob('*') if path.is_file()}
        out = f4.ROOT/'outputs/rawgat_st/evaluations/f4/1234'
        launch=out.parent/'launch';launch.mkdir(parents=True)
        f4.evaluate_target(p,out,launch,Tiny(),s,c,args,torch.device('cpu'),fresh,{})
        done=ev.read(out/'evaluation_complete.json');proof=ev.read(out/'source_validation.json')
        report=ev.read(out/'metrics.json')
        assert done['fold']=='f4' and done['target_recordings']==4
        assert done['training_completion_sha256']==ev.checkpoint_digest(run/'training_complete.json')
        assert proof['completed_training_all_source_scores_bit_exact'] is True
        assert proof['fresh_all_source_scores_bit_exact'] is False
        assert report['target_domain']=='asv2019' and report['target']['eer']==0
        assert 'recovery_completion_sha256' not in done
        assert all(path.read_bytes()==value for path,value in before.items())
        with pytest.raises(FileExistsError):
            f4.evaluate_target(p,out,launch,Tiny(),s,c,args,torch.device('cpu'),fresh,{})


def test_existing_attempt_preserved_and_scope_restored(completed):
    _,root,*_ = completed
    old=f4.ev.FOLD,f4.ev.ROOT,f4.ev.core.RUNTIME_FILES
    with pytest.raises(RuntimeError),f4.evaluation_scope():raise RuntimeError('synthetic')
    assert old==(f4.ev.FOLD,f4.ev.ROOT,f4.ev.core.RUNTIME_FILES)
    out=f4.ROOT/'outputs/rawgat_st/evaluations/f4/1234';out.mkdir(parents=True)
    with pytest.raises(FileExistsError):f4.main(['--verify-only','--data-root',str(root)])


def test_queue_waits_without_cuda_then_releases_only_verified_producer(completed,monkeypatch):
    run,root,*_ = completed
    producer = run.parent/'launch'
    status = (producer/'exit.json').read_bytes()
    (producer/'exit.json').unlink()
    launch = f4.ROOT/'outputs/rawgat_st/evaluations/f4/launch'
    launch.mkdir(parents=True)
    monkeypatch.setattr(f4,'CODE_FILES',())
    monkeypatch.setattr(f4,'producer_alive',lambda p:(not (producer/'exit.json').exists()))
    monkeypatch.setattr(torch.cuda,'is_available',lambda:pytest.fail('CUDA queried while waiting'))
    monkeypatch.setattr(f4.time,'sleep',lambda _: (producer/'exit.json').write_bytes(status))
    with f4.evaluation_scope():
        guards=f4.wait_for_training(launch)
    assert (launch/'queued.json').exists()
    assert f4.ev.read(launch/'progress.json')['target_access'] is False
    assert guards and not torch.cuda.is_initialized()


@pytest.mark.parametrize('case',['failed','disappeared','guard_changed'])
def test_queue_stops_without_target_or_retry(completed,monkeypatch,case):
    run,root,*_ = completed
    producer=run.parent/'launch'
    launch=f4.ROOT/'outputs/rawgat_st/evaluations/f4/launch'
    launch.mkdir(parents=True)
    monkeypatch.setattr(f4,'CODE_FILES',())
    monkeypatch.setattr(f4,'producer_alive',lambda p:False)
    if case=='failed':
        (producer/'exit.json').write_text(json.dumps(dict(code=1,target_access=False)))
    elif case=='disappeared':
        (producer/'exit.json').unlink()
        ticks=iter([0,61]);monkeypatch.setattr(f4.time,'monotonic',lambda:next(ticks))
        monkeypatch.setattr(f4.time,'sleep',lambda _:None)
    else:
        (producer/'exit.json').unlink()
        def changed(_): (producer/'run.py').write_text('changed')
        monkeypatch.setattr(f4.time,'sleep',changed)
    with f4.evaluation_scope(), pytest.raises((RuntimeError,ValueError)):
        f4.wait_for_training(launch)
    assert not (launch.parent/'1234').exists()
    assert not (launch/'resource_release.json').exists()
