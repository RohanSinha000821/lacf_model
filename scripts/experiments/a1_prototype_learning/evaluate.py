"""Twenty-four fixed target evaluations on SSH2, released by successful source exits."""
import gc
import logging
import os
from pathlib import Path
import time
import torch
from scripts.experiments.a1_prototype_learning import engine as e,common,reuse

LAUNCH=e.FAMILY/'evaluations/launch'

def wait_sources():
    for host in('ssh2','ssh1'):
        root=e.FAMILY/'launch'/host
        if host=='ssh1':
            while not(e.FAMILY/'ssh1_transfer_complete.json').exists():
                if(e.FAMILY/'ssh1_transfer_failed.json').exists():raise ValueError('SSH1 source/handoff failed')
                e.progress(phase='CPU-only wait for verified complete SSH1 transfer')
                time.sleep(15)
        while not(root/'exit.json').exists():
            if(e.FAMILY/'ssh1_transfer_failed.json').exists():raise ValueError('SSH1 source/handoff failed')
            if host=='ssh2' and(root/'started.json').exists():
                bound=e.read(root/'started.json');actual=common.ticks(bound['pid'])
                if actual is not None and actual!=bound['start_ticks']:raise ValueError('Source PID reused')
                if actual is None and not(root/'complete.json').exists():raise ValueError('Source producer disappeared without completion')
            e.progress(phase='CPU-only wait for successful original source exits and SSH1 transfer',host=host)
            time.sleep(15)
        common.source_exit(host)
    while not(e.FAMILY/'ssh1_transfer_complete.json').exists():
        if(e.FAMILY/'ssh1_transfer_failed.json').exists():raise ValueError('Source handoff failed')
        time.sleep(15)
    transfer=e.read(e.FAMILY/'ssh1_transfer_complete.json')
    if transfer.get('verified')is not True:raise ValueError('Verified transfer required')
    for rel,h in transfer['files_sha256'].items():
        if e.checkpoint_digest(e.ROOT/rel)!=h:raise ValueError('Transferred source artifact changed')

def verify_producer(model,fold,seed):
    host='ssh1'if fold in e.ASSIGNMENTS['ssh1']else'ssh2'
    if (model,fold,seed)not in e.AUTHORIZED_FRESH:raise ValueError('Only twenty-four fixed new targets')
    done=common.source_exit(host);run,_=e.paths(model,fold,seed)
    matches=[x for x in done['runs']if(x['model'],x['fold'],x['seed'])==(model,fold,seed)]
    if len(matches)!=1 or matches[0]['completion_sha256']!=e.checkpoint_digest(run/'training_complete.json'):raise ValueError('Original source publication differs')
    return run

def verify_result(model,fold,seed):
    _,out=e.paths(model,fold,seed);d=e.read(out/'evaluation_complete.json');m=e.read(out/'metrics.json')
    if (d['model_key'],d['fold'],d['seed'])!=(model,fold,seed)or d['metrics_sha256']!=e.checkpoint_digest(out/'metrics.json'):raise ValueError('Target binding differs')
    if d['checkpoint_sha256']!=m['checkpoint_sha256']or d['score_sha256']!=m['score_sha256']:raise ValueError('Target/checkpoint manifest differs')
    if e.checkpoint_digest(out/'source_validation.json')!=d['source_validation_sha256']or not e.read(out/'source_validation.json')['full_source_score_bit_exact']:raise ValueError('Fresh ALL-source GPU proof required')
    for name,h in d['score_sha256'].items():
        if e.checkpoint_digest(out/name)!=h:raise ValueError('Completed score changed')
    if m['confidence_intervals']['resamples']!=1000 or m['confidence_intervals']['seed']!=2026:raise ValueError('Bootstrap contract differs')
    if e.checkpoint_digest(out/'prototype_state.json')!=d['prototype_state_sha256']:raise ValueError('Selected prototype state changed')
    return e.checkpoint_digest(out/'evaluation_complete.json')

def run():
    if common.own_host()!='ssh2':raise ValueError('Targets remain on SSH2')
    p=e.read(e.FAMILY/'launch/ssh2/provenance.json');e.guards(p)
    if (LAUNCH/'started.json').exists():raise FileExistsError('Previous target attempt preserved')
    if any(e.paths(*c)[1].exists()for c in e.AUTHORIZED_FRESH):raise FileExistsError('Previous targets preserved')
    e.save_json(LAUNCH/'started.json',dict(pid=os.getpid(),start_ticks=common.ticks(os.getpid())))
    e.PROGRESS=LAUNCH/'progress.json';wait_sources();reuse.verify()
    p={**p,'producer_completion_sha256':{f:e.checkpoint_digest(e.target_helpers.PRODUCERS/f/'1234/evaluation_complete.json')for f in e.FOLDS}}
    e.save_json(LAUNCH/'provenance.json',p);completed=[];logger=logging.getLogger('a1_prototype_eval');marker=e.read(e.CACHE/'complete.json')
    for fold in e.FOLDS:
        need=sum(marker['splits'][d+'/dev']['unique_rows']*(13*768+512)*4 for d in e.FOLDS[fold]['sources'])+4*1024**3
        common.wait_resources(p,need);e.progress(phase='verifying/loading source-dev cache before target access',fold=fold)
        bank=e.target_helpers.source_bank(e.CACHE,fold,e.DATA,logger,{})
        common.wait_resources(p);e.target_helpers.runtime()
        for model,_,seed in [c for c in sorted(e.AUTHORIZED_FRESH)if c[1]==fold]:
            common.wait_resources(p);run=verify_producer(model,fold,seed);_,out=e.paths(model,fold,seed)
            e.progress(phase='fresh ALL-source GPU parity before target',fold=fold,seed=seed)
            e.evaluate(run,out,model,fold,seed,bank,p,'cuda',logger)
            completed.append(dict(model=model,fold=fold,seed=seed,completion_sha256=verify_result(model,fold,seed)))
            e.replace_json(LAUNCH/'queue_status.json',dict(completed_evaluations=len(completed),runs=completed))
        del bank;gc.collect();torch.cuda.empty_cache()
    e.guards(p);e.save_json(LAUNCH/'complete.json',dict(completed_evaluations=24,reused_baseline_results=24,runs=completed))
    e.progress(phase='all twenty-four fixed targets complete',completed_evaluations=24)

if __name__=='__main__':
    torch.set_num_threads(2);logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s');run()
