"""Queue 36 fixed cached target evaluations; preserve twelve historical results."""
import argparse
import fcntl
import gc
import logging
import os
import socket
import subprocess
import sys
import time
import torch
from scripts.experiments.lacf_moe_seed_robustness import engine as e,train,reuse

LAUNCH=e.FAMILY/'evaluations/launch'


def verify_producer(model,fold,seed):
    host='ssh2'if seed==2026 else'ssh1';root=train.LAUNCH/host
    if (model,fold,seed)not in e.AUTHORIZED_FRESH:raise ValueError('Historical cases must be reused')
    x=e.read(root/'exit.json');done=e.read(root/'complete.json')
    if x.get('verified_complete')is not True or x.get('process_exit')!=0 or x.get('logger_exit')!=0 or done['completed_fits']!=(16 if host=='ssh2'else 20):raise ValueError('Successful source controller/logger required')
    group=next(g for g,fs in train.GROUPS.items()if fold in fs)
    x=e.read(root/(group+'_exit.json'));published=e.read(root/group/fold/'complete.json')
    if x.get('process_exit')!=0 or x.get('verified_complete')is not True or published['completed_fits']!=len(e.fresh_cases(host,fold)):raise ValueError('Successful original fold worker required')
    matches=[r for r in published['runs']if(r['model'],r['fold'],r['seed'])==(model,fold,seed)]
    run,_=e.paths(model,fold,seed)
    if len(matches)!=1 or matches[0]['completion_sha256']!=e.checkpoint_digest(run/'training_complete.json'):raise ValueError('Worker-published source selection differs')
    return run


def verify_fit(model,fold,seed):
    run=verify_producer(model,fold,seed)
    cfg,done,state=e.verify_training(run,model,fold,seed,{d:reuse.labels(d)for d in e.FOLDS[fold]['sources']})
    if any(cfg.get(k)!=v for k,v in reuse.RECIPE.items())or cfg['excluded_target']!=e.FOLDS[fold]['target']:raise ValueError('Fixed source recipe differs')
    return cfg,done,state


def wait_transfer():
    while not (e.FAMILY/'ssh1_transfer_complete.json').exists():
        if (e.FAMILY/'ssh1_transfer_failed.json').exists():raise RuntimeError('SSH1 source/handoff failed; preserve evidence')
        logging.info('CPU WAIT for successful bound SSH1 source producer and SHA256 transfer')
        time.sleep(15)
    transfer=e.read(e.FAMILY/'ssh1_transfer_complete.json')
    if transfer.get('verified')is not True:raise ValueError('Verified SSH1 handoff required')
    for rel,h in transfer['files_sha256'].items():
        if e.checkpoint_digest(e.ROOT/rel)!=h:raise ValueError('Transferred source output changed')


def prepare():
    if train.own_host()!='ssh2' or LAUNCH.exists():raise ValueError('Prepare once on SSH2')
    wait_transfer();reuse.verify()
    p=e.read(train.LAUNCH/'ssh2/provenance.json');e.guards(p);train.guard_random(p)
    inputs={}
    for case in sorted(e.AUTHORIZED_FRESH):
        cfg,_,_=verify_fit(*case);run,_=e.paths(*case)
        for path in [*run.glob('*.json'),*run.glob('source_dev_*.csv'),run/'best.pt']:
            inputs[str(path.relative_to(e.ROOT))]=e.checkpoint_digest(path)
    p={**p,'expected_evaluations':36,'input_sha256':inputs,
       'producer_completion_sha256':{f:e.checkpoint_digest(e.target_helpers.PRODUCERS/f/'1234/evaluation_complete.json')for f in e.FOLDS}}
    LAUNCH.mkdir(parents=True,exist_ok=False);e.save_json(LAUNCH/'provenance.json',p)
    print('Prepared36 fixed new targets;12 historical results preserved',flush=True)


def guards(p):
    e.guards(p);train.guard_random(p)
    for rel,h in p['input_sha256'].items():
        if e.checkpoint_digest(e.ROOT/rel)!=h:raise ValueError('Bound source selection changed: '+rel)


def verify_result(model,fold,seed):
    _,out=e.paths(model,fold,seed);d=e.read(out/'evaluation_complete.json');m=e.read(out/'metrics.json')
    if d['model_key']!=model or d['fold']!=fold or d['seed']!=seed or m['fold']!=fold or m['seed']!=seed or d['metrics_sha256']!=e.checkpoint_digest(out/'metrics.json'):raise ValueError('Target result binding differs')
    if d['checkpoint_sha256']!=m['checkpoint_sha256']or d['score_sha256']!=m['score_sha256']:raise ValueError('Target/checkpoint manifest differs')
    if e.checkpoint_digest(out/'source_validation.json')!=d['source_validation_sha256']or not e.read(out/'source_validation.json')['full_source_score_bit_exact']:raise ValueError('Fresh ALL-source GPU proof required')
    for n,h in d['score_sha256'].items():
        if e.checkpoint_digest(out/n)!=h:raise ValueError('Completed target score export changed')
    if m['confidence_intervals']['resamples']!=1000 or m['confidence_intervals']['seed']!=2026:raise ValueError('Fixed bootstrap contract differs')
    return e.checkpoint_digest(out/'evaluation_complete.json')


def worker(fold):
    p=e.read(LAUNCH/'provenance.json');guards(p)
    launch=LAUNCH/fold;launch.mkdir(exist_ok=False);e.PROGRESS=launch/'progress.json'
    e.save_json(launch/'started.json',dict(pid=os.getpid(),start_ticks=train.ticks(os.getpid())))
    logger=logging.getLogger('robustness_eval_'+fold);bank={};completed=[]
    marker=e.read(e.CACHE/'complete.json')
    need=sum(marker['splits'][d+'/dev']['unique_rows']*(13*768+512)*4 for d in e.FOLDS[fold]['sources'])+4*1024**3
    with (LAUNCH/'cache_loading.lock').open('a')as lock:
        e.progress(phase='waiting source-dev cache allocation lock',fold=fold)
        fcntl.flock(lock,fcntl.LOCK_EX);train.wait_resources(p,LAUNCH/'workers.json',need)
        e.progress(phase='verifying/loading source-dev cache; no target scoring yet',fold=fold)
        bank=e.target_helpers.source_bank(e.CACHE,fold,e.DATA,logger,{})
    train.wait_resources(p,LAUNCH/'workers.json');e.target_helpers.runtime()
    for model,_,seed in sorted(c for c in e.AUTHORIZED_FRESH if c[1]==fold):
        guards(p);verify_fit(model,fold,seed);train.wait_resources(p,LAUNCH/'workers.json')
        run,out=e.paths(model,fold,seed)
        e.progress(phase='fresh ALL-source GPU verification before target',model=model,fold=fold,seed=seed,completed_evaluations=len(completed))
        e.evaluate(run,out,model,fold,seed,bank,p,'cuda',logger)
        completed.append(dict(model=model,fold=fold,seed=seed,completion_sha256=verify_result(model,fold,seed)))
        e.replace_json(launch/'queue_status.json',dict(completed_evaluations=len(completed),runs=completed))
        gc.collect();torch.cuda.empty_cache()
    guards(p);e.save_json(launch/'complete.json',dict(completed_evaluations=9,runs=completed))
    e.progress(phase='all9 fixed target evaluations complete',completed_evaluations=9)


def controller():
    p=e.read(LAUNCH/'provenance.json');guards(p)
    if train.own_host()!='ssh2' or (LAUNCH/'started.json').exists():raise ValueError('Wrong host or previous attempt')
    if any(e.paths(*c)[1].exists()for c in e.AUTHORIZED_FRESH):raise FileExistsError('Previous targets preserved')
    e.save_json(LAUNCH/'started.json',dict(pid=os.getpid(),start_ticks=train.ticks(os.getpid())))
    children=[]
    for fold in e.FOLDS:
        with (LAUNCH/(fold+'.log')).open('x')as log:
            c=subprocess.Popen([sys.executable,'-u','-B','-m',__package__+'.evaluate','worker','--fold',fold],stdout=log,stderr=subprocess.STDOUT,cwd=e.ROOT)
        children.append((fold,c))
    e.save_json(LAUNCH/'workers.json',{f:dict(pid=c.pid,start_ticks=train.ticks(c.pid))for f,c in children})
    failed=[]
    for f,c in children:
        code=c.wait();ok=code==0 and (LAUNCH/f/'complete.json').exists()
        e.save_json(LAUNCH/(f+'_exit.json'),dict(process_exit=code,verified_complete=ok,automatic_retry=False))
        if not ok:failed.append(f)
    if failed:raise RuntimeError('Failed target workers preserved: '+str(failed))
    guards(p);reuse.verify();e.save_json(LAUNCH/'complete.json',dict(completed_evaluations=36,reused_results=12))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=('prepare','run','worker'));parser.add_argument('--fold',choices=e.FOLDS)
    args=parser.parse_args();torch.set_num_threads(2);logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s')
    if args.mode=='prepare':prepare()
    elif args.mode=='run':controller()
    elif args.fold:worker(args.fold)
    else:parser.error('worker requires fold')

if __name__=='__main__':main()
