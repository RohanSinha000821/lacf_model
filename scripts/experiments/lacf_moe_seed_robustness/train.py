"""Two source-fold workers per host; SSH2 preserves the original random-anchor queue."""
import argparse
import fcntl
import gc
import importlib
import logging
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import torch
from audio_deepfake_detection.lacf.probes import load_split
from scripts.experiments.lacf_moe_seed_robustness import engine as e
from scripts.experiments.lacf_moe_relation_bce.train import code_hashes, PROTOTYPE_SOURCE
from scripts.experiments.lacf_moe_js_ablations.train import finite_features,ram_available,required_cache_bytes

GROUPS=dict(a=('f1','f2'),b=('f3','f4'))
LAUNCH=e.FAMILY/'launch'


def ticks(pid):
    try:
        # comm can contain spaces, so split only after the closing parenthesis.
        fields=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
        return None if fields[0]=='Z' else fields[19]
    except FileNotFoundError:return None


def own_host():
    host=socket.gethostname()
    if host=='richa-35':return 'ssh1'
    if host=='krish-geet':return 'ssh2'
    raise ValueError('Unknown execution host: '+host)


def guard_random(p):
    for path,digest in p.get('preserved_random_anchor_sha256',{}).items():
        if e.checkpoint_digest(e.ROOT/path)!=digest:raise ValueError('Preserved random-anchor runtime changed: '+path)


def wait_random(p):
    if p['host_key']!='ssh2':return
    bound=p['random_anchor_original'];root=e.ROOT/'outputs/experiments/lacf_moe_random_anchors'
    while True:
        guard_random(p);current=ticks(bound['pid'])
        if current is not None and current!=bound['start_ticks']:raise ValueError('Random-anchor original PID reused')
        for stage in ('launch','evaluations/launch'):
            exitfile=root/stage/'exit.json'
            if exitfile.exists():
                x=e.read(exitfile)
                if x.get('verified_complete') is not True or x.get('process_exit')!=0 or x.get('logger_exit')!=0:
                    raise ValueError('Original random-anchor pipeline failed; new queue held without retry')
        if current is None:
            for stage,key in [('launch','completed_fits'),('evaluations/launch','completed_evaluations')]:
                x=e.read(root/stage/'exit.json');d=e.read(root/stage/'complete.json')
                if not x['verified_complete'] or x['process_exit']!=0 or x['logger_exit']!=0 or d[key]!=12:
                    raise ValueError('Successful original random-anchor pipeline required')
            e.save_json(LAUNCH/'ssh2/random_anchor_release.json',dict(original=bound,
                source_exit_sha256=e.checkpoint_digest(root/'launch/exit.json'),
                evaluation_exit_sha256=e.checkpoint_digest(root/'evaluations/launch/exit.json'),
                successful_source_fits=12,successful_target_evaluations=12))
            return
        e.replace_json(LAUNCH/'ssh2/wait_status.json',dict(phase='CPU-only wait for original random-anchor source/evaluation pipeline',
            bound=bound,target_access=False,reason='preserve pending RAM allocations and unknown-GPU-job gates',unix_time=time.time()))
        time.sleep(15)


def prepare(host):
    if own_host()!=host:raise ValueError('Prepare on execution host')
    launch=LAUNCH/host
    if launch.exists():raise FileExistsError('Prior preparation preserved')
    importlib.import_module(__package__+'.evaluate')
    from scripts.experiments.lacf_moe_seed_robustness import reuse
    if not reuse.INDEX.is_file():raise FileNotFoundError('Verified twelve-case historical reuse index required')
    paths={Path(m.__file__).resolve() for m in tuple(sys.modules.values()) if getattr(m,'__file__',None)
        and Path(m.__file__).is_file() and Path(m.__file__).resolve().is_relative_to(e.ROOT) and Path(m.__file__).suffix=='.py'}
    paths.update(Path(__file__).parent.glob('*'))
    paths.update((e.ROOT/'src/audio_deepfake_detection/experiments'/e.STUDY).glob('*.py'))
    paths.add(reuse.INDEX)
    hashes={str(p.relative_to(e.ROOT)):e.checkpoint_digest(p) for p in sorted(paths) if p.is_file()}
    p=dict(host=socket.gethostname(),host_key=host,study=e.STUDY,seed_plan=list(e.SEEDS),
        code_sha256=hashes,cache=str(e.CACHE),
        cache_config_sha256=e.checkpoint_digest(e.CACHE/'config.json'),
        cache_completion_sha256=e.checkpoint_digest(e.CACHE/'complete.json'),
        cache_execution_sha256=e.checkpoint_digest(e.CACHE/'execution_accelerated.json'),
        prototype_source_sha256={n:e.checkpoint_digest(PROTOTYPE_SOURCE/n)for n in ('best.pt','config.json')},
        expected_fits=20 if host=='ssh1'else 16,assignments=GROUPS,target_access=False,
        target_evaluation_queued=True,objective='detection BCE only',minimum_available_ram_gib=12)
    e.fixed_prototypes(p)
    if host=='ssh2':
        random=e.ROOT/'outputs/experiments/lacf_moe_random_anchors'
        rp=e.read(random/'launch/provenance.json');p['preserved_random_anchor_sha256']=rp['code_sha256']
        # Bind the all.sh process so source exit alone cannot release the queued evaluation's reservation.
        controller=e.read(random/'launch/started.json')['pid']
        parent=int(Path(f'/proc/{controller}/stat').read_text().rsplit(')',1)[1].split()[1])
        top=int(Path(f'/proc/{parent}/stat').read_text().rsplit(')',1)[1].split()[1])
        cmd=Path(f'/proc/{top}/cmdline').read_bytes().replace(b'\0',b' ').decode()
        if 'lacf_moe_random_anchors/all.sh'not in cmd:raise ValueError('Original random-anchor pipeline not found')
        p['random_anchor_original']=dict(pid=top,start_ticks=ticks(top),command=cmd)
        guard_random(p)
    launch.mkdir(parents=True,exist_ok=False);e.save_json(launch/'provenance.json',p)
    print('Prepared',host,p['expected_fits'],'fresh fits; target inference queued only',flush=True)


def wait_resources(p,workers,additional_ram=0):
    while True:
        e.guards(p);guard_random(p)
        if not workers.exists():time.sleep(.2);continue
        entries=e.read(workers);allowed=set()
        for v in entries.values():
            actual=ticks(v['pid'])
            if actual is not None and actual!=v['start_ticks']:raise ValueError('New worker PID reused')
            if actual is not None:allowed.add(v['pid'])
        used={};unknown=[]
        for line in subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True).splitlines():
            pid,memory=line.split(',');pid=int(pid)
            if pid not in allowed:unknown.append(pid)
            else:used[pid]=float(memory)*1024**2
        free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits','-i','0'],text=True).strip())*1024**2
        reserve=sum(max(0,2*1024**3-used.get(pid,0))for pid in allowed)+2*1024**3
        if not unknown and free>=reserve and ram_available()>=additional_ram+12*1024**3:return
        logging.info('WAIT unknown GPU jobs=%s; additional RAM %.2fGiB; retaining12GiB reserve',unknown,additional_ram/1024**3)
        time.sleep(15)


def worker(host,group):
    p=e.read(LAUNCH/host/'provenance.json');e.guards(p)
    if own_host()!=host:raise ValueError('Wrong host')
    launch=LAUNCH/host/group;launch.mkdir(exist_ok=False)
    e.save_json(launch/'started.json',dict(pid=os.getpid(),start_ticks=ticks(os.getpid())))
    e.PROGRESS=launch/'progress.json'
    fixed,evidence=e.fixed_prototypes(p);p={**p,'prototypes':evidence}
    marker=e.read(e.CACHE/'complete.json');logger=logging.getLogger('robustness_'+host+'_'+group);completed=[]
    for fold in GROUPS[group]:
        fl=launch/fold;fl.mkdir(exist_ok=False)
        with (LAUNCH/host/'cache_loading.lock').open('a')as lock:
            e.progress(phase='waiting for source cache allocation lock',fold=fold)
            fcntl.flock(lock,fcntl.LOCK_EX)
            wait_resources(p,LAUNCH/host/'workers.json',required_cache_bytes(fold,marker)+4*1024**3)
            e.progress(phase='verifying/loading source train/dev cache; no training updates yet',fold=fold)
            bank={(d,s):load_split(e.CACHE,d,s,marker['splits'][d+'/'+s],e.DATA,logger=logger)
                for d in e.FOLDS[fold]['sources']for s in ('train','dev')}
            if any(not finite_features(ds.wavlm)or not finite_features(ds.clap)for ds in bank.values()):raise ValueError('Nonfinite source cache')
            e.save_json(fl/'cache_validation.json',dict(fold=fold,canonical_ids_labels_payloads_and_finiteness_verified=True,
                splits={d+'/'+s:len(ds.labels)for(d,s),ds in bank.items()},target_access=False))
        wait_resources(p,LAUNCH/host/'workers.json');e.target_helpers.runtime()
        for model,_,seed in e.fresh_cases(host,fold):
            wait_resources(p,LAUNCH/host/'workers.json')
            e.progress(phase='discarded actual-source GPU preflight',model=model,fold=fold,seed=seed)
            proof=fl/f'source_validation_{model}_{seed}.json'
            e.save_json(proof,e.preflight(bank,fixed,model,fold,seed,p,'cuda',logger))
            current={**p,'source_validation_record':str(proof),'source_validation_sha256':e.checkpoint_digest(proof)}
            run,_=e.paths(model,fold,seed);e.fit(bank,fixed,run,model,fold,seed,current,'cuda',logger)
            completed.append(dict(model=model,fold=fold,seed=seed,completion_sha256=e.checkpoint_digest(run/'training_complete.json')))
            e.replace_json(launch/'queue_status.json',dict(completed_fits=len(completed),runs=completed))
            gc.collect();torch.cuda.empty_cache()
        e.save_json(fl/'complete.json',dict(completed_fits=len(e.fresh_cases(host,fold)),runs=[c for c in completed if c['fold']==fold],target_access=False))
        del bank;gc.collect();torch.cuda.empty_cache()
    e.guards(p);e.save_json(launch/'complete.json',dict(completed_fits=len(completed),runs=completed,target_access=False))
    e.progress(phase='all assigned source fits complete',completed_fits=len(completed))


def controller(host):
    launch=LAUNCH/host;p=e.read(launch/'provenance.json');e.guards(p)
    if own_host()!=host or (launch/'started.json').exists():raise ValueError('Wrong host or prior attempt')
    if any(e.paths(*c)[0].exists()for f in e.FOLDS for c in e.fresh_cases(host,f)):raise FileExistsError('Prior fits preserved')
    e.save_json(launch/'started.json',dict(pid=os.getpid(),start_ticks=ticks(os.getpid())))
    wait_random(p)
    children=[]
    for group in GROUPS:
        with (launch/(group+'.log')).open('x')as log:
            c=subprocess.Popen([sys.executable,'-u','-B','-m',__package__+'.train','worker','--host',host,'--group',group],stdout=log,stderr=subprocess.STDOUT,cwd=e.ROOT)
        children.append((group,c))
    e.save_json(launch/'workers.json',{g:dict(pid=c.pid,start_ticks=ticks(c.pid))for g,c in children})
    failed=[]
    for group,c in children:
        code=c.wait();ok=code==0 and (launch/group/'complete.json').exists()
        e.save_json(launch/(group+'_exit.json'),dict(process_exit=code,verified_complete=ok,automatic_retry=False))
        if not ok:failed.append(group)
    if failed:raise RuntimeError('Failed workers preserved: '+str(failed))
    runs=[r for g in GROUPS for r in e.read(launch/g/'complete.json')['runs']]
    if len(runs)!=p['expected_fits']:raise ValueError('Incomplete source matrix')
    e.guards(p);e.save_json(launch/'complete.json',dict(completed_fits=len(runs),runs=runs,target_access=False))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=('prepare','run','worker'))
    parser.add_argument('--host',choices=('ssh1','ssh2'),required=True);parser.add_argument('--group',choices=GROUPS)
    args=parser.parse_args();torch.set_num_threads(2);logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s')
    if args.mode=='prepare':prepare(args.host)
    elif args.mode=='run':controller(args.host)
    elif args.group:worker(args.host,args.group)
    else:parser.error('worker requires group')

if __name__=='__main__':main()
