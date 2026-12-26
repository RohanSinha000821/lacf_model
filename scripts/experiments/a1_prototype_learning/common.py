"""One small cached worker per host, preserving the bound live-audio worker."""
import json
import os
from pathlib import Path
import socket
import subprocess
import time
from scripts.experiments.a1_prototype_learning import engine as e
from scripts.experiments.lacf_moe_js_ablations.train import ram_available

GiB=1024**3
LIVE_ALLOWANCE=28*GiB  # Original26GiB allocator plus2GiB context/operational allowance.
HEAD_ALLOWANCE=2*GiB
SHARED_MARGIN=2*GiB

def own_host():
    names={'richa-35':'ssh1','krish-geet':'ssh2'}
    if socket.gethostname() not in names:raise ValueError('Unknown execution host')
    return names[socket.gethostname()]

def ticks(pid):
    try:
        fields=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
        return None if fields[0]=='Z' else fields[19]
    except FileNotFoundError:return None

def bind_live(host):
    meta=e.read(e.ROOT/'docs/local/lacf_moe_live_audio_restart_20261222/attempt.json')
    root=e.ROOT/'outputs/experiments/lacf_moe_live_audio/attempts'/meta['attempt']
    launch=root/'launch'/host;p=e.read(launch/'provenance.json');started=e.read(launch/'started.json')
    if p['tensor_cap_gib']!=26 or ticks(started['pid'])!=started['start_ticks']:
        raise ValueError('Expected original active live-audio worker')
    parent=int(Path(f"/proc/{started['pid']}/stat").read_text().rsplit(')',1)[1].split()[1])
    top=int(Path(f'/proc/{parent}/stat').read_text().rsplit(')',1)[1].split()[1])
    command=Path(f'/proc/{top}/cmdline').read_bytes().replace(b'\0',b' ').decode()
    if 'lacf_moe_live_audio_restart_20261222/launch_' not in command:raise ValueError('Original live pipeline shell not found')
    return dict(root=str(root),launch=str(launch),worker=started,pipeline=dict(pid=top,start_ticks=ticks(top)),code_sha256=p['code_sha256'],
        provenance_sha256=e.checkpoint_digest(launch/'provenance.json'),folds=meta['folds'][host])

def live_active(p):
    bound=p['protected_live'];launch=Path(bound['launch'])
    for rel,h in bound['code_sha256'].items():
        if e.checkpoint_digest(e.ROOT/rel)!=h:raise ValueError('Protected live runtime changed: '+rel)
    if e.checkpoint_digest(launch/'provenance.json')!=bound['provenance_sha256']:raise ValueError('Protected live provenance changed')
    for name in ('run_exit.json','controller_exit.json'):
        if (launch/name).exists():
            x=e.read(launch/name)
            if x.get('python_exit',0)!=0 or x.get('logger_exit',0)!=0 or x.get('exit',0)!=0:
                raise ValueError('Protected live-audio producer failed; new study held')
    worker=bound['worker'];actual=ticks(worker['pid'])
    if actual is not None:
        if actual!=worker['start_ticks']:raise ValueError('Protected live PID reused')
        return True
    # Allow the original shell to finish its successful exit record; no restart.
    if not (launch/'controller_exit.json').exists():
        original=bound['pipeline'];current=ticks(original['pid'])
        if current!=original['start_ticks']:raise ValueError('Live pipeline disappeared without successful exit')
        return True
    done=e.read(launch/'complete.json')
    if done['completed_fits']!=2:raise ValueError('Live pipeline disappeared without full completion')
    for fit in done['runs']:
        path=Path(bound['root'])/fit['fold']/str(fit['seed'])/'training_complete.json'
        if e.checkpoint_digest(path)!=fit['completion_sha256']:raise ValueError('Live source completion changed')
    return False

def admission(free,ram,used_live,used_head,active,additional_ram=0,unknown=()):
    reserve=max(0,LIVE_ALLOWANCE-used_live)if active else 0
    reserve+=max(0,HEAD_ALLOWANCE-used_head)+SHARED_MARGIN
    return not unknown and free>=reserve and ram>=additional_ram+12*GiB

def wait_resources(p,additional_ram=0):
    while True:
        e.guards(p);active=live_active(p);bound=p['protected_live']['worker'];used={};unknown=[]
        allowed={os.getpid()}|({bound['pid']}if active else set())
        for line in subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True).splitlines():
            pid,memory=line.split(',');pid=int(pid);used[pid]=float(memory)*1024**2
            if pid not in allowed:unknown.append(pid)
        free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits','-i','0'],text=True).strip())*1024**2
        if admission(free,ram_available(),used.get(bound['pid'],0),used.get(os.getpid(),0),active,additional_ram,unknown):return
        e.progress(phase='CPU resource wait; preserving live28GiB + head2GiB + shared2GiB and12GiB RAM',unknown_gpu_pids=unknown,additional_ram_gib=additional_ram/GiB)
        time.sleep(15)

def source_exit(host):
    root=e.FAMILY/'launch'/host
    x=e.read(root/'exit.json');done=e.read(root/'complete.json')
    if x.get('verified_complete')is not True or x.get('process_exit')!=0 or x.get('logger_exit')!=0 or done['completed_fits']!=12:
        raise ValueError('Successful original source worker/logger required')
    expected={c for fold in e.ASSIGNMENTS[host]for c in e.fresh_cases(host,fold)}
    actual={(x['model'],x['fold'],x['seed'])for x in done['runs']}
    if len(done['runs'])!=12 or actual!=expected:raise ValueError('Complete original twelve-case matrix required')
    if e.read(root/'provenance.json')['host']==socket.gethostname()and ticks(e.read(root/'started.json')['pid'])is not None:raise ValueError('Original source producer has not exited')
    for fit in done['runs']:
        run,_=e.paths(fit['model'],fit['fold'],fit['seed'])
        if e.checkpoint_digest(run/'training_complete.json')!=fit['completion_sha256']:raise ValueError('Published source completion changed')
    return done

def bind_dependencies(host):
    from scripts.experiments.a1_prototype_learning import prior,handoff
    local=prior.bind()
    result={host:local}
    if host=='ssh1':
        code="import sys,json;sys.dont_write_bytecode=True;sys.path.insert(0,"+repr(str(e.ROOT/'scripts/experiments/a1_prototype_learning'))+");import prior;print(json.dumps(prior.bind()))"
        result['ssh2']=json.loads(handoff.remote(code))
    return result

def wait_dependencies(p):
    from scripts.experiments.a1_prototype_learning import prior,handoff
    while True:
        e.guards(p);states={}
        for host,bound in p['prior_a7'].items():
            if host==own_host():states[host]=prior.state(bound)
            else:
                code="import sys,json;sys.dont_write_bytecode=True;sys.path.insert(0,"+repr(str(e.ROOT/'scripts/experiments/a1_prototype_learning'))+");import prior;print(json.dumps(prior.state(json.loads("+repr(json.dumps(bound))+"))))"
                states[host]=json.loads(handoff.remote(code))
        if all(s['ready']for s in states.values()):
            e.save_json(e.FAMILY/'launch'/own_host()/'prior_a7_release.json',dict(prior_pipeline_completed=True,states=states));return
        e.progress(phase='CPU-only wait for original complete paper-A7 source/evaluation pipeline',prior_states=states,target_access=False)
        time.sleep(15)
