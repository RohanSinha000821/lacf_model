"""CPU-only dependency checks; standard library so SSH need not import torch."""
from pathlib import Path
import hashlib
import json
import socket

def ticks(pid):
    try:
        s=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
        return None if s[0]=='Z'else s[19]
    except FileNotFoundError:return None

def bind():
    r=Path('/mnt/drive/rohan/audio-deepfake-detection');h={'richa-35':'ssh1','krish-geet':'ssh2'}[socket.gethostname()]
    root=r/'outputs/experiments/lacf_paper_a7_robustness';p=json.loads((root/'launch'/h/'provenance.json').read_text());stages={}
    for name in(['launch/'+h,'evaluations/launch']if h=='ssh2'else['launch/'+h]):
        base=root/name;started=json.loads((base/'started.json').read_text());current=ticks(started['pid']);parent=None
        if current is not None:
            if current!=started['start_ticks']:raise ValueError('Prior producer PID reused')
            pid=int(Path(f"/proc/{started['pid']}/stat").read_text().rsplit(')',1)[1].split()[1]);parent=dict(pid=pid,start_ticks=ticks(pid))
        stages[name]=dict(worker=started,pipeline=parent)
    hashes=dict(p['code_sha256'])
    recovery=root/'evaluations/launch/recovery.json'
    if h=='ssh2' and recovery.exists():
        for rel,digest in json.loads(recovery.read_text())['code_sha256'].items():
            if hashlib.sha256((r/rel).read_bytes()).hexdigest()!=digest:raise ValueError('Recovery runtime changed')
            hashes[rel]=digest
    return dict(host=socket.gethostname(),host_key=h,root=str(root),code_sha256=hashes,stages=stages,
        provenance_sha256=hashlib.sha256((root/'launch'/h/'provenance.json').read_bytes()).hexdigest())

def state(bound):
    if socket.gethostname()!=bound['host']:raise ValueError('Prior PID checks must run on original host')
    root=Path(bound['root']);r=root.parents[2]
    for rel,h in bound['code_sha256'].items():
        if hashlib.sha256((r/rel).read_bytes()).hexdigest()!=h:raise ValueError('Prior A7 runtime changed: '+rel)
    if hashlib.sha256((root/'launch'/bound['host_key']/'provenance.json').read_bytes()).hexdigest()!=bound['provenance_sha256']:raise ValueError('Prior source provenance changed')
    ready=True;bindings={}
    for name,original in bound['stages'].items():
        base=root/name;end=base/'exit.json';complete=base/'complete.json';worker=original['worker'];now=ticks(worker['pid'])
        if now is not None and now!=worker['start_ticks']:raise ValueError('Prior producer PID reused')
        if end.exists():
            x=json.loads(end.read_text())
            if not x.get('verified_complete')or x.get('process_exit')!=0 or x.get('logger_exit')!=0:raise ValueError('Prior source/evaluation pipeline failed')
            if now is not None:raise ValueError('Exit marker with live original producer')
            done=json.loads(complete.read_text());key='completed_evaluations'if name.startswith('evaluations')else'completed_fits';expected=8 if name.startswith('evaluations')else 4
            if done[key]!=expected:raise ValueError('Prior matrix incomplete')
            bindings[name]=hashlib.sha256(end.read_bytes()).hexdigest()
        else:
            ready=False
            if now is None:
                parent=original['pipeline']
                if not parent or ticks(parent['pid'])!=parent['start_ticks']:raise ValueError('Prior producer disappeared without successful exit')
    if bound['host_key']=='ssh2'and ready:
        flag=root/'complete.json'
        if not flag.exists():ready=False
        else:
            done=json.loads(flag.read_text())
            if done['corrected_fresh_fits']!=8 or done['corrected_target_evaluations']!=8 or done['total_results']!=48:raise ValueError('Prior corrected report incomplete')
            for name,key in(('summary.json','summary_sha256'),('seed_robustness_percent.csv','csv_sha256')):
                if hashlib.sha256((root/name).read_bytes()).hexdigest()!=done[key]:raise ValueError('Prior final report changed')
            bindings['final_report']=hashlib.sha256(flag.read_bytes()).hexdigest()
    return dict(ready=ready,successful_exit_bindings=bindings,host=bound['host_key'])
