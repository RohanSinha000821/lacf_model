"""One-shot, bound-producer SSH1 output handoff; no caches or overwriting."""
from pathlib import Path
import logging
import os
import subprocess
import shlex
import tempfile
import time
import json
from scripts.experiments.a1_prototype_learning import engine as e,common

PEER='ubuntu@192.168.20.39'
SSH=['ssh','-i',str(e.ROOT/'docs/local/instance_transfer_20261007/transfer_ed25519'),'-o','BatchMode=yes','-o','IdentitiesOnly=yes','-o','StrictHostKeyChecking=yes','-o','HostKeyAlias=10.212.168.154','-o','UserKnownHostsFile='+str(e.ROOT/'docs/local/ssl_partial_readiness_20261105T182920+0100/ssh2_known_hosts'),'-o','ConnectTimeout=10']

def remote(code):
    return subprocess.run([*SSH,PEER,'python3','-'],input=code,text=True,capture_output=True,check=True).stdout

def validate_remote(manifest,complete=False):
    code="from pathlib import Path\nimport json,hashlib\nr=Path("+repr(str(e.ROOT))+");m=json.loads("+repr(json.dumps(manifest))+ ")\n"
    code+="""for rel,h in m.items():
 p=r/rel
 if p.exists() and hashlib.sha256(p.read_bytes()).hexdigest()!=h:raise RuntimeError('Conflicting destination: '+rel)
"""
    if complete:
        code+="""for rel,h in m.items():
 p=r/rel
 if not p.is_file()or hashlib.sha256(p.read_bytes()).hexdigest()!=h:raise RuntimeError('Transferred hash mismatch: '+rel)
"""
        code+="p=r/"+repr(str((e.FAMILY/'ssh1_transfer_complete.json').relative_to(e.ROOT)))+"\nwith p.open('x')as f:json.dump({'verified':True,'files_sha256':m},f,indent=2)\n"
    return remote(code)

def run():
    if common.own_host()!='ssh1':raise ValueError('Handoff runs on SSH1')
    launch=e.FAMILY/'launch/ssh1';p=e.read(launch/'provenance.json');e.guards(p)
    flag=e.FAMILY/'handoff_started.json'
    if flag.exists():raise FileExistsError('Prior handoff preserved')
    e.save_json(flag,dict(pid=os.getpid(),start_ticks=common.ticks(os.getpid())))
    try:
        while not(launch/'started.json').exists():
            if(launch/'exit.json').exists():raise ValueError('Source failed before starting')
            time.sleep(15)
        bound=e.read(launch/'started.json')
        while not(launch/'exit.json').exists():
            e.guards(p);current=common.ticks(bound['pid'])
            if current is not None and current!=bound['start_ticks']:raise ValueError('Original source PID reused')
            if current is None and not(launch/'complete.json').exists():raise ValueError('Original source producer failed/disappeared')
            logging.info('CPU WAIT for original SSH1 producer, twelve source completions and logger exit')
            time.sleep(15)
        common.source_exit('ssh1');e.guards(p)
        roots=[launch,*[e.paths(*case)[0]for f in e.ASSIGNMENTS['ssh1']for case in e.fresh_cases('ssh1',f)]];files={}
        for root in roots:
            for path in root.rglob('*'):
                if path.is_symlink():raise ValueError('Unexpected symlink in transfer')
                if path.is_file()and path.suffix in('.json','.jsonl','.csv','.log','.pt'):
                    rel=str(path.relative_to(e.ROOT));files[rel]=e.checkpoint_digest(path)
        validate_remote(files)
        with tempfile.TemporaryDirectory(prefix='a1_prototype_handoff_')as tmp:
            listing=Path(tmp)/'files.txt';listing.write_text('\n'.join(sorted(files))+'\n')
            subprocess.run(['rsync','-a','--ignore-existing','--partial','--partial-dir=.transfer-partial','--files-from='+str(listing),'-e',shlex.join(SSH),str(e.ROOT)+'/',PEER+':'+str(e.ROOT)+'/'],check=True)
        validate_remote(files,complete=True)
        e.save_json(e.FAMILY/'handoff_complete.json',dict(verified=True,transferred_files=len(files),files_sha256=files))
        print('Verified missing-or-identical SSH1 source output handoff',len(files),'files',flush=True)
    except Exception as error:
        e.save_json(e.FAMILY/'handoff_failed.json',dict(error=str(error),automatic_retry=False))
        try:remote("from pathlib import Path\nimport json\np=Path("+repr(str(e.FAMILY/'ssh1_transfer_failed.json'))+")\nwith p.open('x')as f:json.dump({'failed':True,'automatic_retry':False},f)\n")
        except Exception:pass
        raise

if __name__=='__main__':
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s');run()
