"""Eight fresh17-D manuscript A7 fits; seed42 SSH1, seed2026 SSH2."""
import argparse
import gc
import importlib
import logging
import os
from pathlib import Path
import socket
import sys
import torch
from audio_deepfake_detection.lacf.probes import load_split
from scripts.experiments.lacf_paper_a7_robustness import engine as e,common,reuse
from scripts.experiments.lacf_moe_js_ablations.train import required_cache_bytes,finite_features
from scripts.experiments.lacf_moe_relation_bce.train import PROTOTYPE_SOURCE

LAUNCH=e.FAMILY/'launch'

def prepare(host):
    if common.own_host()!=host:raise ValueError('Prepare on execution host')
    launch=LAUNCH/host
    if launch.exists():raise FileExistsError('Existing preparation preserved')
    for name in ('evaluate','handoff','report'):importlib.import_module(__package__+'.'+name)
    if not reuse.INDEX.is_file():raise FileNotFoundError('Verified manuscript A7 reuse index required')
    paths={Path(m.__file__).resolve()for m in tuple(sys.modules.values())if getattr(m,'__file__',None)
        and Path(m.__file__).is_file()and Path(m.__file__).resolve().is_relative_to(e.ROOT)and Path(m.__file__).suffix=='.py'}
    paths.update(Path(__file__).parent.glob('*'));paths.update((e.ROOT/'src/audio_deepfake_detection/experiments'/e.STUDY).glob('*.py'));paths.add(reuse.INDEX)
    hashes={str(p.relative_to(e.ROOT)):e.checkpoint_digest(p)for p in paths if p.is_file()}
    p=dict(host=socket.gethostname(),host_key=host,study=e.STUDY,seed_plan=list(e.SEEDS),code_sha256=hashes,
        cache=str(e.CACHE),cache_config_sha256=e.checkpoint_digest(e.CACHE/'config.json'),
        cache_completion_sha256=e.checkpoint_digest(e.CACHE/'complete.json'),cache_execution_sha256=e.checkpoint_digest(e.CACHE/'execution_accelerated.json'),
        prototype_source_sha256={n:e.checkpoint_digest(PROTOTYPE_SOURCE/n)for n in('best.pt','config.json')},
        expected_fits=4,seed=42 if host=='ssh1'else 2026,folds=list(e.FOLDS),target_access=False,target_evaluation_queued=True,
        objective='detection BCE only',protected_live=common.bind_live(host),minimum_available_ram_gib=12,
        cached_tensor_cap_gib=1,cached_operational_allowance_gib=2,protected_live_allowance_gib=28,shared_margin_gib=2)
    e.fixed_prototypes(p);common.live_active(p);launch.mkdir(parents=True,exist_ok=False);e.save_json(launch/'provenance.json',p)
    print('Prepared',host,'four fresh manuscript A7 fits; no encoders/new caches',flush=True)

def run(host):
    launch=LAUNCH/host;p=e.read(launch/'provenance.json');e.guards(p)
    if common.own_host()!=host or (launch/'started.json').exists():raise ValueError('Wrong host or prior attempt')
    if any(e.paths(*case)[0].exists()for f in e.FOLDS for case in e.fresh_cases(host,f)):raise FileExistsError('Existing fit preserved')
    e.save_json(launch/'started.json',dict(pid=os.getpid(),start_ticks=common.ticks(os.getpid())))
    e.PROGRESS=launch/'progress.json';fixed,evidence=e.fixed_prototypes(p);p={**p,'prototypes':evidence}
    marker=e.read(e.CACHE/'complete.json');completed=[];logger=logging.getLogger('paper_a7_'+host)
    for fold in e.FOLDS:
        fl=launch/fold;fl.mkdir(exist_ok=False)
        common.wait_resources(p,required_cache_bytes(fold,marker)+4*1024**3)
        e.progress(phase='verifying/loading source cache; no training updates yet',fold=fold,seed=p['seed'])
        bank={(d,s):load_split(e.CACHE,d,s,marker['splits'][d+'/'+s],e.DATA,logger=logger)for d in e.FOLDS[fold]['sources']for s in('train','dev')}
        if any(not finite_features(ds.wavlm)or not finite_features(ds.clap)for ds in bank.values()):raise ValueError('Nonfinite source feature payload')
        e.save_json(fl/'cache_validation.json',dict(fold=fold,canonical_ids_labels_payloads_finiteness_verified=True,target_access=False))
        common.wait_resources(p);e.target_helpers.runtime()
        model,_,seed=e.fresh_cases(host,fold)[0]
        e.progress(phase='discarded actual-source GPU preflight',model=model,fold=fold,seed=seed)
        proof=fl/'source_validation.json';e.save_json(proof,e.preflight(bank,fixed,model,fold,seed,p,'cuda',logger))
        current={**p,'source_validation_record':str(proof),'source_validation_sha256':e.checkpoint_digest(proof)}
        common.wait_resources(p);run,_=e.paths(model,fold,seed);e.fit(bank,fixed,run,model,fold,seed,current,'cuda',logger)
        completed.append(dict(model=model,fold=fold,seed=seed,completion_sha256=e.checkpoint_digest(run/'training_complete.json')))
        e.replace_json(launch/'queue_status.json',dict(completed_fits=len(completed),runs=completed))
        del bank;gc.collect();torch.cuda.empty_cache()
    e.guards(p);common.live_active(p);e.save_json(launch/'complete.json',dict(completed_fits=4,runs=completed,target_access=False))
    e.progress(phase='all four source fits complete',completed_fits=4)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('prepare','run'));p.add_argument('--host',choices=('ssh1','ssh2'),required=True);args=p.parse_args()
    torch.set_num_threads(2);logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s')
    prepare(args.host)if args.mode=='prepare'else run(args.host)
if __name__=='__main__':main()
