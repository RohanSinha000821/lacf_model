"""Four fresh seed42 raw-audio source fits; no feature retention or target access."""
import argparse
import gc
import importlib
import itertools
import json
import logging
import os
import re
from pathlib import Path
import socket
import statistics
import subprocess
import sys
import time

import numpy as np
import torch
from audio_deepfake_detection.experiments.lacf_moe_live_audio.live import (
    BATCH,SEED,LiveBatches,audio_loader,load_encoders,source_datasets,
)
from audio_deepfake_detection.lacf_moe.model import LACFMoE
from audio_deepfake_detection.lacf.training import make_optimizer,train_epoch
from audio_deepfake_detection.metrics import calibrate_source_scores,compute_eer,compute_auroc,read_score_csv,write_score_csv
from audio_deepfake_detection.protocol import FOLDS,checkpoint_digest,save_score_manifest
from scripts.lacf.train_probes import seed_all,save_json
from scripts.lacf_moe.train import checkpoint,read
from scripts.token_fusion.train import replace_json
from scripts.feature_cache.cache_4s import pinned_files
from scripts.experiments.lacf_moe_relation_bce.train import prototypes,PROTOTYPE_SOURCE

ROOT=Path(__file__).resolve().parents[3]
FAMILY=ROOT/'outputs/experiments/lacf_moe_live_audio'
HEADER=ROOT/'outputs/experiments/lacf_diagnostics/frozen_features'
DATA=Path('/mnt/drive/audio-deepfake-cache')
ASSIGNMENTS={'ssh1':('f1','f2'),'ssh2':('f3','f4')}
HOSTS={'ssh1':'richa-35','ssh2':'krish-geet'}
PRECISION='BF16 encoder/head forward; FP32 pooling, normalization, relations, loss and exported scores'
RESERVE_GPU=28*1024**3
CAP_GPU=26*1024**3


def attempt_family(name):
    """Choose a fresh output namespace without moving historical attempts."""
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}',name):
        raise ValueError('Attempt must be a simple name of at most 64 characters')
    return FAMILY/'attempts'/name


def progress(launch,**status):
    replace_json(launch/'progress.json',dict(unix_time=time.time(),target_access=False,**status))


def guards(p,*,weights=False):
    for rel,h in p['code_sha256'].items():
        if checkpoint_digest(ROOT/rel)!=h:raise ValueError('Runtime changed: '+rel)
    for n,h in p['reference_header_sha256'].items():
        if checkpoint_digest(HEADER/n)!=h:raise ValueError('Reference feature identity changed')
    for n,h in p['prototype_source_sha256'].items():
        if checkpoint_digest(PROTOTYPE_SOURCE/n)!=h:raise ValueError('Original fixed anchor source changed')
    if weights and pinned_files()!=p['pretrained_local_files']:raise ValueError('Pinned official weight bytes changed')


def wait_resources(p):
    while True:
        guards(p)
        unknown=[]
        for line in subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).splitlines():
            if int(line.strip())!=os.getpid():unknown.append(int(line.strip()))
        free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits','-i','0'],text=True).strip())*1024**2
        ram=int(next(x.split()[1]for x in Path('/proc/meminfo').read_text().splitlines()if x.startswith('MemAvailable:')))*1024
        if not unknown and free>=RESERVE_GPU and ram>=12*1024**3:return
        logging.info('CPU WAIT unknown GPU jobs=%s freeGPU=%.2fGiB availableRAM=%.2fGiB',unknown,free/1024**3,ram/1024**3)
        time.sleep(15)


def runtime():
    if not torch.cuda.is_available()or not torch.cuda.is_bf16_supported(including_emulation=False):raise RuntimeError('Native BF16 required')
    torch.set_num_threads(2);torch.backends.nnpack.set_flags(False)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.cuda.set_per_process_memory_fraction(CAP_GPU/torch.cuda.get_device_properties(0).total_memory)


def code_hashes():
    paths={Path(m.__file__).resolve()for m in tuple(sys.modules.values())if getattr(m,'__file__',None)
        and Path(m.__file__).is_file()and Path(m.__file__).resolve().is_relative_to(ROOT)and Path(m.__file__).suffix=='.py'}
    paths.update(Path(__file__).parent.glob('*'))
    paths.update((ROOT/'src/audio_deepfake_detection/experiments/lacf_moe_live_audio').glob('*.py'))
    return {str(x.relative_to(ROOT)):checkpoint_digest(x)for x in sorted(paths)if x.is_file()}


def prepare(host):
    if socket.gethostname()!=HOSTS[host]:raise ValueError('Prepare on execution host')
    launch=FAMILY/'launch'/host
    if launch.exists():raise FileExistsError('Existing preparation preserved')
    importlib.import_module(__package__+'.audit')
    cfg=read(HEADER/'config.json');marker=read(HEADER/'complete.json')
    if checkpoint_digest(HEADER/'config.json')!=marker['config_sha256']or checkpoint_digest(HEADER/'execution_accelerated.json')!=marker['accelerated_execution_sha256']:raise ValueError('Reference cache header chain differs')
    p=dict(host=socket.gethostname(),host_key=host,folds=list(ASSIGNMENTS[host]),seed=SEED,
        output_root=str(FAMILY.relative_to(ROOT)),fresh_initialization=True,
        code_sha256=code_hashes(),reference_header_sha256={n:checkpoint_digest(HEADER/n)for n in ('config.json','complete.json','execution_accelerated.json')},
        prototype_source_sha256={n:checkpoint_digest(PROTOTYPE_SOURCE/n)for n in ('best.pt','config.json')},
        pretrained_local_files=pinned_files(),training='matched center/random0/random1 native <=10s; physical seed1234; record/view generators42/43',
        development='centered native <=10s; live encoders every epoch and reload',
        encoder_microbatches=dict(wavlm=32,clap=64),head_batch=BATCH,train_workers=16,dev_workers=8,prefetch=2,
        tensor_cap_gib=26,initial_free_gpu_gib=28,minimum_available_ram_gib=12,
        feature_cache_reads_for_training=False,feature_cache_writes=False,target_access=False,target_evaluation_queued=False,
        scope='four fresh source-only LACF-MoE BCE fits; matched-view live-encoder replication of cached seed42')
    prototypes(p);launch.mkdir(parents=True,exist_ok=False);save_json(launch/'provenance.json',p)
    print('Prepared',host,p['folds'],'seed42; source only; encoders live/frozen, no saved features',flush=True)


def build_head(fixed,device):
    result=LACFMoE(fixed).to(device)
    def dtype_check(module,args,out):
        if out.dtype!=torch.bfloat16:raise TypeError('Actual head logits must remain BF16')
    result.backend.classifier[-1].register_forward_hook(dtype_check)
    return result


def make_streams(datasets,collator,fold,encoders,*,train_workers=16,dev_workers=8):
    training=audio_loader([datasets[d,'train']for d in FOLDS[fold]['sources']],collator,training=True,workers=train_workers)
    dev={d:audio_loader([datasets[d,'dev']],collator,training=False,workers=dev_workers)for d in FOLDS[fold]['sources']}
    return LiveBatches(training,encoders),{d:LiveBatches(v,encoders)for d,v in dev.items()}


@torch.inference_mode()
def score_sources(head,streams,datasets,fold,logger=None):
    head.eval();scores={};by_domain={}
    for d in FOLDS[fold]['sources']:
        values=[];labels=[];started=time.monotonic()
        for index,batch in enumerate(streams[d],1):
            with torch.autocast(batch['wavlm'].device.type,dtype=torch.bfloat16):out=head(batch)['logit']
            if out.dtype!=torch.bfloat16 or not torch.isfinite(out).all():raise ValueError('Invalid live-source logits')
            values.append(out.float().cpu());labels.append(batch['labels'].cpu())
            if logger and (index%100==0 or index==len(streams[d])):
                logger.info('LIVE DEV %s batch%d/%d elapsed%.1fmin',d,index,len(streams[d]),(time.monotonic()-started)/60)
        scores[d]=torch.cat(values);actual=torch.cat(labels)
        expected=torch.tensor([y for _,y in datasets[d,'dev'].records])
        if not torch.equal(actual,expected):raise ValueError('Canonical source order or labels changed')
        by_domain[d]=dict(eer=compute_eer(actual.numpy(),scores[d].numpy()),auroc=compute_auroc(actual.numpy(),scores[d].numpy()))
        if logger:logger.info('LIVE DEV %s EER%.6f%% AUROC%.6f',d,100*by_domain[d]['eer'],by_domain[d]['auroc'])
    return scores,dict(by_domain=by_domain,macro_eer=statistics.mean(v['eer']for v in by_domain.values()),macro_auroc=statistics.mean(v['auroc']for v in by_domain.values()))


def compare_exports(run,scores,datasets,fold):
    inputs={}
    for d in FOLDS[fold]['sources']:
        ds=datasets[d,'dev'];ids=[x.split('/',2)[2]for x in ds.identifiers]
        name=f'source_dev_{d}.csv';expected=dict(zip(ids,[v for _,v in ds.records]))
        inputs[d]=read_score_csv(run/name,d,expected_labels=expected)
        order=sorted(range(len(ids)),key=ids.__getitem__)
        if not np.array_equal(inputs[d][1],scores[d].numpy()[order]):raise ValueError('Raw-source canonical export parity failed')
    return inputs


def fit(run,fold,p,fixed,datasets,encoders,collator,launch,logger,*,max_epochs=30,patience=5):
    guards(p,weights=True)
    if run.exists():raise FileExistsError('Prior raw-audio run preserved; no retry/resume')
    proof=read(launch/'preflight.json')
    if not proof['passed']or proof['fold']!=fold or proof['seed']!=SEED or proof['device']!='cuda' or not proof['bounded_live_source_serialized_reload_bit_exact']:raise ValueError('Actual-source GPU preflight required')
    run.mkdir(parents=True,exist_ok=False);handler=logging.FileHandler(run/'training.log');logger.addHandler(handler)
    try:
        # Reset all learning state after discarded source checks/encoder loading.
        seed_all(SEED);head=build_head(fixed,'cuda');opt=make_optimizer(head)
        stream,dev=make_streams(datasets,collator,fold,encoders)
        cfg=dict(study='lacf_moe_live_audio',model_name='LACF-MoE full, live frozen encoders, matched views',fold=fold,seed=SEED,seed_plan=[SEED],
            sources=list(FOLDS[fold]['sources']),excluded_target=FOLDS[fold]['target'],target_access=False,model=head.configuration(),
            batch_size=BATCH,accumulation=1,optimizer='AdamW',lr=.0003,weight_decay=.0001,scheduler='constant',max_epochs=max_epochs,patience=patience,
            precision=PRECISION,objective='detection BCE only',sampling='equal domain/class mass; replacement; recording count per epoch',
            training_views=p['training'],development_views=p['development'],physical_training_crops='same SHA256-keyed physical seed1234 intervals as original cache',
            selection='strict equal-domain macro source-dev EER; ties earlier',feature_cache_reads=False,feature_cache_writes=False,
            encoders_frozen_and_eval=True,encoder_forward_every_visit=True,
            train_records=stream.count,dev_records={d:len(datasets[d,'dev'])for d in dev},provenance=p,
            source_preflight_sha256=checkpoint_digest(launch/'preflight.json'),resume=False,
            comparison_limits='matched physical crops, record/view sampling, head initialization and recipe; BF16 encoder batch cohorts can cause numerical drift')
        save_json(run/'config.json',cfg);digest=checkpoint_digest(run/'config.json');best=float('inf');best_epoch=stale=0;selected=None
        with (run/'history.jsonl').open('x')as history:
            for epoch in range(1,max_epochs+1):
                guards(p);encoders.assert_frozen();progress(launch,phase='raw-audio production training',fold=fold,epoch=epoch,best_epoch=best_epoch)
                start=time.monotonic();loss,updates=train_epoch(head,stream,opt,'cuda',accumulation_steps=1,logger=logger,phase=f'LIVE {fold} epoch{epoch}')
                if loss['semantic']!=0 or loss['bonafide']!=0:raise ValueError('BCE-only contract violated')
                progress(launch,phase='live source development: encoders re-executed',fold=fold,epoch=epoch,best_epoch=best_epoch)
                values,metrics=score_sources(head,dev,datasets,fold,logger)
                if metrics['macro_eer']<best:best,best_epoch,stale,selected=metrics['macro_eer'],epoch,0,values
                else:stale+=1
                state=dict(model_state_dict=head.state_dict(),epoch=epoch,source_dev=metrics,config_sha256=digest)
                if stale==0:checkpoint(run/'best.pt',state)
                checkpoint(run/'last.pt',{**state,'optimizer_state_dict':opt.state_dict(),'best_epoch':best_epoch,'patience':stale})
                row=dict(epoch=epoch,losses=loss,updates=updates,source_dev=metrics,best_epoch=best_epoch,patience=stale,seconds=time.monotonic()-start,
                    live_records_encoded_total=encoders.records_encoded)
                history.write(json.dumps(row,allow_nan=False)+'\n');history.flush();logger.info('EPOCH %s %d sourceEER%.6f%% best%d patience%d/%d %.1fs',fold,epoch,100*metrics['macro_eer'],best_epoch,stale,patience,row['seconds'])
                if stale>=patience:break
        state=torch.load(run/'best.pt',map_location='cpu',weights_only=True);del head,opt
        head=build_head(fixed,'cuda');head.load_state_dict(state['model_state_dict'],strict=True)
        progress(launch,phase='ALL-source live serialized selected reload',fold=fold,best_epoch=best_epoch)
        values,metrics=score_sources(head,dev,datasets,fold,logger)
        if metrics!=state['source_dev']or any(not torch.equal(values[d],selected[d])for d in values):raise ValueError('ALL-source live reload not bitexact')
        for d in FOLDS[fold]['sources']:
            ds=datasets[d,'dev'];ids=[x.split('/',2)[2]for x in ds.identifiers]
            write_score_csv(run/f'source_dev_{d}.csv',zip(ids,itertools.repeat(d),[y for _,y in ds.records],values[d].tolist()))
        inputs=compare_exports(run,values,datasets,fold);calibration=calibrate_source_scores(inputs)
        if abs(calibration['source_dev']['macro_eer']-best)>1e-12:raise ValueError('Source calibration EER differs')
        save_json(run/'source_calibration.json',calibration)
        save_json(run/'metrics.json',dict(fold=fold,seed=SEED,source_dev=metrics,best_epoch=best_epoch,final_epoch=epoch,target_access=False))
        proof=dict(passed=True,device='cuda',all_source_raw_audio_reencoded=True,all_source_score_bit_exact=True,
            source_records={d:len(v)for d,v in values.items()},feature_cache_reads=False,feature_cache_writes=False,target_access=False)
        save_json(run/'source_validation.json',proof)
        hashes={f'source_dev_{d}.csv':checkpoint_digest(run/f'source_dev_{d}.csv')for d in FOLDS[fold]['sources']}
        done=dict(fold=fold,seed=SEED,sources=list(FOLDS[fold]['sources']),best_epoch=best_epoch,final_epoch=epoch,
            best_macro_source_dev_eer=best,selected_checkpoint_reloaded_and_source_verified=True,
            best_checkpoint_sha256=checkpoint_digest(run/'best.pt'),config_sha256=digest,source_scores_sha256=hashes,
            metrics_sha256=checkpoint_digest(run/'metrics.json'),calibration_sha256=checkpoint_digest(run/'source_calibration.json'),
            source_validation_sha256=checkpoint_digest(run/'source_validation.json'),target_access=False)
        guards(p,weights=True);save_json(run/'training_complete.json',done)
        save_score_manifest(run,dict(fold=fold,seed=SEED,sources=list(FOLDS[fold]['sources']),target_access=False,
            checkpoint_sha256=done['best_checkpoint_sha256'],training_completion_sha256=checkpoint_digest(run/'training_complete.json'),score_sha256=hashes,
            inference=dict(feature_cache=False,encoders_live=True,precision=PRECISION,head_batch=BATCH)))
        logger.info('COMPLETE LIVE FIT %s seed42 selected%d EER%.6f%%; ALL-source reload/export/calibration verified',fold,best_epoch,100*best)
        return done
    finally:logger.removeHandler(handler);handler.close()


def probe(host):
    """Bounded real-source feasibility only; no production fit or target access."""
    launch=FAMILY/'launch'/host;p=read(launch/'provenance.json')
    if socket.gethostname()!=p['host'] or (launch/'probe_started.json').exists():
        raise ValueError('Wrong host or existing probe preserved; no automatic retry')
    guards(p,weights=True)
    save_json(launch/'probe_started.json',dict(pid=os.getpid(),start_ticks=Path('/proc/self/stat').read_text().split()[21]))
    progress(launch,phase='bounded probe: CPU resource gate');wait_resources(p);runtime()
    progress(launch,phase='bounded probe: loading local frozen encoders')
    encoders,collator,_=load_encoders(read(HEADER/'config.json'))
    fixed,_=prototypes(p);fold=ASSIGNMENTS[host][0]
    progress(launch,phase='bounded probe: reading canonical source metadata',fold=fold)
    datasets,evidence=source_datasets(fold,DATA,read(HEADER/'complete.json'))
    from scripts.experiments.lacf_moe_live_audio.audit import preflight,paired_audit
    progress(launch,phase='bounded probe: discarded actual-source finite update/reload',fold=fold)
    report=preflight(datasets,fixed,encoders,collator,fold,p,logging.getLogger('probe'))
    progress(launch,phase='bounded probe: source-only raw versus cache comparison',fold=fold)
    report['paired_source_cache_audit']=paired_audit(datasets,encoders,collator,HEADER)
    report['source_membership']=evidence
    save_json(launch/'probe.json',report)
    progress(launch,phase='bounded source probe complete; production not started',fold=fold)
    print(json.dumps(report,indent=2),flush=True)


def run(host):
    launch=FAMILY/'launch'/host;p=read(launch/'provenance.json')
    if socket.gethostname()!=p['host']or (launch/'started.json').exists():raise ValueError('Wrong host or previous attempt')
    if any((FAMILY/f/str(SEED)).exists()for f in ASSIGNMENTS[host]):raise FileExistsError('Existing fits preserved')
    probe_report=read(launch/'probe.json')
    if not probe_report['passed']:raise ValueError('Successful source GPU probe required')
    guards(p,weights=True);save_json(launch/'started.json',dict(pid=os.getpid(),start_ticks=Path('/proc/self/stat').read_text().split()[21]))
    progress(launch,phase='CPU resource gate before encoder loading');wait_resources(p);runtime()
    encoders,collator,_=load_encoders(read(HEADER/'config.json'))
    fixed,_=prototypes(p);marker=read(HEADER/'complete.json');completed=[]
    from scripts.experiments.lacf_moe_live_audio.audit import preflight
    for fold in ASSIGNMENTS[host]:
        fl=launch/fold;fl.mkdir(exist_ok=False);guards(p,weights=True)
        progress(fl,phase='reading canonical source metadata; no feature payloads',fold=fold)
        datasets,evidence=source_datasets(fold,DATA,marker);save_json(fl/'source_membership.json',evidence)
        progress(fl,phase='discarded actual-source raw-audio GPU preflight',fold=fold)
        report=preflight(datasets,fixed,encoders,collator,fold,p,logging.getLogger('live_'+fold));save_json(fl/'preflight.json',report)
        fit(FAMILY/fold/str(SEED),fold,p,fixed,datasets,encoders,collator,fl,logging.getLogger('live_'+fold))
        completed.append(dict(fold=fold,seed=SEED,completion_sha256=checkpoint_digest(FAMILY/fold/str(SEED)/'training_complete.json')))
        replace_json(launch/'queue_status.json',dict(completed_fits=len(completed),runs=completed));del datasets;gc.collect();torch.cuda.empty_cache()
    guards(p,weights=True);save_json(launch/'complete.json',dict(completed_fits=2,runs=completed,target_access=False))
    progress(launch,phase='both assigned source-only fits complete',completed_fits=2)


def main():
    global FAMILY
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=('prepare','probe','run'));parser.add_argument('--host',choices=ASSIGNMENTS,required=True)
    parser.add_argument('--attempt',help='Fresh output namespace; preserves all earlier attempts')
    args=parser.parse_args();torch.set_num_threads(2);logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s')
    if args.attempt:FAMILY=attempt_family(args.attempt)
    if args.mode=='prepare':prepare(args.host)
    elif args.mode=='probe':probe(args.host)
    else:run(args.host)

if __name__=='__main__':main()
