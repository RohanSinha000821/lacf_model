"""Evaluate all twelve fixed BCE-only random-anchor source selections."""

import argparse
import fcntl
import gc
import json
import logging
import os
from pathlib import Path
import socket
import subprocess
import sys

import torch

from audio_deepfake_detection.protocol import canonical_score_labels
from scripts.experiments.lacf_moe_ablations import evaluate as shared
from scripts.experiments.lacf_moe_js_ablations.evaluate import RECIPE, verify_result
from scripts.experiments.lacf_moe_random_anchors import train

ROOT, FAMILY = train.ROOT, train.FAMILY
OUTPUT, LAUNCH = FAMILY/'evaluations', FAMILY/'evaluations/launch'


def verify_fit(fold, variant):
    if fold not in train.core.FOLDS or variant not in train.models.VARIANTS:
        raise ValueError('Only predefined RA1/RA2/RA3 x F1--F4, training seed1234')
    group=next(g for g,folds in train.GROUPS.items() if fold in folds)
    producer=train.LAUNCH;run=FAMILY/(variant+'_'+train.models.NAMES[variant])/fold/'1234'
    if (shared.read(producer/'exit.json').get('verified_complete') is not True
            or shared.read(producer/'exit.json').get('process_exit')!=0
            or shared.read(producer/'exit.json').get('logger_exit')!=0
            or shared.read(producer/'complete.json')['completed_fits']!=12
            or shared.read(producer/(group+'_exit.json')).get('process_exit')!=0
            or shared.read(producer/(group+'_exit.json')).get('verified_complete') is not True
            or shared.read(producer/group/'complete.json')['completed_fits']!=6):
        raise ValueError('Successful original source producer required')
    published=shared.read(producer/group/fold/'complete.json')
    matches=[x for x in published['runs'] if x['variant']==variant and x['fold']==fold]
    if (published['completed_fits']!=3 or published['target_access'] is not False
            or len(matches)!=1 or matches[0]['completion_sha256']!=shared.checkpoint_digest(run/'training_complete.json')):
        raise ValueError('Worker-published source selection changed')
    labels={d:canonical_score_labels(d,'dev',train.core.DATA) for d in train.core.FOLDS[fold]['sources']}
    done=train.verify_completion(run,fold,variant,labels);config=shared.read(run/'config.json')
    if (config['fold']!=fold or config['seed']!=1234
            or config['excluded_target']!=train.core.FOLDS[fold]['target']
            or any(config.get(k)!=v for k,v in RECIPE.items())
            or config['precision']!='BF16 mixed; sensitive FP32; reference BF16-rounded logits'):
        raise ValueError('Fixed source recipe changed')
    train.core.guards(config['provenance']);train.core.validate_preflight(config['provenance'],fold,variant,'cuda')
    state=torch.load(run/'best.pt',map_location='cpu',weights_only=True)
    model=train.models.build_model(variant,state['model_state_dict']['backend.prototypes']).eval()
    model.load_state_dict(state['model_state_dict'],strict=True)
    return run,config,done,model.requires_grad_(False)


def guards(p):
    train.core.guards(p)
    for rel,digest in p['input_sha256'].items():
        if shared.checkpoint_digest(ROOT/rel)!=digest:raise ValueError('Bound source input changed: '+rel)


def prepare():
    if LAUNCH.exists():raise FileExistsError('Prior target preparation preserved')
    p=shared.read(train.LAUNCH/'provenance.json');train.core.guards(p)
    for variant in train.models.VARIANTS:train.prototypes(variant,p)
    with train.controls():
        for f in train.core.FOLDS:
            for v in train.models.VARIANTS:verify_fit(f,v)
    inputs={}
    for path in FAMILY.rglob('*'):
        if path.is_file() and 'evaluations' not in path.relative_to(FAMILY).parts:
            inputs[str(path.relative_to(ROOT))]=shared.checkpoint_digest(path)
    p={**p,'host':socket.gethostname(),'expected_evaluations':12,'input_sha256':inputs,
       'producer_completion_sha256':{f:shared.checkpoint_digest(shared.PRODUCERS/f/'1234/evaluation_complete.json') for f in train.core.FOLDS}}
    LAUNCH.mkdir(parents=True,exist_ok=False);shared.save_json(LAUNCH/'provenance.json',p)
    print('Prepared twelve fixed random-anchor target evaluations',flush=True)


def evaluate_one(fold,variant,p,logger,retained):
    output=OUTPUT/(variant+'_'+train.models.NAMES[variant])/fold/'1234'
    if output.exists():raise FileExistsError('Existing target attempt preserved')
    guards(p);run,config,done,model=verify_fit(fold,variant)
    train.wait_resources(p,workers=LAUNCH/'workers.json');shared.runtime();model.to('cuda')
    validation=shared.source_reload(model,run,config,fold,variant,'cuda',logger,retained)
    if not validation.get('passed') or not validation.get('full_source_score_bit_exact'):
        raise ValueError('Fresh ALL-source parity required before target access')
    guards(p);shared.save_json(LAUNCH/fold/('source_validation_'+variant+'.json'),validation)
    shared.finish_evaluation(model,run,output,fold,'LACF-MoE random anchors BCE '+variant,train.models.STUDY,
        config,done,validation,p,'cuda',logger,inputs='concat',batch_size=132,bootstrap_resamples=1000)
    guards(p);return verify_result(output)


def worker(fold):
    launch=LAUNCH/fold;launch.mkdir(exist_ok=False)
    p=shared.read(LAUNCH/'provenance.json')
    if p['host']!=socket.gethostname():raise ValueError('Prepare on execution host')
    shared.save_json(launch/'started.json',dict(pid=os.getpid(),start_ticks=Path('/proc/self/stat').read_text().split()[21]))
    logger=logging.getLogger('bce_eval_'+fold);retained={};completed=[]
    marker=shared.read(train.core.CACHE/'complete.json')
    need=sum(marker['splits'][d+'/dev']['unique_rows']*(13*768+512)*4 for d in train.core.FOLDS[fold]['sources'])+4*1024**3
    with (LAUNCH/'cache_loading.lock').open('a') as lock:
        shared.replace_json(launch/'progress.json',dict(phase='waiting for source-dev cache lock',target_access=False))
        fcntl.flock(lock,fcntl.LOCK_EX);train.wait_resources(p,additional_ram=need,workers=LAUNCH/'workers.json')
        guards(p);shared.replace_json(launch/'progress.json',dict(phase='verifying/loading source-dev cache',target_access=False))
        shared.source_bank(train.core.CACHE,fold,train.core.DATA,logger,retained)
    with train.controls():
        for variant in train.models.VARIANTS:
            shared.replace_json(launch/'progress.json',dict(phase='source verification then cached target evaluation',variant=variant,completed_evaluations=len(completed)))
            digest=evaluate_one(fold,variant,p,logger,retained)
            completed.append(dict(fold=fold,variant=variant,completion_sha256=digest))
            shared.replace_json(launch/'queue_status.json',dict(runs=completed,completed_evaluations=len(completed)))
            gc.collect();torch.cuda.empty_cache()
    shared.save_json(launch/'complete.json',dict(completed_evaluations=3,runs=completed))
    shared.replace_json(launch/'progress.json',dict(phase='all three random-bank target evaluations verified complete',completed_evaluations=3))


def controller():
    p=shared.read(LAUNCH/'provenance.json');guards(p)
    if p['host']!=socket.gethostname() or (LAUNCH/'started.json').exists():raise ValueError('Wrong host or prior attempt')
    if any((OUTPUT/(v+'_'+train.models.NAMES[v])).exists() for v in train.models.VARIANTS):raise FileExistsError('Prior outputs preserved')
    shared.save_json(LAUNCH/'started.json',dict(pid=os.getpid(),expected_evaluations=12))
    children=[]
    for fold in train.core.FOLDS:
        with (LAUNCH/(fold+'.log')).open('x') as log:
            c=subprocess.Popen([sys.executable,'-u','-B','-m',__package__+'.evaluate','worker','--fold',fold],stdout=log,stderr=subprocess.STDOUT,cwd=ROOT)
        children.append((fold,c))
    shared.save_json(LAUNCH/'workers.json',{f:dict(pid=c.pid) for f,c in children})
    failed=[]
    for f,c in children:
        code=c.wait();ok=code==0 and (LAUNCH/f/'complete.json').exists()
        shared.save_json(LAUNCH/(f+'_exit.json'),dict(process_exit=code,verified_complete=ok,automatic_retry=False))
        if not ok:failed.append(f)
    if failed:raise RuntimeError('Failed evaluations preserved without retry: '+str(failed))
    shared.save_json(LAUNCH/'complete.json',dict(completed_evaluations=12,source_selected_only=True))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=('prepare','run','worker'))
    parser.add_argument('--fold',choices=train.core.FOLDS);args=parser.parse_args()
    torch.set_num_threads(2);logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s')
    if args.mode=='prepare':prepare()
    elif args.mode=='run':controller()
    elif args.fold:worker(args.fold)
    else:parser.error('worker requires --fold')


if __name__=='__main__':main()
