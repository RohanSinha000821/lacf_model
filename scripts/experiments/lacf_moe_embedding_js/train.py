"""Two RAM-gated workers, E1/E2/E3 on four full source folds, seed1234."""

import argparse
from contextlib import contextmanager
import fcntl
import gc
import hashlib
import importlib
import json
import logging
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

import torch

from audio_deepfake_detection.experiments.lacf_moe_embedding_js import model as models
from audio_deepfake_detection.lacf.model import CONCEPTS, TEMPLATES
from audio_deepfake_detection.lacf.probes import load_split
from scripts.experiments.lacf_moe_ablations import train as core
from scripts.experiments.lacf_moe_js_ablations.train import finite_features, ram_available, required_cache_bytes
from scripts.experiments.lacf_moe_embedding_js.verify import verify_completion as verify_saved_completion

ROOT = core.ROOT
FAMILY = ROOT / 'outputs/experiments/lacf_moe_embedding_js'
LAUNCH = FAMILY / 'launch'
GROUPS = {'a': ('f1', 'f2'), 'b': ('f3', 'f4')}
PROTOTYPE_SOURCE = ROOT / 'outputs/experiments/lacf_moe_ablations/losses/C2_bce_bonafide_js/f2/1234'
PROTOTYPE_SHA256 = '2fa7234bfa5c7c449170d9cfcf6e4345aef1435381fff5721c498409a019bc20'


@contextmanager
def controls():
    replacements = dict(STUDY=models.STUDY, CORE=('reference', *models.VARIANTS),
        NAMES=models.NAMES, PARAMETERS=models.PARAMETERS, FEATURE_INPUTS=models.FEATURE_INPUTS,
        build_model=models.build_model, FAMILY=FAMILY, verify_completion=verify_completion)
    old = {k: getattr(core, k) for k in replacements}
    try:
        for k, v in replacements.items(): setattr(core, k, v)
        yield
    finally:
        for k, v in old.items(): setattr(core, k, v)


def verify_completion(run, fold, variant, labels):
    done = verify_saved_completion(run, fold, variant, labels)
    state = torch.load(run / 'best.pt', map_location='cpu', weights_only=True)
    values = state['model_state_dict']['backend.prototypes']
    if hashlib.sha256(values.numpy().tobytes()).hexdigest() != PROTOTYPE_SHA256:
        raise ValueError('Original fixed prototypes changed')
    return done


def prototypes(provenance):
    for name, digest in provenance['prototype_source_sha256'].items():
        if core.checkpoint_digest(PROTOTYPE_SOURCE / name) != digest:
            raise ValueError('Fixed prototype source changed')
    config = core.read(PROTOTYPE_SOURCE / 'config.json')['model']['backend']
    if (config['concepts'] != list(CONCEPTS) or config['templates'] != list(TEMPLATES)
            or config['temperature'] != .07):
        raise ValueError('Original concepts/templates/temperature changed')
    state = torch.load(PROTOTYPE_SOURCE / 'best.pt', map_location='cpu', weights_only=True, mmap=True)
    values = state['model_state_dict']['backend.prototypes'].clone()
    if hashlib.sha256(values.numpy().tobytes()).hexdigest() != PROTOTYPE_SHA256:
        raise ValueError('Fixed text prototype buffer differs')
    return values, dict(prototype_bytes_sha256=PROTOTYPE_SHA256,
        checkpoint=str(PROTOTYPE_SOURCE / 'best.pt'),
        learned_checkpoint_parameters_used_for_fresh_training=False)


def code_hashes():
    paths = {Path(m.__file__).resolve() for m in tuple(sys.modules.values())
             if getattr(m, '__file__', None) and Path(m.__file__).is_file()
             and Path(m.__file__).resolve().is_relative_to(ROOT) and Path(m.__file__).suffix == '.py'}
    paths.update(Path(__file__).parent.glob('*.py'))
    paths.update(Path(__file__).parent / n for n in ('run.sh', 'README.md'))
    return {str(p.relative_to(ROOT)): core.checkpoint_digest(p) for p in sorted(paths)}


def prepare():
    importlib.import_module(__package__ + '.evaluate')  # Pin shared scoring/target readers too.
    if LAUNCH.exists(): raise FileExistsError('Existing preparation preserved')
    p = dict(host=socket.gethostname(), study=models.STUDY, seed=1234,
        code_sha256=code_hashes(), cache=str(core.CACHE),
        cache_config_sha256=core.checkpoint_digest(core.CACHE / 'config.json'),
        cache_completion_sha256=core.checkpoint_digest(core.CACHE / 'complete.json'),
        cache_execution_sha256=core.checkpoint_digest(core.CACHE / 'execution_accelerated.json'),
        prototype_source_sha256={n: core.checkpoint_digest(PROTOTYPE_SOURCE / n) for n in ('best.pt', 'config.json')},
        expected_fits=12, objective=models.OBJECTIVE, target_evaluation_queued=True,
        assignments=GROUPS, target_access=False)
    prototypes(p)
    LAUNCH.mkdir(parents=True, exist_ok=False)
    core.save_json(LAUNCH / 'provenance.json', p)
    print('Prepared twelve fresh embedding-classifier BCE+JS source fits', flush=True)


def wait_resources(provenance, *, additional_ram=0, workers=None):
    while True:
        core.guards(provenance)
        allowed = {v['pid'] for v in core.read(workers or LAUNCH / 'workers.json').values()}
        used, unknown = {}, []
        for line in subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,used_memory',
                '--format=csv,noheader,nounits'], text=True).splitlines():
            pid, memory = line.split(','); pid = int(pid)
            if pid not in allowed: unknown.append(pid)
            else: used[pid] = float(memory) * 1024**2
        free = int(subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free',
            '--format=csv,noheader,nounits', '-i', '0'], text=True).strip()) * 1024**2
        reserve = sum(max(0, 2 * 1024**3 - used.get(pid, 0)) for pid in allowed) + 2 * 1024**3
        if not unknown and free >= reserve and ram_available() >= additional_ram + 12 * 1024**3:
            return
        logging.info('WAIT resources: unknown GPU jobs=%s, additional RAM %.1fGiB', unknown, additional_ram/1024**3)
        time.sleep(15)


class ObjectiveLogFilter(logging.Filter):
    def filter(self, record):
        if isinstance(record.msg, str):
            record.msg = record.msg.replace('cached encoders; BCE only', 'cached encoders; BCE + 0.10 bona-fide JS')
        return True


def worker(group):
    p = core.read(LAUNCH / 'provenance.json')
    if p['host'] != socket.gethostname(): raise ValueError('Prepare on execution host')
    worker_launch = LAUNCH / group; worker_launch.mkdir(exist_ok=False)
    core.save_json(worker_launch / 'started.json', dict(pid=os.getpid(),
        start_ticks=Path('/proc/self/stat').read_text().split()[21]))
    fixed, evidence = prototypes(p); p = {**p, 'prototypes': evidence}
    marker = core.read(core.CACHE / 'complete.json'); logger = logging.getLogger('embedding_js_' + group)
    logger.addFilter(ObjectiveLogFilter())
    completed = []
    with controls():
        for fold in GROUPS[group]:
            launch = worker_launch / fold; launch.mkdir(exist_ok=False)
            core.save_json(launch / 'queue_status.json', dict(completed_fits=0, runs=[]))
            with (LAUNCH / 'cache_loading.lock').open('a') as lock:
                core.progress(launch, phase='waiting for cache allocation lock')
                fcntl.flock(lock, fcntl.LOCK_EX)
                wait_resources(p, additional_ram=required_cache_bytes(fold, marker) + 4 * 1024**3)
                core.progress(launch, phase='verifying/loading source train/dev cache')
                bank = {(d,s): load_split(core.CACHE,d,s,marker['splits'][d+'/'+s],core.DATA,logger=logger)
                        for d in core.FOLDS[fold]['sources'] for s in ('train','dev')}
                if any(not finite_features(ds.wavlm) or not finite_features(ds.clap) for ds in bank.values()):
                    raise ValueError('Nonfinite source cache')
                core.save_json(launch / 'cache_validation.json', dict(all_canonical_ids_payload_hashes_and_finiteness_verified=True,
                    fold=fold, target_access=False, splits={d+'/'+s:len(ds.labels) for (d,s),ds in bank.items()}))
            from scripts.experiments.lacf_moe_ablations.evaluate import runtime
            wait_resources(p); runtime()
            runs = []
            for variant in models.VARIANTS:
                wait_resources(p)
                core.progress(launch, phase='actual-source GPU preflight', fold=fold, variant=variant)
                proof = launch / ('source_validation_' + variant + '.json')
                report = core.preflight(bank, fixed, fold, variant, p, 'cuda', logger)
                if report['losses']['semantic'] != 0 or report['losses']['bonafide'] < 0:
                    raise ValueError('Invalid semantic/JS loss in source preflight')
                core.save_json(proof, report)
                current = {**p, 'source_validation_record':str(proof), 'source_validation_sha256':core.checkpoint_digest(proof)}
                run = FAMILY / (variant + '_' + models.NAMES[variant]) / fold / '1234'
                core.fit(bank, fixed, run, fold, variant, current, 'cuda', logger, launch=launch)
                verify_completion(run, fold, variant, core.labels_for(bank,fold))
                runs.append(dict(fold=fold,variant=variant,completion_sha256=core.checkpoint_digest(run/'training_complete.json')))
                core.progress(launch, phase='verified source fit complete', fold=fold, variant=variant, completed_fits=len(runs))
                path=launch/'queue_status.json';temp=path.with_suffix('.tmp')
                temp.write_text(json.dumps(dict(completed_fits=len(runs),runs=runs)));temp.replace(path)
                gc.collect();torch.cuda.empty_cache()
            core.save_json(launch/'complete.json',dict(fold=fold,completed_fits=len(models.VARIANTS),runs=runs,target_access=False))
            completed.extend(runs);del bank;gc.collect();torch.cuda.empty_cache()
    core.save_json(worker_launch/'complete.json',dict(completed_fits=len(GROUPS[group])*len(models.VARIANTS),runs=completed,target_access=False))


def controller():
    p=core.read(LAUNCH/'provenance.json');core.guards(p)
    if p['host']!=socket.gethostname() or (LAUNCH/'started.json').exists():raise ValueError('Wrong host or prior attempt')
    if any((FAMILY/(v+'_'+models.NAMES[v])).exists() for v in models.VARIANTS):raise FileExistsError('Existing runs preserved')
    core.save_json(LAUNCH/'started.json',dict(pid=os.getpid(),start_ticks=Path('/proc/self/stat').read_text().split()[21]))
    children=[]
    for group in GROUPS:
        with (LAUNCH/(group+'.log')).open('x') as log:
            child=subprocess.Popen([sys.executable,'-u','-B','-m',__package__+'.train','worker','--group',group],stdout=log,stderr=subprocess.STDOUT,cwd=ROOT)
        children.append((group,child))
    core.save_json(LAUNCH/'workers.json',{g:dict(pid=c.pid) for g,c in children})
    failed=[]
    for group,child in children:
        code=child.wait();ok=code==0 and (LAUNCH/group/'complete.json').exists()
        core.save_json(LAUNCH/(group+'_exit.json'),dict(process_exit=code,verified_complete=ok,automatic_retry=False))
        if not ok:failed.append(group)
    if failed:raise RuntimeError('Failed source workers preserved: '+str(failed))
    core.guards(p);core.save_json(LAUNCH/'complete.json',dict(completed_fits=4*len(models.VARIANTS),target_access=False))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=('prepare','run','worker'))
    parser.add_argument('--group',choices=GROUPS);args=parser.parse_args()
    torch.set_num_threads(2);logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s')
    if args.mode=='prepare':prepare()
    elif args.mode=='run':controller()
    elif args.group:worker(args.group)
    else:parser.error('worker requires --group')


if __name__=='__main__':main()
