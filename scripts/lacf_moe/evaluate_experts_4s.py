"""Evaluate fixed two/four-expert4s heads using completed shared target features."""
from contextlib import contextmanager
import gc
import json
import logging
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

from audio_deepfake_detection.features.frozen_4s import load_source_split, verify_cache_header
from audio_deepfake_detection.protocol import FOLDS, checkpoint_digest
from scripts.feature_cache import evaluate_4s as matched
from scripts.feature_cache.cache_4s import save_json
from scripts.lacf_moe import train_experts_4s as trainer

ROOT = Path(__file__).resolve().parents[2]
FAMILY = ROOT/'outputs/lacf_moe/4s'
PRODUCER = FAMILY/'expert_counts_launch'
TARGET_PRODUCER = ROOT/'outputs/frozen_features/4s_targets/launch'
LAUNCH = FAMILY/'expert_counts_evaluation_launch'


def read(path):
    return json.loads(Path(path).read_text())


def guards():
    for name, digest in read(LAUNCH/'source_guards.json').items():
        if checkpoint_digest(ROOT/name) != digest:
            raise ValueError('Guarded source changed: '+name)


def progress(**status):
    save_json(LAUNCH/'progress.json', {'at_unix': time.time(), **status}, replace=True)


@contextmanager
def bindings(count):
    """Reuse the matched evaluator with isolated, restored model/family bindings."""
    if count not in trainer.MODELS:
        raise ValueError('Only two/four expert heads authorized')
    name = f'lacf_moe_{count}experts_4s'
    family = FAMILY/trainer.NAMES[count]
    keys = ['FAMILIES', 'EVALUATIONS', 'factory', 'recipe', 'guards', 'progress']
    previous = {key: getattr(matched, key) for key in keys}
    with trainer.bindings(count):
        def factory(key, prototypes):
            if key != name:
                raise ValueError('Wrong evaluation family')
            return trainer.core.factory('lacf_moe', prototypes)
        def recipe(key):
            if key != name:
                raise ValueError('Wrong evaluation family')
            return trainer.core.recipe('lacf_moe')
        try:
            matched.FAMILIES = {name: family}
            matched.EVALUATIONS = {name: family/'evaluations_center4s'}
            matched.factory, matched.recipe = factory, recipe
            matched.guards, matched.progress = guards, progress
            yield name
        finally:
            for key, value in previous.items():
                setattr(matched, key, value)


def verify_producers():
    for directory, field in [(PRODUCER, 'trainer_exit'), (TARGET_PRODUCER, 'evaluator_exit')]:
        status = read(directory/'exit.json')
        if status.get(field) != 0 or status.get('logger_exit') != 0 or status.get('verified_complete') is not True:
            raise ValueError('Unsuccessful producer: '+str(directory))
        for name, digest in read(directory/'source_guards.json').items():
            if checkpoint_digest(ROOT/name) != digest:
                raise ValueError('Producer source changed: '+name)
    done = read(PRODUCER/'complete.json')
    expected = {(f, c) for f in FOLDS for c in trainer.MODELS}
    observed = [(r['fold'], r['expert_count']) for r in done['runs']]
    if done.get('completed_fits') != 8 or len(observed) != 8 or set(observed) != expected or done.get('target_access') is not False:
        raise ValueError('Wrong completed source study')
    for run in done['runs']:
        directory = FAMILY/trainer.NAMES[run['expert_count']]/run['fold']/'1234'
        if Path(run['output']) != directory or checkpoint_digest(directory/'training_complete.json') != run['completion_sha256']:
            raise ValueError('Training completion changed')
    return done


def wait_resources(additional_bytes):
    while True:
        guards()
        available = next(int(x.split()[1])*1024 for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:'))
        free = int(subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True).splitlines()[0])*1024**2
        if available >= additional_bytes+12*1024**3 and free >= 2*1024**3:
            return
        progress(phase='waiting for RAM/GPU headroom', target_access=False,
                 available_ram_bytes=available, additional_bytes=additional_bytes, free_gpu_bytes=free)
        time.sleep(30)


def main():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    guards()
    if (LAUNCH/'started.json').exists():
        raise FileExistsError('Prior evaluation launch preserved; no automatic retry')
    verify_producers()
    for fold in FOLDS:
        for count in trainer.MODELS:
            if (FAMILY/trainer.NAMES[count]/'evaluations_center4s'/fold/'1234').exists():
                raise FileExistsError('Prior evaluation preserved')
    _, source_done = verify_cache_header(matched.SOURCE)
    save_json(LAUNCH/'started.json', {'pid': os.getpid(), 'at_unix': time.time(), 'target_access': False,
                                    'encoder_execution': False, 'seed': 1234, 'cases': 8})
    bank = {}; finished = []; device_ready = False
    for fold, spec in FOLDS.items():
        expected = {(d, 'dev') for d in spec['sources']}
        for key in list(bank):
            if key not in expected:
                del bank[key]
        gc.collect()
        needed = sum(source_done['splits'][f'{d}/{s}']['records']*41984 for d, s in expected-set(bank))
        progress(phase='loading current fold source-dev cache', fold=fold, target_access=False, completed_cases=len(finished))
        wait_resources(needed)
        if not device_ready:
            torch.set_num_threads(2); torch.manual_seed(1234); np.random.seed(1234)
            torch.backends.nnpack.set_flags(False)
            torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
            torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
            if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
                raise RuntimeError('CUDA BF16 required')
            torch.cuda.set_per_process_memory_fraction(1024**3/torch.cuda.get_device_properties(0).total_memory)
            device_ready = True
        for domain in spec['sources']:
            if (domain, 'dev') not in bank:
                bank[domain, 'dev'] = load_source_split(matched.SOURCE, domain, 'dev', matched.DATA, logger=logging.getLogger(__name__))
        if set(bank) != expected:
            raise ValueError('Excluded target entered source bank')
        for count in trainer.MODELS:
            guards(); verify_producers(); wait_resources(0)
            run = FAMILY/trainer.NAMES[count]/fold/'1234'
            progress(phase='fresh full-source checkpoint parity', fold=fold, expert_count=count,
                     completed_cases=len(finished), target_access=False)
            with bindings(count) as name:
                model, config, done = matched.verify_training(name, fold)
                model = model.cuda()
                validation = matched.verify_source_head(model, run, fold, config, bank, 'cuda')
                save_json(LAUNCH/f'source_validation_{count}_{fold}.json', validation)
                guards()
                directory = matched.CACHE/spec['target']/spec['target_split']
                progress(phase='scoring existing centered4s target features', fold=fold, expert_count=count,
                         completed_cases=len(finished), target_access=True, encoder_execution=False)
                logging.info('START %s %dexperts; verified source parity, cached target only', fold, count)
                matched.evaluate_case(name, fold, (model, config, done, validation), directory)
            output = run.parent.parent/'evaluations_center4s'/fold/'1234'
            finished.append({'fold': fold, 'expert_count': count, 'output': str(output),
                             'completion_sha256': checkpoint_digest(output/'evaluation_complete.json'),
                             'metrics_sha256': checkpoint_digest(output/'metrics.json')})
            save_json(LAUNCH/'status.json', {'completed_cases': len(finished), 'runs': finished}, replace=True)
            del model; gc.collect(); torch.cuda.empty_cache()
    guards()
    save_json(LAUNCH/'complete.json', {'completed_cases': 8, 'runs': finished, 'encoder_execution': False})
    progress(phase='all eight cached centered4s evaluations verified complete', completed_cases=8, target_access=True)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        if LAUNCH.is_dir():
            progress(phase='FAILED; preserve outputs; no automatic retry', target_access='see prior progress')
        logging.exception('Expert-count evaluation stopped')
        raise
