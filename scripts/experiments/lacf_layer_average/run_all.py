"""Train F1--F4 sequentially, then evaluate fixed heads from matching caches."""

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
from scripts.experiments.lacf_layer_average import train as trainer
from scripts.feature_cache import evaluate_4s as matched
from scripts.feature_cache.cache_4s import save_json

ROOT = trainer.core.ROOT
FAMILY = trainer.FAMILY
LAUNCH = FAMILY / 'launch'
TARGET_PRODUCER = matched.CACHE / 'launch'
NAME = 'lacf_layer_average_4s'


def read(path):
    return json.loads(Path(path).read_text())


def guards():
    for name, digest in read(LAUNCH / 'source_guards.json').items():
        if checkpoint_digest(ROOT / name) != digest:
            raise ValueError('Guarded source changed: ' + name)


def progress(**status):
    save_json(LAUNCH / 'progress.json', {'at_unix': time.time(), **status}, replace=True)


def wait_resources(additional_bytes):
    while True:
        guards()
        available = next(int(x.split()[1]) * 1024
                         for x in Path('/proc/meminfo').read_text().splitlines()
                         if x.startswith('MemAvailable:'))
        free = int(subprocess.check_output([
            'nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits',
        ], text=True).splitlines()[0]) * 1024**2
        if available >= additional_bytes + 12 * 1024**3 and free >= 2 * 1024**3:
            return
        progress(phase='waiting for resource headroom', additional_bytes=additional_bytes,
                 available_ram_bytes=available, free_gpu_bytes=free, target_access=False)
        time.sleep(30)


@contextmanager
def evaluation_bindings():
    keys = ['FAMILIES', 'EVALUATIONS', 'factory', 'recipe', 'guards', 'progress']
    original = {key: getattr(matched, key) for key in keys}
    with trainer.bindings():
        def factory(name, prototypes):
            if name != NAME:
                raise ValueError('Wrong layer-average evaluation family')
            return trainer.core.factory('lacf_moe', prototypes)

        def recipe(name):
            if name != NAME:
                raise ValueError('Wrong layer-average evaluation family')
            return trainer.core.recipe('lacf_moe')

        try:
            matched.FAMILIES = {NAME: FAMILY}
            matched.EVALUATIONS = {NAME: FAMILY / 'evaluations_center4s'}
            matched.factory, matched.recipe = factory, recipe
            matched.guards, matched.progress = guards, progress
            yield
        finally:
            for key, value in original.items():
                setattr(matched, key, value)


def verify_target_producer():
    status = read(TARGET_PRODUCER / 'exit.json')
    if (status.get('evaluator_exit') != 0 or status.get('logger_exit') != 0
            or status.get('verified_complete') is not True):
        raise ValueError('Target cache producer did not complete successfully')
    for name, digest in read(TARGET_PRODUCER / 'source_guards.json').items():
        if checkpoint_digest(ROOT / name) != digest:
            raise ValueError('Target producer source changed: ' + name)


def verify_training_queue():
    complete = read(LAUNCH / 'training_complete.json')
    if (complete.get('target_access') is not False or complete.get('completed_fits') != 4
            or [r['fold'] for r in complete['runs']] != list(FOLDS)):
        raise ValueError('Four source-only fits must complete before target evaluation')
    for run in complete['runs']:
        path = FAMILY / run['fold'] / '1234' / 'training_complete.json'
        if checkpoint_digest(path) != run['completion_sha256']:
            raise ValueError('Training queue completion changed')


def select_bank(bank, spec, source_done, *, training):
    splits = ('train', 'dev') if training else ('dev',)
    expected = {(domain, split) for domain in spec['sources'] for split in splits}
    for key in list(bank):
        if key not in expected:
            del bank[key]
    gc.collect()
    missing = expected - set(bank)
    needed = sum(source_done['splits'][f'{domain}/{split}']['records'] * 41984
                 for domain, split in missing)
    wait_resources(needed)
    for domain in spec['sources']:
        for split in splits:
            if (domain, split) not in bank:
                bank[domain, split] = load_source_split(
                    trainer.core.CACHE, domain, split, trainer.core.DATA,
                    logger=logging.getLogger(__name__),
                )
    if set(bank) != expected:
        raise ValueError('Excluded target partition entered current source bank')


def run_training(source_done, prototypes):
    bank = {}
    runs = []
    provenance = {
        'cache': str(trainer.core.CACHE),
        'config_sha256': checkpoint_digest(trainer.core.CACHE / 'config.json'),
        'completion_sha256': checkpoint_digest(trainer.core.CACHE / 'complete.json'),
    }
    for fold, spec in FOLDS.items():
        progress(phase='loading source training features', fold=fold,
                 completed_fits=len(runs), target_access=False)
        select_bank(bank, spec, source_done, training=True)
        guards()
        progress(phase='source GPU preflight then fresh training', fold=fold,
                 completed_fits=len(runs), target_access=False)
        logging.info('START TRAIN %s; cached4s, batch132, 661492 trainables', fold)
        with trainer.bindings():
            done = trainer.core.fit(bank, prototypes, 'lacf_moe', fold, 1234,
                                    FAMILY / fold / '1234', provenance, 'cuda')
        if (done.get('target_access') is not False or not done.get('full_source_scores_bit_exact')
                or not done.get('selected_checkpoint_reloaded_and_source_verified')):
            raise ValueError('Source fit did not pass selected checkpoint verification')
        guards()
        runs.append({'fold': fold, 'best_epoch': done['best_epoch'], 'final_epoch': done['final_epoch'],
                     'source_macro_eer': done['best_macro_source_dev_eer'],
                     'completion_sha256': checkpoint_digest(FAMILY / fold / '1234/training_complete.json')})
        save_json(LAUNCH / 'training_status.json', {'completed_fits': len(runs), 'runs': runs}, replace=True)
        gc.collect()
        torch.cuda.empty_cache()
    save_json(LAUNCH / 'training_complete.json', {'completed_fits': 4, 'runs': runs, 'target_access': False})
    del bank
    gc.collect()


def run_evaluation(source_done):
    verify_training_queue()
    verify_target_producer()
    bank = {}
    finished = []
    for fold, spec in FOLDS.items():
        guards()
        verify_training_queue()
        progress(phase='loading source-dev features for evaluation', fold=fold,
                 completed_cases=len(finished), target_access=False)
        select_bank(bank, spec, source_done, training=False)
        with evaluation_bindings():
            model, config, done = matched.verify_training(NAME, fold)
            model = model.cuda()
            validation = matched.verify_source_head(model, FAMILY / fold / '1234',
                                                    fold, config, bank, 'cuda')
            save_json(LAUNCH / f'source_validation_{fold}.json', validation)
            directory = matched.CACHE / spec['target'] / spec['target_split']
            progress(phase='scoring existing centered4s target features', fold=fold,
                     completed_cases=len(finished), target_access=True, encoder_execution=False)
            matched.evaluate_case(NAME, fold, (model, config, done, validation), directory)
        output = FAMILY / 'evaluations_center4s' / fold / '1234'
        finished.append({'fold': fold, 'metrics_sha256': checkpoint_digest(output / 'metrics.json'),
                         'completion_sha256': checkpoint_digest(output / 'evaluation_complete.json')})
        save_json(LAUNCH / 'evaluation_status.json', {'completed_cases': len(finished), 'runs': finished}, replace=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    save_json(LAUNCH / 'complete.json', {'completed_cases': 4, 'runs': finished, 'encoder_execution': False})
    progress(phase='all four training and evaluation cases complete', completed_cases=4, target_access=True)


def main():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    guards()
    if (LAUNCH / 'started.json').exists():
        raise FileExistsError('Prior queue preserved; no automatic retry or resume')
    for fold in FOLDS:
        if (FAMILY / fold / '1234').exists() or (FAMILY / 'evaluations_center4s' / fold / '1234').exists():
            raise FileExistsError('Prior experiment outputs preserved')
    verify_target_producer()
    _, source_done = verify_cache_header(trainer.core.CACHE)
    wait_resources(0)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('CUDA BF16 required')
    torch.set_num_threads(2)
    torch.backends.nnpack.set_flags(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.cuda.set_per_process_memory_fraction(1024**3 / torch.cuda.get_device_properties(0).total_memory)
    save_json(LAUNCH / 'started.json', {'pid': os.getpid(), 'at_unix': time.time(),
                                      'target_access': False, 'seed': 1234, 'encoder_execution': False})
    prototypes = torch.from_numpy(np.load(trainer.core.CACHE / 'prototypes.npy', allow_pickle=False))
    run_training(source_done, prototypes)
    run_evaluation(source_done)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        if LAUNCH.is_dir():
            progress(phase='FAILED; preserve artifacts and stop without retry', target_access='see prior progress')
        logging.exception('LACF layer-average queue stopped')
        raise
