"""Wait for LACF, build source-dev features, then schedule resource-safe folds."""

import os
from pathlib import Path
import subprocess
import sys
import time

from audio_deepfake_detection.protocol import FOLDS, checkpoint_digest
from scripts.wavlm_frozen_base import common as c


def progress(**status):
    c.save_json(c.LAUNCH / 'progress.json', {'at_unix': time.time(), 'target_access': False, **status}, replace=True)


def wait_dependency():
    while not (c.DEPENDENCY / 'exit.json').exists():
        c.guards()
        pid = c.read(c.DEPENDENCY / 'started.json')['pid']
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            raise RuntimeError('LACF dependency disappeared without successful completion')
        progress(phase='waiting for layer-average LACF training and evaluation', dependency_pid=pid)
        time.sleep(30)
    c.verify_dependency()


def resources():
    free = int(subprocess.check_output([
        'nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits',
    ], text=True).splitlines()[0]) / 1024
    processes = {}
    for row in subprocess.check_output([
        'nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits',
    ], text=True).splitlines():
        pid, size = row.split(',')
        processes[int(pid)] = float(size)/1024
    available = next(int(x.split()[1])*1024 for x in Path('/proc/meminfo').read_text().splitlines()
                     if x.startswith('MemAvailable:')) / 1024**3
    return free, available, processes


def can_start(free, ram, actual, running, budget):
    reserved = sum(max(0, budget+.7-actual.get(p.pid, 0)) for p in running.values())
    return free-reserved >= budget+1.7 and ram >= 12+14*(len(running)+1)


def main():
    c.guards()
    if (c.LAUNCH / 'started.json').exists():
        raise FileExistsError('Prior queue preserved; no automatic retry')
    if c.CACHE.exists() or any((c.FAMILY/fold/'1234').exists() for fold in FOLDS):
        raise FileExistsError('Prior cache/run preserved; explicit review needed for reuse')
    c.save_json(c.LAUNCH / 'started.json', {'pid': os.getpid(), 'at_unix': time.time(), 'target_access': False})
    wait_dependency()
    while True:
        c.guards()
        free, ram, _ = resources()
        if free >= 16 and ram >= 20:
            break
        progress(phase='waiting for full-source GPU validation/cache extraction headroom',
                 free_gpu_gib=free, available_ram_gib=ram, required_free_gpu_gib=16)
        time.sleep(30)
    with (c.LAUNCH / 'cache_console.log').open('x') as log:
        progress(phase='source GPU validation then full-recording source-dev cache extraction')
        result = subprocess.run([sys.executable, '-u', '-m', 'scripts.wavlm_frozen_base.cache_dev'],
                                stdout=log, stderr=subprocess.STDOUT, cwd=c.ROOT)
    if result.returncode != 0:
        raise RuntimeError('Source GPU validation/cache producer failed; no training started')
    c.save_json(c.LAUNCH / 'source_cache_complete.json', {
        'producer_exit': 0, 'completion_sha256': checkpoint_digest(c.CACHE / 'complete.json'),
        'target_access': False,
    })
    proof = c.read(c.LAUNCH / 'source_validation.json')
    budget = proof['train_worker_budget_gib']
    pending, running, logs, finished = list(FOLDS), {}, {}, []
    while pending or running:
        c.guards()
        for fold, process in list(running.items()):
            code = process.poll()
            if code is None:
                continue
            logs.pop(fold).close()
            if code != 0:
                # Other already-authorized fold workers remain untouched.
                raise RuntimeError('Frozen Base fold failed; no later launch: ' + fold)
            done = c.read(c.FAMILY/fold/'1234/training_complete.json')
            if (done.get('full_source_scores_bit_exact') is not True
                    or done.get('selected_checkpoint_reloaded_and_source_verified') is not True
                    or done.get('target_access') is not False):
                raise ValueError('Fold source completion failed: ' + fold)
            directory = c.FAMILY/fold/'1234'
            for filename, digest in {
                'best.pt': done['best_checkpoint_sha256'], 'config.json': done['config_sha256'],
                'source_calibration.json': done['source_calibration_sha256'], **done['source_scores_sha256'],
            }.items():
                if checkpoint_digest(directory/filename) != digest:
                    raise ValueError('Completed fold artifact changed: ' + fold+'/'+filename)
            finished.append({'fold': fold, 'best_epoch': done['best_epoch'],
                             'source_macro_eer': done['best_macro_source_dev_eer'],
                             'completion_sha256': checkpoint_digest(c.FAMILY/fold/'1234/training_complete.json')})
            del running[fold]
        free, ram, actual = resources()
        if pending and can_start(free, ram, actual, running, budget):
            fold = pending.pop(0)
            log = (c.LAUNCH / f'{fold}_console.log').open('x')
            process = subprocess.Popen([sys.executable, '-u', '-m', 'scripts.wavlm_frozen_base.train', '--fold', fold],
                                       cwd=c.ROOT, stdout=log, stderr=subprocess.STDOUT)
            running[fold], logs[fold] = process, log
        progress(phase='training resource-safe parallel frozen Base folds', pending=pending,
                 running={fold: process.pid for fold, process in running.items()},
                 completed=finished, worker_allocator_budget_gib=budget, free_gpu_gib=free)
        if pending or running:
            time.sleep(30)
    c.save_json(c.LAUNCH / 'complete.json', {'completed_fits': 4, 'runs': finished, 'target_access': False})
    progress(phase='all four frozen Base source fits verified complete', completed=finished)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        if c.LAUNCH.is_dir():
            progress(phase='FAILED; preserve outputs; no automatic retry')
        raise
