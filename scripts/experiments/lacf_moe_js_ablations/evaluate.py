"""Evaluate the 16 fixed JS-relation fits using existing native 10s target banks."""

import argparse
import gc
import hashlib
import json
import logging
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

import torch

from audio_deepfake_detection.protocol import canonical_score_labels
from scripts.experiments.lacf_moe_ablations import evaluate as shared
from scripts.experiments.lacf_moe_js_ablations import train

ROOT, FAMILY, CACHE, DATA = train.ROOT, train.FAMILY, train.core.CACHE, train.core.DATA
OUTPUT = FAMILY / 'evaluations'
LAUNCH = OUTPUT / 'launch'
FOLDS = tuple(train.core.FOLDS)
RECIPE = dict(batch_size=132, accumulation=1, optimizer='AdamW', lr=3e-4,
              weight_decay=1e-4, scheduler='constant', max_epochs=30, patience=5)


def producer_group(fold):
    return 'ssh1' if fold in train.ASSIGNMENTS['ssh1'] else 'ssh2'


def run_path(fold, variant):
    if fold not in FOLDS or variant not in train.models.VARIANTS:
        raise ValueError('Only the fixed 16 JS-relation fits are authorized')
    return FAMILY / f'{variant}_{train.models.NAMES[variant]}' / fold / '1234'


def producer_paths(fold):
    base = FAMILY / 'launch' / producer_group(fold)
    return [base / n for n in ('provenance.json', 'complete.json', 'exit.json', f'{fold}_exit.json')] + [
        base / fold / 'complete.json']


def verify_producer(fold, variant, run):
    paths = producer_paths(fold)
    group, group_done, exit_record, fold_exit, published = map(shared.read, paths)
    if (fold not in group['folds'] or group_done['completed_fits'] != 8
            or exit_record.get('process_exit') != 0 or exit_record.get('logger_exit') != 0
            or exit_record.get('verified_complete') is not True
            or fold_exit.get('process_exit') != 0 or fold_exit.get('verified_complete') is not True
            or published.get('fold') != fold or published.get('completed_fits') != 4
            or group_done.get('target_access') is not False or published.get('target_access') is not False):
        raise ValueError('Successful original source-training producer required')
    matches = [x for x in published['runs'] if x['variant'] == variant and x['fold'] == fold]
    if len(matches) != 1 or matches[0]['completion_sha256'] != shared.checkpoint_digest(run / 'training_complete.json'):
        raise ValueError('Worker-published selected source fit changed')


def verify_fit(fold, variant):
    run = run_path(fold, variant)
    verify_producer(fold, variant, run)
    labels = {d: canonical_score_labels(d, 'dev', DATA) for d in train.core.FOLDS[fold]['sources']}
    done = train.verify_completion(run, fold, variant, labels)
    config = shared.read(run / 'config.json')
    if (config['fold'] != fold or config['seed'] != 1234
            or config['excluded_target'] != train.core.FOLDS[fold]['target']
            or any(config.get(k) != v for k, v in RECIPE.items())
            or config['precision'] != 'BF16 mixed; sensitive FP32; reference BF16-rounded logits'):
        raise ValueError('Frozen training recipe/fold differs')
    train.core.guards(config['provenance'])
    train.core.validate_preflight(config['provenance'], fold, variant, 'cuda')
    if (Path(config['provenance']['cache']).resolve() != CACHE.resolve()
            or config['provenance']['cache_completion_sha256'] != shared.checkpoint_digest(CACHE / 'complete.json')):
        raise ValueError('Original source cache differs')
    state = torch.load(run / 'best.pt', map_location='cpu', weights_only=True)
    prototypes = state['model_state_dict']['backend.prototypes']
    if hashlib.sha256(prototypes.numpy().tobytes()).hexdigest() != config['provenance']['prototypes']['prototype_bytes_sha256']:
        raise ValueError('Original fixed prototypes changed')
    model = train.models.build_model(variant, prototypes).eval()
    model.load_state_dict(state['model_state_dict'], strict=True)
    if json.loads(json.dumps(model.configuration())) != config['model']:
        raise ValueError('Selected architecture or JS objective changed')
    return run, config, done, model.requires_grad_(False)


def guards(provenance):
    shared.check_guards(provenance)
    for rel, digest in provenance['input_sha256'].items():
        if shared.checkpoint_digest(ROOT / rel) != digest:
            raise ValueError('Bound completed training/cache input changed: ' + rel)


def prepare():
    if LAUNCH.exists():
        raise FileExistsError('Existing evaluation preparation preserved')
    inputs, completions, checkpoints = {}, {}, {}
    for fold in FOLDS:
        for variant in train.models.VARIANTS:
            run = run_path(fold, variant)
            verify_producer(fold, variant, run)
            key = variant + '/' + fold
            completions[key] = shared.checkpoint_digest(run / 'training_complete.json')
            checkpoints[key] = shared.checkpoint_digest(run / 'best.pt')
            files = list(run.glob('source_dev_*.csv')) + [run / n for n in (
                'best.pt', 'config.json', 'training_complete.json', 'metrics.json',
                'routing.json', 'source_calibration.json', 'score_manifest.json')]
            config = shared.read(run / 'config.json')
            files.append(Path(config['provenance']['source_validation_record']))
            for path in files + producer_paths(fold):
                inputs[str(path.relative_to(ROOT))] = shared.checkpoint_digest(path)
    for name in ('config.json', 'complete.json', 'execution_accelerated.json'):
        inputs[str((CACHE / name).relative_to(ROOT))] = shared.checkpoint_digest(CACHE / name)
    code = train.source_code_hashes()
    for name in ('EVALUATION.md', 'evaluate_run.sh'):
        path = Path(__file__).parent / name
        code[str(path.relative_to(ROOT))] = shared.checkpoint_digest(path)
    provenance = dict(host=socket.gethostname(), seed=1234, study=train.models.STUDY,
        code_sha256=code, input_sha256=inputs, checkpoint_sha256=checkpoints,
        training_completion_sha256=completions,
        producer_completion_sha256={f: shared.checkpoint_digest(shared.PRODUCERS / f / '1234/evaluation_complete.json') for f in FOLDS},
        expected_evaluations=16, encoder_execution=False, target_tuning=False)
    LAUNCH.mkdir(parents=True, exist_ok=False)
    shared.save_json(LAUNCH / 'provenance.json', provenance)
    print('Prepared 16 fixed target evaluations on ' + provenance['host'], flush=True)


def wait_resources(provenance, phase, additional_ram=0):
    while True:
        shared.check_guards(provenance)
        available = train.ram_available()
        free = int(subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free',
            '--format=csv,noheader,nounits', '-i', '0'], text=True).strip()) * 1024**2
        workers = shared.read(LAUNCH / 'workers.json')
        allowed = {x['pid'] for x in workers.values()}
        used, unknown = {}, []
        for line in subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,used_memory',
                '--format=csv,noheader,nounits'], text=True).splitlines():
            pid, memory = line.split(','); pid = int(pid)
            if pid not in allowed:
                unknown.append(pid)
            else:
                used[pid] = float(memory) * 1024**2
        unused = sum(max(0, 2 * 1024**3 - used.get(pid, 0)) for pid in allowed)
        if not unknown and available >= additional_ram + 12 * 1024**3 and free >= unused + 2 * 1024**3:
            return
        logging.info('WAIT %s: RAM %.1fGiB/free GPU %.1fGiB/unknown compute %s',
                     phase, available / 1024**3, free / 1024**3, unknown)
        time.sleep(15)


def verify_result(output):
    done = shared.read(output / 'evaluation_complete.json')
    for name, field in [('best.pt', 'checkpoint_sha256'), ('metrics.json', 'metrics_sha256'),
                        ('source_validation.json', 'source_validation_sha256')]:
        if shared.checkpoint_digest(output / name) != done[field]:
            raise ValueError('Completed evaluation artifact changed: ' + name)
    for name, digest in done['score_sha256'].items():
        if shared.checkpoint_digest(output / name) != digest:
            raise ValueError('Completed evaluation CSV changed')
    if not done['source_selected_checkpoint_only'] or not done['no_target_tuning']:
        raise ValueError('Evaluation provenance differs')
    report = shared.read(output / 'metrics.json')
    if report['confidence_intervals']['resamples'] != 1000 or report['confidence_intervals']['seed'] != 2026:
        raise ValueError('Fixed conditional-bootstrap recipe changed')
    return shared.checkpoint_digest(output / 'evaluation_complete.json')


def evaluate_one(fold, variant, provenance, logger, retained):
    run = run_path(fold, variant)
    output = OUTPUT / run.relative_to(FAMILY)
    if output.exists():
        raise FileExistsError('Existing target attempt preserved; no retry or overwrite')
    guards(provenance)
    run, config, done, model = verify_fit(fold, variant)
    wait_resources(provenance, 'before source GPU validation')
    shared.runtime()
    model.to('cuda')
    validation = shared.source_reload(model, run, config, fold, variant, 'cuda', logger, retained)
    if not validation.get('passed') or not validation.get('full_source_score_bit_exact'):
        raise ValueError('Fresh ALL-source GPU parity required; target held')
    guards(provenance)
    validation.update(checkpoint_sha256=done['best_checkpoint_sha256'],
        training_completion_sha256=shared.checkpoint_digest(run / 'training_complete.json'))
    shared.save_json(LAUNCH / fold / f'source_validation_{variant}.json', validation)
    shared.finish_evaluation(model, run, output, fold, 'LACF-MoE JS ' + variant,
        train.models.STUDY, config, done, validation, provenance, 'cuda', logger,
        inputs='concat', batch_size=132, bootstrap_resamples=1000)
    guards(provenance)
    return verify_result(output)


def worker(fold):
    import fcntl
    launch = LAUNCH / fold
    launch.mkdir(exist_ok=False)
    provenance = shared.read(LAUNCH / 'provenance.json')
    if provenance['host'] != socket.gethostname():
        raise ValueError('Prepare on the actual evaluation host')
    shared.save_json(launch / 'started.json', dict(pid=os.getpid(),
        start_ticks=Path('/proc/self/stat').read_text().split()[21], target_access=False))
    guards(provenance)
    logger = logging.getLogger('js_eval_' + fold)
    retained = {}
    manifest = shared.read(CACHE / 'complete.json')
    need = sum(manifest['splits'][d + '/dev']['unique_rows'] * (13 * 768 + 512) * 4
               for d in train.core.FOLDS[fold]['sources']) + 4 * 1024**3
    with (LAUNCH / 'cache_loading.lock').open('a') as lock:
        train.core.progress(launch, phase='waiting for source-dev cache-loading lock', target_access=False)
        fcntl.flock(lock, fcntl.LOCK_EX)
        wait_resources(provenance, 'source-dev cache allocation', need)
        train.core.progress(launch, phase='verifying/loading source-dev cache', target_access=False)
        shared.source_bank(CACHE, fold, DATA, logger, retained)
    completed = []
    with train.js_controls():
        for variant in train.models.VARIANTS:
            train.core.progress(launch, phase='source verification then fixed cached target evaluation',
                                fold=fold, variant=variant, completed_evaluations=len(completed))
            digest = evaluate_one(fold, variant, provenance, logger, retained)
            completed.append(dict(fold=fold, variant=variant, completion_sha256=digest))
            shared.replace_json(launch / 'queue_status.json', dict(runs=completed, completed_evaluations=len(completed)))
            gc.collect(); torch.cuda.empty_cache()
    shared.save_json(launch / 'complete.json', dict(fold=fold, runs=completed, completed_evaluations=4))
    train.core.progress(launch, phase='all four target evaluations verified complete', completed_evaluations=4)


def controller():
    provenance = shared.read(LAUNCH / 'provenance.json')
    if provenance['host'] != socket.gethostname() or (LAUNCH / 'started.json').exists():
        raise ValueError('Wrong host or existing launch preserved')
    guards(provenance)
    if any((LAUNCH / f).exists() for f in FOLDS) or any(
            (OUTPUT / run_path(f, v).relative_to(FAMILY)).exists() for f in FOLDS for v in train.models.VARIANTS):
        raise FileExistsError('Existing evaluation attempt preserved')
    shared.save_json(LAUNCH / 'started.json', dict(pid=os.getpid(), expected_evaluations=16))
    children = []
    for fold in FOLDS:
        with (LAUNCH / (fold + '.log')).open('x') as log:
            proc = subprocess.Popen([sys.executable, '-u', '-B', '-m', __package__ + '.evaluate',
                'worker', '--fold', fold], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        children.append((fold, proc))
    shared.save_json(LAUNCH / 'workers.json', {f: dict(pid=p.pid) for f, p in children})
    failed = []
    for fold, proc in children:
        code = proc.wait()
        verified = code == 0 and (LAUNCH / fold / 'complete.json').exists()
        shared.save_json(LAUNCH / (fold + '_exit.json'), dict(process_exit=code,
            verified_complete=verified, automatic_retry=False))
        if not verified:
            failed.append(fold)
    if failed:
        raise RuntimeError('Failed folds preserved without retry: ' + ', '.join(failed))
    shared.save_json(LAUNCH / 'complete.json', dict(completed_evaluations=16, source_selected_only=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('prepare', 'run', 'worker'))
    parser.add_argument('--fold', choices=FOLDS)
    args = parser.parse_args()
    torch.set_num_threads(2)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    if args.mode == 'prepare':
        prepare()
    elif args.mode == 'run':
        controller()
    elif args.fold:
        worker(args.fold)
    else:
        parser.error('worker requires --fold')


if __name__ == '__main__':
    main()
