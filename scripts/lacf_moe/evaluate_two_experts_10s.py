"""Evaluate fixed two-expert LACF-MoE heads on existing native 10s features."""

import argparse
import gc
import hashlib
import itertools
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
import torch

from audio_deepfake_detection.lacf.probes import load_split
from audio_deepfake_detection.metrics import calibrate_source_scores, read_score_csv, write_score_csv
from audio_deepfake_detection.protocol import (
    FOLDS, canonical_score_labels, checkpoint_digest, load_score_manifest,
    save_score_manifest, verify_completed_run,
)
from scripts.evaluate_scores import evaluate_run
from scripts.lacf_moe import train_two_experts_10s as trainer
from scripts.experiments.lacf_moe_ablations import evaluate as shared
from scripts.feature_cache.evaluate_4s import score_arrays
from scripts.feature_cache.cache_4s import save_json

ROOT, CACHE, DATA = trainer.ROOT, trainer.CACHE, trainer.core.DATA
FAMILY = trainer.FAMILY
OUTPUT = FAMILY / 'evaluations'
LAUNCH = OUTPUT / 'launch'
_last_guard_check = 0.0


def read(path):
    return json.loads(Path(path).read_text())


def normalized(value):
    return json.loads(json.dumps(value))


def guards(*, force=True):
    global _last_guard_check
    if not force and time.monotonic() - _last_guard_check < 30:
        return
    for name, digest in read(LAUNCH / 'source_guards.json').items():
        if checkpoint_digest(ROOT / name) != digest:
            raise ValueError('Evaluation source/artifact changed: ' + name)
    _last_guard_check = time.monotonic()


def progress(**status):
    save_json(LAUNCH / 'progress.json', {'at_unix': time.time(), **status}, replace=True)


def verify_producer():
    status = read(trainer.LAUNCH / 'exit.json')
    done = read(trainer.LAUNCH / 'complete.json')
    if (status.get('trainer_exit') != 0 or status.get('logger_exit') != 0
            or status.get('verified_complete') is not True or done.get('completed_fits') != 4
            or done.get('target_access') is not False
            or [r['fold'] for r in done['runs']] != list(FOLDS)):
        raise ValueError('Successful complete four-fold training producer required')
    trainer.guards()
    for run in done['runs']:
        if checkpoint_digest(FAMILY / run['fold'] / '1234/training_complete.json') != run['completion_sha256']:
            raise ValueError('Producer-selected completion changed')
    return done


def verify_training(fold):
    run = FAMILY / fold / '1234'
    done, digest = verify_completed_run(run, fold, 1234)
    config = read(run / 'config.json')
    if (done.get('target_access') is not False or not done.get('full_source_scores_bit_exact')
            or not done.get('selected_checkpoint_reloaded_and_source_verified')
            or done['best_checkpoint_sha256'] != digest or config.get('fold') != fold
            or config.get('seed') != 1234 or config.get('sources') != list(FOLDS[fold]['sources'])
            or config.get('excluded_target') != FOLDS[fold]['target']):
        raise ValueError('Wrong selected source checkpoint or fold identity')
    with trainer.bindings():
        for key, value in trainer.core.recipe('lacf_moe').items():
            if config.get(key) != normalized(value):
                raise ValueError('Training recipe/source code changed: ' + key)
    for filename, key in [('config.json', 'config_sha256'),
                          ('source_calibration.json', 'source_calibration_sha256')]:
        if checkpoint_digest(run / filename) != done[key]:
            raise ValueError('Training artifact changed: ' + filename)
    provenance = config['cache_provenance']
    if (done['cache_provenance'] != provenance or Path(provenance['cache']) != CACHE
            or provenance['config_sha256'] != checkpoint_digest(CACHE / 'config.json')
            or provenance['completion_sha256'] != checkpoint_digest(CACHE / 'complete.json')
            or provenance['accelerated_execution_sha256'] != checkpoint_digest(CACHE / 'execution_accelerated.json')):
        raise ValueError('Wrong frozen 10-second source bank')
    expected = {f'source_dev_{d}.csv' for d in FOLDS[fold]['sources']}
    if set(done['source_scores_sha256']) != expected:
        raise ValueError('Incomplete source export set')
    source = {}
    for domain in FOLDS[fold]['sources']:
        filename = f'source_dev_{domain}.csv'
        if checkpoint_digest(run / filename) != done['source_scores_sha256'][filename]:
            raise ValueError('Source score changed')
        source[domain] = read_score_csv(run / filename, domain,
                                      expected_labels=canonical_score_labels(domain, 'dev', DATA))
    calibration = calibrate_source_scores(source)
    if (calibration != read(run / 'source_calibration.json')
            or abs(calibration['source_dev']['macro_eer'] - done['best_macro_source_dev_eer']) > 1e-12):
        raise ValueError('Frozen source calibration changed')
    state = torch.load(run / 'best.pt', map_location='cpu', weights_only=True)
    if (normalized(state['config']) != config or state['epoch'] != done['best_epoch']
            or state['fold'] != fold or state['seed'] != 1234
            or state['source_dev'] != read(run / 'source_metrics.json')
            or state['source_dev']['macro_eer'] != done['best_macro_source_dev_eer']):
        raise ValueError('Selected checkpoint metadata changed')
    prototypes = state['model_state_dict']['backend.prototypes']
    if hashlib.sha256(prototypes.numpy().tobytes()).hexdigest() != provenance['prototypes']['prototype_bytes_sha256']:
        raise ValueError('Original concept prototypes changed')
    model = trainer.TwoExpertDetector(prototypes).eval()
    if normalized(model.configuration()) != config['model']:
        raise ValueError('Two-expert architecture changed')
    model.load_state_dict(state['model_state_dict'], strict=True)
    return model.requires_grad_(False), config, done


def source_reload(model, run, fold, config, bank, device):
    with trainer.bindings():
        scores, metrics = trainer.core.score_sources(model, bank, fold, config, device, 1234)
    if metrics != read(run / 'source_metrics.json'):
        raise ValueError('Fresh full source metrics differ; target remains unopened')
    checks = []
    for domain in FOLDS[fold]['sources']:
        ds = bank[domain, 'dev']
        _, expected = read_score_csv(run / f'source_dev_{domain}.csv', domain,
                                    expected_labels=dict(zip(ds.ids, ds.labels.tolist())))
        order = sorted(range(len(ds.ids)), key=ds.ids.__getitem__)
        if not np.array_equal(scores[domain].numpy()[order], expected):
            raise ValueError('Fresh full source scores differ; target remains unopened')
        checks.append({'domain': domain, 'records': len(expected), 'score_bit_exact': True})
    return {'passed': True, 'full_source_score_bit_exact': True, 'checks': checks,
            'target_access': False, 'encoders_loaded_or_executed': False,
            'checkpoint_sha256': checkpoint_digest(run / 'best.pt'),
            'calibration': 'unchanged selected-model source calibration'}


def wait_resources(additional_bytes):
    while True:
        guards()
        actual = {}
        reserved = 0
        for row in subprocess.check_output([
            'nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits',
        ], text=True).splitlines():
            pid, used = row.split(',')
            pid = int(pid)
            used = float(used) / 1024
            actual[pid] = used
            proc = Path(f'/proc/{pid}/cmdline')
            if proc.exists():
                args = proc.read_bytes().split(b'\0')
                if (b'scripts.wavlm_frozen_base.evaluate' in args
                        or b'scripts.wavlm_frozen_base.evaluate_scores_only' in args):
                    reserved += max(0, 14.7 - used)
                if any(b'outputs/nsf_pinn_frozen_v1/' in arg and arg.endswith(b'/launch/run.py') for arg in args):
                    reserved += max(0, 7.0 - used)
                if b'scripts.nsf_pinn.evaluate' in args:
                    reserved += max(0, 4.0 - used)
        state = read(ROOT / 'outputs/wavlm_wa_frozen_base/launch/progress.json')
        if not (ROOT / 'outputs/wavlm_wa_frozen_base/launch/complete.json').exists():
            peak = state.get('worker_allocator_budget_gib', 9) + .7
            reserved += sum(max(0, peak - actual.get(int(pid), 0)) for pid in state.get('running', {}).values())
            reserved += peak * len(state.get('pending', []))
        free = float(subprocess.check_output([
            'nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits',
        ], text=True).splitlines()[0]) / 1024
        ram = next(int(x.split()[1]) * 1024 for x in Path('/proc/meminfo').read_text().splitlines()
                   if x.startswith('MemAvailable:'))
        if free >= 2 + reserved and ram >= additional_bytes + 12 * 1024**3:
            return
        progress(phase='waiting for resource headroom', free_gpu_gib=free,
                 required_free_gpu_gib=2 + reserved, available_ram_bytes=ram,
                 additional_bytes=additional_bytes, target_access=False)
        time.sleep(30)


def evaluate_fold(fold, bank, provenance, *, device='cuda', bootstrap_resamples=1000):
    run = FAMILY / fold / '1234'
    output = OUTPUT / fold / '1234'
    if output.exists():
        raise FileExistsError('Preserve previous evaluation; no overwrite/retry')
    model, config, done = verify_training(fold)
    model = model.to(device)
    validation = source_reload(model, run, fold, config, bank, device)
    guards()
    producer, features = shared.verify_producer(fold, provenance)
    output.mkdir(parents=True, exist_ok=False)
    for filename in ['best.pt', 'config.json', 'training_complete.json',
                     'source_calibration.json', 'source_metrics.json']:
        shutil.copy2(run / filename, output / filename)
    validation.update(script_sha256=checkpoint_digest(Path(__file__)), scorer_sha256=provenance['code_sha256'])
    save_json(output / 'source_validation.json', validation)
    inference = {'input': 'centered common interval up to10s; native-unpadded WavLM; CLAP repeatpad',
                 'head_batch': 132, 'precision': config['precision'], 'score': 'scalar spoof logit',
                 'encoder_execution': False, 'feature_inputs': 'concat'}
    save_json(output / 'evaluation_config.json', {'fold': fold, 'seed': 1234,
              'model_name': 'LACF-MoE (2 experts; 10s)', 'training_run': str(run),
              'training_completion_sha256': checkpoint_digest(run / 'training_complete.json'),
              'inference': inference, 'target_feature_producer': str(producer),
              'target_features': str(features), 'provenance': provenance, 'target_tuning': False,
              'exploratory_after_prior_target_exposure': True,
              'bootstrap_resamples': bootstrap_resamples, 'bootstrap_seed': 2026})
    manifest = load_score_manifest(output, fold, 1234, done['best_checkpoint_sha256'], create=True)
    for domain in FOLDS[fold]['sources']:
        filename = f'source_dev_{domain}.csv'
        shutil.copy2(run / filename, output / filename)
        manifest['score_sha256'][filename] = checkpoint_digest(output / filename)
    chunks = (shared.f1_chunks(features, CACHE, DATA) if fold == 'f1'
              else shared.fold_chunks(producer, CACHE, fold, DATA))
    ids, values = [], []
    progress(phase='scoring existing centered10s target features', fold=fold, scored=0,
             target_access=True, encoder_execution=False)
    for identifiers, arrays in chunks:
        guards(force=False)
        ids.extend(identifiers)
        values.extend(score_arrays(model, arrays, config, device).tolist())
        if len(ids) % 10240 == 0:
            progress(phase='scoring existing centered10s target features', fold=fold,
                     scored=len(ids), target_access=True, encoder_execution=False)
            logging.info('%s TARGET %d cached recordings', fold.upper(), len(ids))
    spec = FOLDS[fold]
    expected = canonical_score_labels(spec['target'], spec['target_split'], DATA)
    if ids != list(expected) or len(values) != len(expected):
        raise ValueError('Target export incomplete or reordered')
    write_score_csv(output / 'target_scores.csv', zip(ids, itertools.repeat(spec['target']), expected.values(), values))
    read_score_csv(output / 'target_scores.csv', spec['target'], expected_labels=expected)
    manifest['score_sha256']['target_scores.csv'] = checkpoint_digest(output / 'target_scores.csv')
    manifest.update(model_family='lacf_moe_two_experts_10s', inference=inference,
                    training_metrics_copy='source_metrics.json',
                    training_completion_sha256=checkpoint_digest(run / 'training_complete.json'),
                    source_validation_sha256=checkpoint_digest(output / 'source_validation.json'),
                    target_features_sha256=checkpoint_digest(features / 'complete.json'),
                    target_features_path=str(features), scorer_sha256=provenance['code_sha256'],
                    exploratory_after_prior_target_exposure=True)
    save_score_manifest(output, manifest)
    progress(phase='metrics and 1000 conditional bootstrap intervals', fold=fold, target_access=True)
    report = evaluate_run(output, fold, seed=1234, source_data_root=DATA,
                          target_data_root=DATA, bootstrap_resamples=bootstrap_resamples)
    guards()
    if checkpoint_digest(output / 'source_calibration.json') != done['source_calibration_sha256']:
        raise ValueError('Selected calibration changed')
    save_json(output / 'evaluation_complete.json', {'fold': fold, 'seed': 1234,
              'checkpoint_sha256': done['best_checkpoint_sha256'],
              'metrics_sha256': checkpoint_digest(output / 'metrics.json'),
              'score_sha256': manifest['score_sha256'],
              'source_validation_sha256': manifest['source_validation_sha256'],
              'target_features_sha256': manifest['target_features_sha256'],
              'source_selected_checkpoint_only': True, 'no_target_tuning': True})
    logging.info('COMPLETE %s EER%.4f%% AUROC%.6f', fold.upper(), 100 * report['target']['eer'], report['target']['auroc'])
    return report


def main(argv=None):
    global LAUNCH
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fold', choices=tuple(FOLDS), required=True)
    args = parser.parse_args(argv)
    folds = {args.fold: FOLDS[args.fold]}
    LAUNCH = OUTPUT / args.fold / 'launch'
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    guards()
    if (LAUNCH / 'started.json').exists() or any((OUTPUT / f / '1234').exists() for f in folds):
        raise FileExistsError('Prior evaluation preserved; no retry/resume/overwrite')
    verify_producer()
    source_manifest = trainer.verify_cache()
    provenance = read(LAUNCH / 'provenance.json')
    save_json(LAUNCH / 'started.json', {'pid': os.getpid(), 'at_unix': time.time(),
                                      'target_access': False, 'encoder_execution': False})
    wait_resources(0)
    torch.set_num_threads(2)
    torch.backends.nnpack.set_flags(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('CUDA BF16 required')
    torch.cuda.set_per_process_memory_fraction(1024**3 / torch.cuda.get_device_properties(0).total_memory)
    bank, finished = {}, []
    for fold, spec in folds.items():
        guards()
        verify_producer()
        expected = {(domain, 'dev') for domain in spec['sources']}
        for key in list(bank):
            if key not in expected:
                del bank[key]
        gc.collect()
        needed = sum(source_manifest['splits'][f'{d}/{s}']['unique_rows'] * 41984
                     for d, s in expected - set(bank))
        progress(phase='verifying/loading current fold source development features',
                 fold=fold, completed_cases=len(finished), target_access=False)
        wait_resources(needed)
        for domain in spec['sources']:
            if (domain, 'dev') not in bank:
                bank[domain, 'dev'] = load_split(CACHE, domain, 'dev',
                    source_manifest['splits'][f'{domain}/dev'], DATA, logger=logging.getLogger(__name__))
        if set(bank) != expected:
            raise ValueError('Excluded target entered source-dev bank')
        evaluate_fold(fold, bank, provenance)
        output = OUTPUT / fold / '1234'
        finished.append({'fold': fold, 'metrics_sha256': checkpoint_digest(output / 'metrics.json'),
                         'completion_sha256': checkpoint_digest(output / 'evaluation_complete.json')})
        save_json(LAUNCH / 'status.json', {'completed_cases': len(finished), 'runs': finished}, replace=True)
        gc.collect()
        torch.cuda.empty_cache()
    guards()
    save_json(LAUNCH / 'complete.json', {'completed_cases': len(finished), 'runs': finished, 'encoder_execution': False})
    progress(phase='requested 10s evaluation verified complete', completed_cases=len(finished), target_access=True)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        if LAUNCH.is_dir():
            progress(phase='FAILED; preserve artifacts; stop without retry', target_access='see prior progress')
        logging.exception('10s two-expert evaluation stopped')
        raise
