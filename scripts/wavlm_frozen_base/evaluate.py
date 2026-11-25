"""Sequential frozen Base native full-recording evaluation with safe dependency waits."""

import gc
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
import torch

from audio_deepfake_detection.metrics import calibrate_source_scores, read_score_csv, write_score_csv
from audio_deepfake_detection.protocol import (
    FOLDS, canonical_score_labels, checkpoint_digest, load_score_manifest,
    read_dataset, save_score_manifest, utterance_id, verify_completed_run,
)
from audio_deepfake_detection.sota.wavlm_wa import WavLMDataset, collate_wavlm_batch, make_wavlm_eval_loader
from audio_deepfake_detection.sota.wavlm_wa_frozen_base import FrozenWavLMBaseWA
from audio_deepfake_detection.sota.wavlm_wa_last import PRETRAINED_REVISION
from scripts.evaluate_scores import evaluate_run
from scripts.wavlm_frozen_base import common as c, train

OUTPUT = c.FAMILY / 'evaluations'
LAUNCH = OUTPUT / 'launch'
TARGET_CACHE = c.ROOT / 'outputs/frozen_features/wavlm_base_full_targets'
SCHEMA = 'wavlm_base_full_target_v1'
TARGET_COUNTS = {'f1': 346307, 'f2': 21000, 'f3': 680774, 'f4': 71237}


def guards():
    for name, digest in c.read(LAUNCH / 'source_guards.json').items():
        if checkpoint_digest(c.ROOT / name) != digest:
            raise ValueError('Evaluation source changed: ' + name)


def progress(**status):
    c.save_json(LAUNCH / 'progress.json', {'at_unix': time.time(), **status}, replace=True)


def producer_status():
    if (c.LAUNCH / 'exit.json').exists():
        status = c.read(c.LAUNCH / 'exit.json')
        if (status.get('queue_exit') != 0 or status.get('logger_exit') != 0
                or status.get('verified_complete') is not True):
            raise RuntimeError('Frozen Base training producer failed; no automatic continuation')
    if (c.LAUNCH / 'complete.json').exists():
        done = c.read(c.LAUNCH / 'complete.json')
        if done.get('completed_fits') != 4 or {r['fold'] for r in done['runs']} != set(FOLDS):
            raise ValueError('Wrong completed training queue')
        return {'completed': done['runs'], 'pending': [], 'running': {}, 'worker_allocator_budget_gib': 9}
    pid = c.read(c.LAUNCH / 'started.json')['pid']
    try:
        os.kill(pid, 0)
    except ProcessLookupError as error:
        raise RuntimeError('Training producer disappeared without successful completion') from error
    return c.read(c.LAUNCH / 'progress.json')


def wait_training(fold):
    """CPU-only: a file from an incomplete/failed producer never unlocks targets."""
    while True:
        guards()
        state = producer_status()
        selected = [r for r in state.get('completed', []) if r['fold'] == fold]
        run = c.FAMILY / fold / '1234'
        if selected:
            if (len(selected) != 1
                    or checkpoint_digest(run / 'training_complete.json') != selected[0]['completion_sha256']):
                raise ValueError('Producer-bound training completion changed')
            return
        progress(phase='waiting for verified source training completion', fold=fold, target_access=False)
        time.sleep(30)


def resource_requirement(state, actual):
    """Reserve peak headroom for running and potentially starting training workers."""
    budget = state.get('worker_allocator_budget_gib', 9) + .7
    running = sum(max(0, budget - actual.get(int(pid), 0))
                  for pid in state.get('running', {}).values())
    return 16 + running + budget * len(state.get('pending', []))


def wait_resources(fold):
    while True:
        guards()
        state = producer_status()
        free = float(subprocess.check_output([
            'nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits',
        ], text=True).splitlines()[0]) / 1024
        actual = {}
        for row in subprocess.check_output([
            'nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits',
        ], text=True).splitlines():
            pid, used = row.split(',')
            actual[int(pid)] = float(used) / 1024
        required = resource_requirement(state, actual)
        available = next(int(x.split()[1]) * 1024 for x in Path('/proc/meminfo').read_text().splitlines()
                         if x.startswith('MemAvailable:')) / 1024**3
        if free >= required and available >= 20 + 14 * len(state.get('pending', [])):
            return
        progress(phase='waiting for full-recording GPU headroom and training reservations',
                 fold=fold, free_gpu_gib=free, required_free_gpu_gib=required,
                 available_ram_gib=available, target_access=False)
        time.sleep(30)


def verify_training(fold):
    run = c.FAMILY / fold / '1234'
    done, digest = verify_completed_run(run, fold, 1234)
    config = c.read(run / 'config.json')
    if (done.get('target_access') is not False or not done.get('full_source_scores_bit_exact')
            or not done.get('selected_checkpoint_reloaded_and_source_verified')
            or digest != done['best_checkpoint_sha256']
            or config.get('fold') != fold or config.get('seed') != 1234
            or config.get('sources') != list(FOLDS[fold]['sources'])
            or config.get('excluded_target') != FOLDS[fold]['target']
            or config.get('pretrained_sha256') != c.weights()
            or config.get('source_cache') != str(c.CACHE)
            or config.get('code_sha256') != c.read(c.LAUNCH / 'source_guards.json')
            or config.get('source_validation_sha256') != checkpoint_digest(c.LAUNCH / 'source_validation.json')):
        raise ValueError('Frozen Base checkpoint/source identity differs')
    for key, value in train.recipe().items():
        if config.get(key) != value:
            raise ValueError('Frozen Base recipe changed: ' + key)
    for name, key in [('config.json', 'config_sha256'), ('source_calibration.json', 'source_calibration_sha256')]:
        if checkpoint_digest(run / name) != done[key]:
            raise ValueError('Training artifact changed: ' + name)
    proof = c.read(c.LAUNCH / 'source_validation.json')
    if not proof.get('passed') or not proof.get('probe_weights_discarded'):
        raise ValueError('Discarded source GPU validation required')
    cache_done = c.read(c.CACHE / 'complete.json')
    producer = c.read(c.LAUNCH / 'source_cache_complete.json')
    if (cache_done.get('schema') != c.SCHEMA or cache_done.get('pretrained_sha256') != c.weights()
            or producer.get('producer_exit') != 0
            or producer.get('completion_sha256') != checkpoint_digest(c.CACHE / 'complete.json')):
        raise ValueError('Full-recording Base source cache producer differs')
    expected_files = {f'source_dev_{d}.csv' for d in FOLDS[fold]['sources']}
    if set(done['source_scores_sha256']) != expected_files:
        raise ValueError('Wrong source export set')
    bank, sources = {}, {}
    for domain in FOLDS[fold]['sources']:
        bank[domain] = c.source_features(domain)
        if (bank[domain][2] != cache_done['domains'][domain]
                or bank[domain][2] != config['source_cache_sha256'][domain]):
            raise ValueError('Source feature completion changed')
        path = run / f'source_dev_{domain}.csv'
        if checkpoint_digest(path) != done['source_scores_sha256'][path.name]:
            raise ValueError('Training source scores changed')
        sources[domain] = read_score_csv(path, domain, expected_labels=dict(bank[domain][1]))
    calibration = calibrate_source_scores(sources)
    if (calibration != c.read(run / 'source_calibration.json')
            or abs(calibration['source_dev']['macro_eer'] - done['best_macro_source_dev_eer']) > 1e-12):
        raise ValueError('Frozen source calibration differs')
    saved = torch.load(run / 'best.pt', map_location='cpu', weights_only=True)
    if (saved.get('format') != 'frozen_base_sparse_backend_v1' or saved['config'] != config
            or saved['fold'] != fold or saved['seed'] != 1234 or saved['epoch'] != done['best_epoch']
            or saved['source_dev']['macro_eer'] != done['best_macro_source_dev_eer']
            or any(v.dtype != torch.float32 or not torch.isfinite(v).all()
                   for v in saved['backend_state_dict'].values())):
        raise ValueError('Sparse selected checkpoint metadata or precision differs')
    model = FrozenWavLMBaseWA().eval()
    if model.configuration() != config['model']:
        raise ValueError('Frozen Base architecture changed')
    model.load_backend(saved['backend_state_dict'])
    return model, config, done, bank


def source_validation(model, fold, bank, device):
    run = c.FAMILY / fold / '1234'
    scores, metrics = train.source_scores(model, bank, device)
    checks = []
    for domain, (_, rows, _) in bank.items():
        _, expected = read_score_csv(run / f'source_dev_{domain}.csv', domain, expected_labels=dict(rows))
        order = sorted(range(len(rows)), key=lambda i: rows[i][0])
        if not np.array_equal(scores[domain][order], expected):
            raise ValueError('Fresh selected full-source scores differ; target remains unopened')
        checks.append({'domain': domain, 'records': len(rows), 'score_bit_exact': True})
    if metrics['macro_eer'] != c.read(run / 'training_complete.json')['best_macro_source_dev_eer']:
        raise ValueError('Fresh source EER changed')
    records = {d: read_dataset(d, 'dev', c.DATA) for d in bank}
    longest = c.read(c.ROOT / 'docs/local/lacf_part2_20261008/source_checks.json')['splits']
    selected = [(d, i) for d, r in records.items() for i in (0, len(r) - 1)]
    domain = max(bank, key=lambda d: longest[d + '/dev']['longest'][0])
    stress = longest[domain + '/dev']['longest']
    selected.append((domain, records[domain].index((stress[1], stress[2]))))
    raw_checks = []
    with torch.inference_mode():
        for domain, index in selected:
            waves, masks, _ = collate_wavlm_batch([WavLMDataset([records[domain][index]], training=False)[0]])
            if not masks.all():
                raise ValueError('Source full-recording probe was padded')
            with torch.autocast(torch.device(device).type, dtype=torch.bfloat16):
                a = model.pooled_layers(waves.to(device), masks.to(device))
                b = model.pooled_layers(waves.to(device), masks.to(device))
                direct = model.spoof_score(model.forward_features(a))
            expected = np.array(bank[domain][0][index:index + 1], copy=True)
            if (not torch.equal(a, b) or not np.array_equal(a.cpu().numpy(), expected)
                    or direct.dtype != torch.bfloat16 or float(direct.float().cpu().item()) != scores[domain][index]):
                raise ValueError('Direct/cache full-source features or scores differ')
            raw_checks.append({'domain': domain, 'index': index, 'raw_features_bit_exact': True,
                               'repeat_bit_exact': True, 'direct_score_bit_exact': True})
    return {'passed': True, 'target_access': False, 'full_source_score_bit_exact': True,
            'checks': checks, 'raw_source_checks': raw_checks, 'stress_seconds': stress[0],
            'scope': 'first/tail per current source domain plus longest current-source recording; bounded parity',
            'checkpoint_sha256': checkpoint_digest(run / 'best.pt'),
            'peak_reserved_gib': torch.cuda.max_memory_reserved() / 1024**3 if device == 'cuda' else None}


def target_rows(model, fold, validation, *, device='cuda'):
    if validation.get('passed') is not True:
        raise ValueError('Passed source validation required before target access')
    guards()
    spec = FOLDS[fold]
    domain, split = spec['target'], spec['target_split']
    records = read_dataset(domain, split, c.DATA)
    expected = canonical_score_labels(domain, split, c.DATA, records=records)
    if len(expected) != TARGET_COUNTS[fold]:
        raise ValueError('Wrong target membership count')
    ids = list(expected)
    directory = TARGET_CACHE / domain / split
    directory.mkdir(parents=True, exist_ok=False)
    c.save_json(directory / 'records.json', list(expected.items()))
    c.save_json(directory / 'config.json', {
        'schema': SCHEMA, 'domain': domain, 'split': split,
        'input_policy': 'full recording; unpadded batch1', 'pretrained_revision': PRETRAINED_REVISION,
        'pretrained_sha256': c.weights(), 'shape': [13, 768],
        'precision': 'BF16 encoder; FP32 per-layer mask pooling and storage',
        'source_validation_sha256': checkpoint_digest(LAUNCH / f'source_validation_{fold}.json'),
    })
    values = np.lib.format.open_memmap(directory / 'layers.partial.npy', mode='w+',
                                      dtype=np.float32, shape=(len(records), 13, 768))
    loader = make_wavlm_eval_loader(WavLMDataset(records, training=False), batch_size=1,
                                    num_workers=8 if device == 'cuda' else 0, prefetch_factor=2, pin_memory=True)
    offset = 0
    started = time.monotonic()
    with torch.inference_mode():
        for waves, masks, labels in loader:
            if (offset >= len(ids) or labels.tolist() != [expected[ids[offset]]]
                    or not masks.all() or len(waves) != 1):
                raise ValueError('Target label/order/full-recording input changed')
            with torch.autocast(torch.device(device).type, dtype=torch.bfloat16):
                features = model.pooled_layers(waves.to(device, non_blocking=True), masks.to(device, non_blocking=True))
                score = model.spoof_score(model.forward_features(features))
            if score.dtype != torch.bfloat16 or not torch.isfinite(score).all() or not torch.isfinite(features).all():
                raise ValueError('Finite actual BF16 target score and FP32 features required')
            values[offset] = features.float().cpu().numpy()[0]
            yield ids[offset], domain, expected[ids[offset]], float(score.float().cpu().item())
            offset += 1
            if offset % 5000 == 0:
                guards()
                elapsed = time.monotonic() - started
                progress(phase='full-recording Base target extraction and scoring', fold=fold,
                         scored=offset, total=len(ids), target_access=True, recordings_per_second=offset / elapsed)
                logging.info('%s full target %d/%d | %.2f audio/s', fold, offset, len(ids), offset / elapsed)
    if offset != len(records):
        raise ValueError('Incomplete full-recording target pass')
    values.flush()
    del values, loader
    (directory / 'layers.partial.npy').rename(directory / 'layers.npy')
    c.save_json(directory / 'complete.json', {
        'schema': SCHEMA, 'records': offset,
        'files_sha256': {name: checkpoint_digest(directory / name)
                         for name in ['config.json', 'records.json', 'layers.npy']},
    })


def evaluate_case(model, config, done, fold, validation, *, device='cuda', bootstrap_resamples=1000):
    if validation.get('passed') is not True:
        raise ValueError('Failed source gate; target remains unopened')
    run = c.FAMILY / fold / '1234'
    output = OUTPUT / fold / '1234'
    output.mkdir(parents=True, exist_ok=False)
    for name in ['best.pt', 'config.json', 'training_complete.json', 'source_calibration.json']:
        shutil.copy2(run / name, output / name)
    c.save_json(output / 'source_validation.json', validation)
    inference = {'train_input': train.recipe()['train_input'], 'source_dev_input': 'full recording',
                 'target_input': 'full recording; unpadded batch1', 'precision': config['precision'],
                 'workers': 8, 'prefetch_factor': 2, 'pin_memory': True, 'encoder_frozen': True,
                 'target_feature_cache': str(TARGET_CACHE / FOLDS[fold]['target'] / FOLDS[fold]['target_split']),
                 'pretrained_revision': PRETRAINED_REVISION, 'no_target_tuning': True}
    c.save_json(output / 'evaluation_config.json', {'fold': fold, 'seed': 1234, 'inference': inference,
                                                  'bootstrap_resamples': bootstrap_resamples, 'bootstrap_seed': 2026})
    manifest = load_score_manifest(output, fold, 1234, done['best_checkpoint_sha256'], create=True)
    manifest.update(model_family='wavlm_wa_frozen_base', inference=inference,
                    source_validation_sha256=checkpoint_digest(output / 'source_validation.json'),
                    scorer_sha256=c.read(LAUNCH / 'source_guards.json'))
    for domain in FOLDS[fold]['sources']:
        name = f'source_dev_{domain}.csv'
        shutil.copy2(run / name, output / name)
        manifest['score_sha256'][name] = checkpoint_digest(output / name)
    write_score_csv(output / 'target_scores.csv', target_rows(model, fold, validation, device=device))
    manifest['score_sha256']['target_scores.csv'] = checkpoint_digest(output / 'target_scores.csv')
    cache = TARGET_CACHE / FOLDS[fold]['target'] / FOLDS[fold]['target_split']
    manifest['target_features_sha256'] = checkpoint_digest(cache / 'complete.json')
    save_score_manifest(output, manifest)
    # Metrics/bootstrap are CPU-only; release encoder memory for preserved training.
    model.cpu()
    gc.collect()
    if device == 'cuda':
        torch.cuda.empty_cache()
    guards()
    progress(phase='metrics and1000conditional bootstrap', fold=fold, target_access=True)
    report = evaluate_run(output, fold, seed=1234, source_data_root=c.DATA,
                          target_data_root=c.DATA, bootstrap_resamples=bootstrap_resamples)
    c.save_json(output / 'evaluation_complete.json', {
        'fold': fold, 'seed': 1234, 'checkpoint_sha256': done['best_checkpoint_sha256'],
        'metrics_sha256': checkpoint_digest(output / 'metrics.json'), 'score_sha256': manifest['score_sha256'],
        'source_validation_sha256': manifest['source_validation_sha256'],
        'target_features_sha256': manifest['target_features_sha256'], 'source_selected_checkpoint_only': True,
        'no_target_tuning': True, 'input_policy': 'full recording; unpadded batch1',
    })
    return report


def main():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    guards()
    if (LAUNCH / 'started.json').exists() or any((OUTPUT / f / '1234').exists() for f in FOLDS):
        raise FileExistsError('Previous evaluation preserved; no automatic retry/resume/overwrite')
    if TARGET_CACHE.exists():
        raise FileExistsError('Prior frozen Base target features preserved')
    c.save_json(LAUNCH / 'started.json', {'pid': os.getpid(), 'at_unix': time.time(), 'target_access': False})
    finished = []
    for fold in FOLDS:
        wait_training(fold)
        wait_resources(fold)
        if shutil.disk_usage(c.ROOT).free < (TARGET_COUNTS[fold] * 13 * 768 * 4 + 20 * 1024**3):
            raise RuntimeError('Insufficient disk to retain full-recording target features')
        model, config, done, bank = verify_training(fold)
        guards()
        wait_resources(fold)
        c.configure(14)
        model = model.cuda().eval().requires_grad_(False)
        progress(phase='fresh selected full-source and direct/cache parity', fold=fold, target_access=False)
        validation = source_validation(model, fold, bank, 'cuda')
        c.save_json(LAUNCH / f'source_validation_{fold}.json', validation)
        del bank
        gc.collect()
        report = evaluate_case(model, config, done, fold, validation)
        del model
        gc.collect()
        torch.cuda.empty_cache()
        output = OUTPUT / fold / '1234'
        finished.append({'fold': fold, 'metrics_sha256': checkpoint_digest(output / 'metrics.json'),
                         'completion_sha256': checkpoint_digest(output / 'evaluation_complete.json')})
        c.save_json(LAUNCH / 'status.json', {'completed_cases': len(finished), 'runs': finished}, replace=True)
        logging.info('COMPLETE frozen Base %s EER%.4f%% AUROC%.6f', fold,
                     100 * report['target']['eer'], report['target']['auroc'])
    guards()
    c.save_json(LAUNCH / 'complete.json', {'completed_cases': 4, 'runs': finished})
    progress(phase='all four frozen Base full-recording evaluations complete', completed_cases=4, target_access=True)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        if LAUNCH.is_dir():
            progress(phase='FAILED; preserve outputs and stop without retry', target_access='see prior progress')
        logging.exception('Frozen Base evaluation queue stopped')
        raise
