"""After F1 finishes, evaluate F2--F4 without retaining target features."""

import gc
import json
import logging
import os
from pathlib import Path
import shutil
import signal
import time

import torch

from audio_deepfake_detection.metrics import write_score_csv
from audio_deepfake_detection.protocol import (
    FOLDS, canonical_score_labels, checkpoint_digest, load_score_manifest,
    read_dataset, save_score_manifest,
)
from scripts.evaluate_scores import evaluate_run
from scripts.wavlm_frozen_base import common as c, evaluate as original

OUTPUT = original.OUTPUT
PREDECESSOR = original.LAUNCH
LAUNCH = OUTPUT / 'launch_scores_only'
FOLDS_TO_SCORE = ('f2', 'f3', 'f4')


def guards():
    for name, digest in c.read(LAUNCH / 'source_guards.json').items():
        if checkpoint_digest(c.ROOT / name) != digest:
            raise ValueError('Scores-only evaluation source changed: ' + name)


def progress(**status):
    c.save_json(LAUNCH / 'progress.json', {'at_unix': time.time(), **status}, replace=True)


def finished_json(path):
    # The legacy producer writes completion JSON directly, not via atomic rename.
    for _ in range(20):
        try:
            return c.read(path)
        except json.JSONDecodeError:
            time.sleep(.05)
    raise ValueError('Producer completion JSON remained incomplete: ' + str(path))


def verify_f1():
    """Only a completed, checkpoint-bound F1 permits the requested handoff."""
    run = OUTPUT / 'f1/1234'
    done = finished_json(run / 'evaluation_complete.json')
    report = c.read(run / 'metrics.json')
    selected = c.read(c.FAMILY / 'f1/1234/training_complete.json')
    manifest = c.read(run / 'score_manifest.json')
    validation = c.read(run / 'source_validation.json')
    expected = {f'source_dev_{d}.csv' for d in FOLDS['f1']['sources']} | {'target_scores.csv'}
    if (done.get('fold') != 'f1' or done.get('seed') != 1234
            or done['checkpoint_sha256'] != selected['best_checkpoint_sha256']
            or done['metrics_sha256'] != checkpoint_digest(run / 'metrics.json')
            or done['source_validation_sha256'] != checkpoint_digest(run / 'source_validation.json')
            or not validation.get('passed') or not validation.get('full_source_score_bit_exact')
            or done['score_sha256'] != manifest['score_sha256'] or report['score_sha256'] != manifest['score_sha256']
            or set(done['score_sha256']) != expected
            or report['target']['n_bona_fide'] + report['target']['n_spoof'] != original.TARGET_COUNTS['f1']):
        raise ValueError('F1 is incomplete or its verified artifacts changed')
    for name, digest in done['score_sha256'].items():
        if checkpoint_digest(run / name) != digest:
            raise ValueError('Completed F1 score changed: ' + name)
    cache = original.TARGET_CACHE / FOLDS['f1']['target'] / FOLDS['f1']['target_split']
    if checkpoint_digest(cache / 'complete.json') != done['target_features_sha256']:
        raise ValueError('Preserved F1 cache completion changed')
    return done


def predecessor_alive(pid):
    path = Path(f'/proc/{pid}/cmdline')
    if not path.exists():
        return False
    command = path.read_bytes().split(b'\0')
    if b'scripts.wavlm_frozen_base.evaluate' not in command:
        raise RuntimeError('Predecessor PID was reused; no signal sent')
    return True


def handoff_after_f1():
    """Keep the current F1 pass; interrupt only its successor scheduling phase."""
    pid = c.read(PREDECESSOR / 'started.json')['pid']
    marker = OUTPUT / 'f1/1234/evaluation_complete.json'
    last_guard_check = 0
    while not marker.exists():
        if time.monotonic() - last_guard_check >= 30:
            guards()
            last_guard_check = time.monotonic()
        if (PREDECESSOR / 'exit.json').exists() or not predecessor_alive(pid):
            raise RuntimeError('Original evaluator stopped before verified F1 completion')
        progress(phase='waiting for F1 to finish; no GPU allocated', target_access=False,
                 predecessor_pid=pid, feature_cache_policy='F1 retained; F2--F4 scores only')
        time.sleep(1)
    guards()
    done = verify_f1()
    # F2 source checks take place before target output. Refuse any overlapping pass.
    for fold in FOLDS_TO_SCORE:
        if (OUTPUT / fold / '1234').exists():
            raise RuntimeError('Later-fold evaluation already began; preserve it for review')
        spec = FOLDS[fold]
        if (original.TARGET_CACHE / spec['target'] / spec['target_split']).exists():
            raise RuntimeError('Later-fold target cache already exists; do not overwrite/delete it')
    c.save_json(LAUNCH / 'handoff_requested.json', {
        'at_unix': time.time(), 'reason': 'Owner requests no target-feature retention from F2 onward',
        'predecessor_pid': pid, 'verified_f1_completion_sha256': checkpoint_digest(marker),
        'f1_checkpoint_sha256': done['checkpoint_sha256'], 'f1_cache_preserved': True,
    })
    if predecessor_alive(pid):
        os.kill(pid, signal.SIGINT)
    deadline = time.monotonic() + 60
    while not (PREDECESSOR / 'exit.json').exists():
        if time.monotonic() > deadline:
            raise TimeoutError('Original evaluator did not exit after the fold-boundary handoff')
        time.sleep(1)
    status = finished_json(PREDECESSOR / 'exit.json')
    if status.get('evaluator_exit') not in (130, -2) or status.get('logger_exit') != 0:
        raise RuntimeError('Unexpected predecessor exit; no automatic continuation')
    c.save_json(LAUNCH / 'handoff_complete.json', {
        'at_unix': time.time(), 'owner_requested_transition': True,
        'predecessor_exit': status, 'verified_f1_completion_sha256': checkpoint_digest(marker),
        'target_feature_cache_retained_from_f2': False,
    })


def target_rows(model, fold, validation, *, device='cuda'):
    if validation.get('passed') is not True:
        raise ValueError('Passed source validation required before target access')
    guards()
    spec = FOLDS[fold]
    domain, split = spec['target'], spec['target_split']
    records = read_dataset(domain, split, c.DATA)
    expected = canonical_score_labels(domain, split, c.DATA, records=records)
    if len(expected) != original.TARGET_COUNTS[fold]:
        raise ValueError('Wrong target membership count')
    ids = list(expected)
    loader = original.make_wavlm_eval_loader(original.WavLMDataset(records, training=False), batch_size=1,
                                             num_workers=8 if device == 'cuda' else 0,
                                             prefetch_factor=2, pin_memory=True)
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
            yield ids[offset], domain, expected[ids[offset]], float(score.float().cpu().item())
            offset += 1
            if offset % 5000 == 0:
                guards()
                elapsed = time.monotonic() - started
                progress(phase='full-recording scoring without feature retention', fold=fold,
                         scored=offset, total=len(ids), target_access=True, recordings_per_second=offset / elapsed)
                logging.info('%s scores-only %d/%d | %.2f audio/s', fold, offset, len(ids), offset / elapsed)
    if offset != len(records):
        raise ValueError('Incomplete full-recording target pass')


def evaluate_case(model, config, done, fold, validation, *, device='cuda', bootstrap_resamples=1000):
    if validation.get('passed') is not True:
        raise ValueError('Failed source gate; target remains unopened')
    run = c.FAMILY / fold / '1234'
    output = OUTPUT / fold / '1234'
    output.mkdir(parents=True, exist_ok=False)
    for name in ['best.pt', 'config.json', 'training_complete.json', 'source_calibration.json']:
        shutil.copy2(run / name, output / name)
    c.save_json(output / 'source_validation.json', validation)
    inference = {
        'train_input': original.train.recipe()['train_input'], 'source_dev_input': 'full recording',
        'target_input': 'full recording; unpadded batch1', 'precision': config['precision'],
        'workers': 8, 'prefetch_factor': 2, 'pin_memory': True, 'encoder_frozen': True,
        'target_feature_cache': None, 'target_features_retained': False,
        'pretrained_revision': original.PRETRAINED_REVISION, 'no_target_tuning': True,
    }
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
    manifest['target_features_retained'] = False
    save_score_manifest(output, manifest)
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
        'target_features_retained': False, 'source_selected_checkpoint_only': True,
        'no_target_tuning': True, 'input_policy': 'full recording; unpadded batch1',
    })
    return report


def main():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    guards()
    if (LAUNCH / 'started.json').exists():
        raise FileExistsError('Prior continuation preserved; no automatic retry')
    c.save_json(LAUNCH / 'started.json', {'pid': os.getpid(), 'at_unix': time.time(), 'target_access': False})
    handoff_after_f1()
    original.LAUNCH = LAUNCH
    original.guards, original.progress = guards, progress
    finished = []
    for fold in FOLDS_TO_SCORE:
        original.wait_training(fold)
        original.wait_resources(fold)
        model, config, done, bank = original.verify_training(fold)
        guards()
        original.wait_resources(fold)
        c.configure(14)
        model = model.cuda().eval().requires_grad_(False)
        progress(phase='fresh selected full-source and direct/cache parity', fold=fold, target_access=False)
        validation = original.source_validation(model, fold, bank, 'cuda')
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
        logging.info('COMPLETE frozen Base %s scores-only EER%.4f%% AUROC%.6f',
                     fold, 100 * report['target']['eer'], report['target']['auroc'])
    guards()
    c.save_json(LAUNCH / 'complete.json', {'completed_cases': 3, 'runs': finished,
                                         'f1_preserved_completion_sha256': checkpoint_digest(OUTPUT / 'f1/1234/evaluation_complete.json'),
                                         'target_features_retained': False})
    progress(phase='F2--F4 score-only evaluations complete; F1 preserved', completed_cases=3, target_access=True)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        if LAUNCH.is_dir():
            progress(phase='FAILED; preserve outputs and stop without retry', target_access='see prior progress')
        logging.exception('Scores-only evaluation continuation stopped')
        raise
