"""Fresh frozen WavLM Base fold: random4s training, cached full-recording dev."""

import argparse
import gc
import json
import logging
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

from audio_deepfake_detection.metrics import compute_eer, compute_auroc, calibrate_source_scores, read_score_csv, write_score_csv
from audio_deepfake_detection.protocol import FOLDS, read_dataset, checkpoint_digest
from audio_deepfake_detection.sota.wavlm_wa import WavLMDataset, make_wavlm_train_loader
from audio_deepfake_detection.sota.wavlm_wa_frozen_base import FrozenWavLMBaseWA
from scripts.wavlm_frozen_base import common as c


def recipe():
    return {'batch_size': 96, 'accumulation': 1, 'sampling': 'domain-only; natural class ratios; replacement',
            'loss': 'weighted CE [9,1]', 'optimizer': 'Adam', 'lr': .005,
            'scheduler_gamma': .95, 'max_epochs': 100, 'patience': 5,
            'train_input': 'fresh random physical interval up to4s per visit; resample16k; pad64000 with validity mask',
            'dev_input': 'full recording; unpadded batch1 encoder and classifier',
            'precision': 'BF16 encoder/classifier logits; FP32 per-layer pooling, mixing and loss',
            'num_workers': 16, 'prefetch_factor': 2, 'pin_memory': True,
            'selection': 'strict lowest equal-domain source-dev macro EER; ties retain earlier',
            'target_access': False}


def seeded(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


@torch.inference_mode()
def source_scores(model, bank, device):
    model.eval()
    scores, metrics = {}, {}
    for domain, (features, rows, digest) in bank.items():
        values = np.empty(len(rows), dtype=np.float32)
        # Match original batch-one source head scoring as well as full-audio policy.
        buffer = torch.empty((1, 13, 768), pin_memory=torch.device(device).type == 'cuda')
        started = time.monotonic()
        for i in range(len(rows)):
            buffer.copy_(torch.from_numpy(np.array(features[i:i+1], copy=True)))
            with torch.autocast(torch.device(device).type, dtype=torch.bfloat16):
                logits = model.forward_features(buffer.to(device, non_blocking=True))
                score = model.spoof_score(logits)
            # CPU transfer also synchronizes reuse of the pinned input buffer.
            values[i] = score.float().cpu().item()
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite full-source development scores')
        labels = np.asarray([row[1] for row in rows])
        metrics[domain] = {'eer': compute_eer(labels, values), 'auroc': compute_auroc(labels, values)}
        scores[domain] = values
        logging.info('%s full-dev cached head: %d scores in%.1fs', domain, len(rows), time.monotonic()-started)
    return scores, {'by_domain': metrics, 'macro_eer': sum(r['eer'] for r in metrics.values())/len(metrics)}


def train_epoch(model, loader, optimizer, device, epoch):
    model.train()
    count = 0
    total = torch.zeros((), device=device)
    weights = torch.tensor([9., 1.], device=device)
    started = time.monotonic()
    for step, (waves, masks, labels) in enumerate(loader, 1):
        optimizer.zero_grad(set_to_none=True)
        waves, masks, labels = (x.to(device, non_blocking=True) for x in (waves, masks, labels))
        with torch.autocast(torch.device(device).type, dtype=torch.bfloat16):
            logits = model(waves, masks)
        loss = F.cross_entropy(logits.float(), labels, weight=weights)
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite source training loss')
        loss.backward()
        if any(p.grad is not None for p in model.wavlm.parameters()):
            raise ValueError('Frozen WavLM received gradients')
        if any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad):
            raise ValueError('Trainable head gradient failure')
        optimizer.step()
        total += loss.detach()*len(labels)
        count += len(labels)
        if step % 100 == 0:
            elapsed = time.monotonic()-started
            logging.info('epoch%d step%d/%d | %.1f audio/s | training ETA%.1fmin',
                         epoch, step, len(loader), count/elapsed,
                         (len(loader)-step)*elapsed/step/60)
    return float(total/count), time.monotonic()-started


def fit(model, loader, bank, fold, output, config, device, *, max_epochs=100):
    if set(bank) != set(FOLDS[fold]['sources']):
        raise ValueError('Only current fold source development may select checkpoints')
    if output.exists():
        raise FileExistsError('Prior output preserved; no resume or overwrite')
    output.mkdir(parents=True)
    c.save_json(output / 'config.json', config)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=.005)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, .95)
    best, best_epoch, stale, chosen = float('inf'), 0, 0, None
    for epoch in range(1, max_epochs+1):
        c.guards()
        loss, seconds = train_epoch(model, loader, optimizer, device, epoch)
        scores, metrics = source_scores(model, bank, device)
        scheduler.step()
        state = {'format': 'frozen_base_sparse_backend_v1', 'backend_state_dict': model.backend_state(),
                 'fold': fold, 'seed': 1234, 'epoch': epoch, 'config': config, 'source_dev': metrics}
        path = output / 'last.pt.tmp'
        torch.save(state, path)
        path.replace(output / 'last.pt')
        if metrics['macro_eer'] < best:
            best, best_epoch, stale = metrics['macro_eer'], epoch, 0
            chosen = {d: v.copy() for d, v in scores.items()}
            torch.save(state, output / 'best.pt.tmp')
            (output / 'best.pt.tmp').replace(output / 'best.pt')
        else:
            stale += 1
        history = {'epoch': epoch, 'train_loss': loss, 'train_seconds': seconds,
                   'source_dev': metrics, 'best_epoch': best_epoch, 'patience': stale}
        with (output / 'history.jsonl').open('a') as stream:
            stream.write(json.dumps(history)+'\n')
        logging.info('%s epoch%d source EER%.6f%% | best epoch%d %.6f%% | patience%d/5',
                     fold, epoch, 100*metrics['macro_eer'], best_epoch, 100*best, stale)
        if stale >= 5:
            break
    # Reload only the selected sparse head. Encoder bytes remain pinned and frozen.
    saved = torch.load(output / 'best.pt', map_location='cpu', weights_only=True)
    model.load_backend(saved['backend_state_dict'])
    scores, metrics = source_scores(model, bank, device)
    if metrics['macro_eer'] != best or any(not np.array_equal(chosen[d], scores[d]) for d in chosen):
        raise ValueError('Selected full-source score reload is not bit-exact')
    exports, calibration_input = {}, {}
    for domain, (_, rows, _) in bank.items():
        path = output / f'source_dev_{domain}.csv'
        write_score_csv(path, ((row[0], domain, row[1], float(score)) for row, score in zip(rows, scores[domain])))
        calibration_input[domain] = read_score_csv(path, domain, expected_labels=dict(rows))
        exports[path.name] = checkpoint_digest(path)
    calibration = calibrate_source_scores(calibration_input)
    if abs(calibration['source_dev']['macro_eer']-best) > 1e-12:
        raise ValueError('Source calibration differs from selected EER')
    c.save_json(output / 'source_calibration.json', calibration)
    c.guards()
    done = {'fold': fold, 'seed': 1234, 'best_epoch': best_epoch, 'final_epoch': epoch,
            'best_macro_source_dev_eer': best, 'target_access': False,
            'selected_checkpoint_reloaded_and_source_verified': True, 'full_source_scores_bit_exact': True,
            'best_checkpoint_sha256': checkpoint_digest(output / 'best.pt'),
            'config_sha256': checkpoint_digest(output / 'config.json'), 'source_scores_sha256': exports,
            'source_calibration_sha256': checkpoint_digest(output / 'source_calibration.json')}
    c.save_json(output / 'training_complete.json', done)
    return done


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fold', choices=FOLDS, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    c.guards()
    c.verify_dependency()
    proof = c.read(c.LAUNCH / 'source_validation.json')
    if not proof.get('passed') or not proof.get('probe_weights_discarded'):
        raise ValueError('Passed discarded source GPU validation required')
    completed = c.read(c.CACHE / 'complete.json')
    cache_producer = c.read(c.LAUNCH / 'source_cache_complete.json')
    if (cache_producer.get('producer_exit') != 0
            or cache_producer.get('completion_sha256') != checkpoint_digest(c.CACHE / 'complete.json')
            or completed.get('schema') != c.SCHEMA or completed.get('pretrained_sha256') != c.weights()):
        raise ValueError('Wrong completed frozen Base cache')
    c.configure(proof['train_worker_budget_gib'])
    records = {d: read_dataset(d, 'train', c.DATA) for d in FOLDS[args.fold]['sources']}
    bank = {d: c.source_features(d) for d in FOLDS[args.fold]['sources']}
    for domain in bank:
        if bank[domain][2] != completed['domains'][domain]:
            raise ValueError('Source cache completion changed')
    seeded(1234)
    model = FrozenWavLMBaseWA().cuda()
    loader = make_wavlm_train_loader([WavLMDataset(rows, training=True) for rows in records.values()],
                                    batch_size=96, seed=1234, num_workers=16,
                                    prefetch_factor=2, pin_memory=True)
    config = {**recipe(), 'model': model.configuration(), 'fold': args.fold, 'seed': 1234,
              'sources': list(FOLDS[args.fold]['sources']), 'excluded_target': FOLDS[args.fold]['target'],
              'source_cache': str(c.CACHE), 'source_cache_sha256': {d: bank[d][2] for d in bank},
              'pretrained_sha256': c.weights(), 'source_validation_sha256': checkpoint_digest(c.LAUNCH/'source_validation.json'),
              'code_sha256': c.read(c.LAUNCH/'source_guards.json'), 'training_samples': sum(map(len, records.values()))}
    fit(model, loader, bank, args.fold, c.FAMILY / args.fold / '1234', config, 'cuda')


if __name__ == '__main__':
    main()
