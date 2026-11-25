"""Source-only GPU checks and one full-recording frozen Base dev cache per domain."""

import gc
import math
import time

import numpy as np
import torch
from torch.nn import functional as F

from audio_deepfake_detection.protocol import canonical_score_labels, read_dataset, checkpoint_digest
from audio_deepfake_detection.sota.wavlm_wa import WavLMDataset, make_wavlm_eval_loader, collate_wavlm_batch
from audio_deepfake_detection.sota.wavlm_wa_frozen_base import FrozenWavLMBaseWA
from audio_deepfake_detection.sota.wavlm_wa_last import PRETRAINED_REVISION
from scripts.wavlm_frozen_base import common as c

DOMAINS = ('asv2019', 'asv5', 'cfad', 'speechfake')


def probe(model, sources):
    # Batch96, native random four-second crops and original zero-padding/masks.
    samples = []
    for domain in DOMAINS[:3]:
        dataset = WavLMDataset(sources[domain][:32], training=True)
        samples.extend(dataset[i] for i in range(len(dataset)))
    waves, masks, labels = (x.cuda(non_blocking=True) for x in collate_wavlm_batch(samples))
    model.train()
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=.005)
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = model(waves, masks)
        loss = F.cross_entropy(logits.float(), labels, weight=torch.tensor([9., 1.], device='cuda'))
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite source update')
        loss.backward()
        if (any(p.grad is not None for p in model.wavlm.parameters())
                or any(p.grad is None or not torch.isfinite(p.grad).all()
                       for p in model.parameters() if p.requires_grad)):
            raise ValueError('Frozen encoder or head gradient contract failed')
        optimizer.step()
    torch.cuda.synchronize()
    seconds = time.monotonic() - started
    train_reserved = torch.cuda.max_memory_reserved()
    train_allocated = torch.cuda.max_memory_allocated()
    state = model.backend_state()
    model.eval()
    with torch.autocast('cuda', dtype=torch.bfloat16):
        features = model.pooled_layers(waves[:2], masks[:2])
        expected = model.forward_features(features)
    # Fresh CPU instance + sparse serialized backend, sharing no probe optimizer.
    import io
    stream = io.BytesIO()
    torch.save(state, stream)
    stream.seek(0)
    fresh = FrozenWavLMBaseWA().eval().cuda()
    fresh.load_backend(torch.load(stream, weights_only=True))
    with torch.autocast('cuda', dtype=torch.bfloat16):
        actual = fresh.forward_features(features)
        direct = fresh(waves[:2], masks[:2])
    if not torch.equal(expected, actual) or not torch.equal(actual, direct):
        raise ValueError('Source direct/features/fresh sparse reload mismatch')
    del fresh, optimizer, logits, loss, features, waves, masks, labels
    gc.collect()
    torch.cuda.empty_cache()
    longest = c.read(c.ROOT / 'docs/local/lacf_part2_20261008/source_checks.json')['splits']['speechfake/dev']['longest']
    if (longest[1], longest[2]) not in sources['speechfake']:
        raise ValueError('Long source stress recording not in canonical source dev')
    waves, masks, _ = collate_wavlm_batch([WavLMDataset([(longest[1], longest[2])], training=False)[0]])
    torch.cuda.reset_peak_memory_stats()
    with torch.autocast('cuda', dtype=torch.bfloat16):
        a = model.pooled_layers(waves.cuda(), masks.cuda()).cpu()
        b = model.pooled_layers(waves.cuda(), masks.cuda()).cpu()
    if not torch.equal(a, b) or not torch.isfinite(a).all():
        raise ValueError('Full long-source frozen features are not repeatable')
    result = {
        'passed': True, 'target_access': False, 'batch_size': 96,
        'train_peak_allocated_gib': train_allocated / 1024**3,
        'train_peak_reserved_gib': train_reserved / 1024**3,
        'train_worker_budget_gib': max(2, math.ceil(train_reserved / 1024**3) + 1),
        'two_update_seconds': seconds, 'probe_audio_per_second': 192 / seconds,
        'head_reload_bit_exact': True, 'direct_feature_score_bit_exact': True,
        'full_source_seconds': longest[0], 'full_source_repeat_bit_exact': True,
        'full_source_peak_reserved_gib': torch.cuda.max_memory_reserved() / 1024**3,
        'probe_weights_discarded': True,
    }
    c.save_json(c.LAUNCH / 'source_validation.json', result)
    return result


def main():
    c.guards()
    c.verify_dependency()
    if c.CACHE.exists():
        raise FileExistsError('Prior frozen Base source cache preserved; no retry or overwrite')
    c.configure(14)
    if torch.cuda.mem_get_info()[0] < 16 * 1024**3:
        raise RuntimeError('Full-source preflight requires16GiB freeGPU; preserve existing jobs')
    torch.manual_seed(1234)
    np.random.seed(1234)
    sources = {domain: read_dataset(domain, 'dev', c.DATA) for domain in DOMAINS}
    train_probe = {domain: read_dataset(domain, 'train', c.DATA)[:32] for domain in DOMAINS[:3]}
    model = FrozenWavLMBaseWA().cuda()
    # Probe must use source-train crops for updates and source-dev only for full-audio stress.
    probe_sources = {**sources, **train_probe}
    proof = probe(model, probe_sources)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    torch.manual_seed(1234)
    model = FrozenWavLMBaseWA().cuda().eval()
    c.CACHE.mkdir(parents=True, exist_ok=False)
    c.save_json(c.CACHE / 'source_validation.json', proof)
    completed = {}
    for domain, records in sources.items():
        c.guards()
        directory = c.CACHE / domain
        directory.mkdir()
        ids = canonical_score_labels(domain, 'dev', c.DATA, records=records)
        config = {'schema': c.SCHEMA, 'domain': domain, 'split': 'dev',
                  'input_policy': 'full recording; unpadded batch1', 'pretrained_revision': PRETRAINED_REVISION,
                  'pretrained_sha256': c.weights(), 'shape': [13, 768],
                  'precision': 'BF16 encoder; FP32 mask pooling and storage',
                  'model_configuration': model.configuration(), 'target_access': False}
        c.save_json(directory / 'config.json', config)
        c.save_json(directory / 'records.json', list(ids.items()))
        values = np.lib.format.open_memmap(directory / 'layers.partial.npy', mode='w+',
                                          dtype=np.float32, shape=(len(records), 13, 768))
        loader = make_wavlm_eval_loader(WavLMDataset(records, training=False), batch_size=1,
                                        num_workers=4, prefetch_factor=2, pin_memory=True)
        offset = 0
        started = time.monotonic()
        for waves, masks, labels in loader:
            with torch.autocast('cuda', dtype=torch.bfloat16):
                value = model.pooled_layers(waves.cuda(non_blocking=True), masks.cuda(non_blocking=True))
            if labels.tolist() != [records[offset][1]] or not torch.isfinite(value).all():
                raise ValueError('Full source feature extraction changed labels or produced nonfinite data')
            values[offset] = value.cpu().numpy()[0]
            offset += 1
            if offset % 1000 == 0:
                c.guards()
                c.save_json(c.LAUNCH / 'cache_progress.json', {'domain': domain, 'done': offset,
                            'total': len(records), 'recordings_per_second': offset/(time.monotonic()-started),
                            'target_access': False}, replace=True)
                print(f'{domain} source-dev full audio: {offset:,}/{len(records):,}', flush=True)
        values.flush()
        del values, loader
        if offset != len(records):
            raise ValueError('Incomplete full-recording source cache')
        (directory / 'layers.partial.npy').rename(directory / 'layers.npy')
        c.save_json(directory / 'complete.json', {'records': offset, 'target_access': False,
                    'files_sha256': {name: checkpoint_digest(directory / name)
                                     for name in ['config.json', 'records.json', 'layers.npy']}})
        completed[domain] = checkpoint_digest(directory / 'complete.json')
        gc.collect()
        torch.cuda.empty_cache()
    c.guards()
    c.save_json(c.CACHE / 'complete.json', {'schema': c.SCHEMA, 'domains': completed,
                'target_access': False, 'pretrained_sha256': c.weights()})


if __name__ == '__main__':
    main()
