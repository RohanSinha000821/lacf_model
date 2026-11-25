"""Frozen Base paths, pinned weights, runtime guards and source cache verification."""

import json
from pathlib import Path

import numpy as np
import torch

from audio_deepfake_detection.protocol import canonical_score_labels, checkpoint_digest
from audio_deepfake_detection.protocol import FOLDS
from audio_deepfake_detection.sota.wavlm_wa_last import PRETRAINED_PATH, PRETRAINED_REVISION
from scripts.feature_cache.cache_4s import save_json

ROOT = Path(__file__).resolve().parents[2]
FAMILY = ROOT / 'outputs/wavlm_wa_frozen_base'
LAUNCH = FAMILY / 'launch'
CACHE = ROOT / 'outputs/frozen_features/wavlm_base_full_source_dev'
DATA = Path('/mnt/drive/audio-deepfake-cache')
DEPENDENCY = ROOT / 'outputs/experiments/lacf_layer_average/4s/launch'
SCHEMA = 'wavlm_base_full_source_dev_v1'


def read(path):
    return json.loads(Path(path).read_text())


def guards():
    for name, digest in read(LAUNCH / 'source_guards.json').items():
        if checkpoint_digest(ROOT / name) != digest:
            raise ValueError('Guarded source changed: ' + name)


def weights():
    if not (PRETRAINED_PATH.parent.parent / 'refs/main').read_text().strip() == PRETRAINED_REVISION:
        raise ValueError('Pinned WavLM Base revision changed')
    return {name: checkpoint_digest(PRETRAINED_PATH / name)
            for name in ['config.json', 'pytorch_model.bin']}


def configure(budget_gib):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Native CUDA BF16 required')
    torch.set_num_threads(2)
    torch.backends.nnpack.set_flags(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.cuda.set_per_process_memory_fraction(budget_gib * 1024**3 / torch.cuda.get_device_properties(0).total_memory)


def verify_dependency():
    status = read(DEPENDENCY / 'exit.json')
    done = read(DEPENDENCY / 'complete.json')
    if (status.get('queue_exit') != 0 or status.get('logger_exit') != 0
            or status.get('verified_complete') is not True or done.get('completed_cases') != 4
            or len(done.get('runs', [])) != 4
            or {item['fold'] for item in done['runs']} != set(FOLDS)):
        raise ValueError('Layer-average LACF did not finish all four evaluations successfully')
    for item in done['runs']:
        output = DEPENDENCY.parent / 'evaluations_center4s' / item['fold'] / '1234'
        if (checkpoint_digest(output / 'metrics.json') != item['metrics_sha256']
                or checkpoint_digest(output / 'evaluation_complete.json') != item['completion_sha256']):
            raise ValueError('Layer-average completion artifacts changed')


def source_features(domain):
    directory = CACHE / domain
    config = read(directory / 'config.json')
    done = read(directory / 'complete.json')
    if (config.get('schema') != SCHEMA or config.get('domain') != domain
            or config.get('split') != 'dev' or config.get('input_policy') != 'full recording; unpadded batch1'
            or config.get('pretrained_revision') != PRETRAINED_REVISION
            or config.get('pretrained_sha256') != weights()):
        raise ValueError('Wrong full-recording frozen Base source cache')
    if set(done['files_sha256']) != {'config.json', 'records.json', 'layers.npy'}:
        raise ValueError('Wrong full-source cache payload set')
    for name, digest in done['files_sha256'].items():
        if checkpoint_digest(directory / name) != digest:
            raise ValueError('Source cache payload changed: ' + name)
    records = read(directory / 'records.json')
    expected = canonical_score_labels(domain, 'dev', DATA)
    if records != [[key, value] for key, value in expected.items()] or done.get('records') != len(records):
        raise ValueError('Source development membership or order changed')
    features = np.load(directory / 'layers.npy', mmap_mode='r', allow_pickle=False)
    if features.dtype != np.float32 or features.shape != (len(records), 13, 768):
        raise ValueError('Wrong source feature layout')
    return features, records, checkpoint_digest(directory / 'complete.json')
