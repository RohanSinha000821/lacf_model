"""Prepare or explicitly train the four-second LACF layer-average control."""

import argparse
from contextlib import contextmanager
import logging
from pathlib import Path

import numpy as np
import torch

from audio_deepfake_detection.experiments.lacf_layer_average import model as model_module
from audio_deepfake_detection.experiments.lacf_layer_average.model import (
    LACFLayerAverage, TRAINABLE_PARAMETERS,
)
from audio_deepfake_detection.features.frozen_4s import load_fold, verify_cache_header
from audio_deepfake_detection.protocol import FOLDS, checkpoint_digest
from scripts.feature_cache import train_heads_4s as core
from scripts.feature_cache.cache_4s import save_json

FAMILY = core.ROOT / 'outputs/experiments/lacf_layer_average/4s'


@contextmanager
def bindings():
    """Reuse source-only fitting and verification without changing shared files."""
    original_factory, original_recipe = core.factory, core.recipe

    def factory(name, prototypes):
        if name != 'lacf_moe':
            raise ValueError('Only the LACF layer-average control is prepared')
        return LACFLayerAverage(prototypes)

    def recipe(name):
        if name != 'lacf_moe':
            raise ValueError('Only the LACF layer-average control is prepared')
        config = dict(original_recipe(name))
        config.pop('groups')
        config.update(
            name='LACF learned layer average (4s)',
            trainable_parameters=TRAINABLE_PARAMETERS,
            layer_fusion='13 global trainable softmax weights; uniform initialization',
            implementation_sha256={
                'trainer': checkpoint_digest(Path(__file__)),
                'model': checkpoint_digest(Path(model_module.__file__)),
                'shared_fitter': checkpoint_digest(Path(core.__file__)),
            },
            comparison_limits=(
                'Only fusion changes versus LACF-MoE4s, including its parameter count. '
                'This retains the LACF adapter/relation head, not the WavLM-WA linear head. '
                'Prior target results have been inspected; this is exploratory.'
            ),
        )
        return config

    try:
        core.factory, core.recipe = factory, recipe
        yield core
    finally:
        core.factory, core.recipe = original_factory, original_recipe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare', action='store_true', help='CPU-only recipe; no cache loading or fit')
    mode.add_argument('--train', action='store_true', help='Fresh source-only fit for one explicit fold')
    parser.add_argument('--fold', choices=FOLDS, default='f1')
    parser.add_argument('--seed', type=int, default=1234)
    args = parser.parse_args()
    if args.prepare:
        FAMILY.mkdir(parents=True, exist_ok=True)
        with bindings():
            config = core.recipe('lacf_moe')
        save_json(FAMILY / 'preparation.json', {
            'recipe': config, 'cache': str(core.CACHE),
            'planned_fold': args.fold, 'seed': args.seed,
            'training_started': False, 'target_access': False,
        })
        return

    output = FAMILY / args.fold / str(args.seed)
    if output.exists():
        raise FileExistsError('Preserve prior results; no resume/overwrite')
    _, complete = verify_cache_header(core.CACHE)
    needed = sum(complete['splits'][f'{domain}/{split}']['records'] * 41984
                 for domain in FOLDS[args.fold]['sources'] for split in ('train', 'dev'))
    available = next(int(line.split()[1]) * 1024
                     for line in Path('/proc/meminfo').read_text().splitlines()
                     if line.startswith('MemAvailable:'))
    if available < needed + 12 * 1024**3:
        raise RuntimeError('Insufficient RAM for source features plus 12GiB reserve; other jobs preserved')
    if (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()
            or torch.cuda.mem_get_info()[0] < 2 * 1024**3):
        raise RuntimeError('CUDA BF16 with 2GiB free required')
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(
        1024**3 / torch.cuda.get_device_properties(0).total_memory,
    )
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    bank = load_fold(core.CACHE, args.fold, core.DATA, logger=logging.getLogger(__name__))
    prototypes = torch.from_numpy(np.load(core.CACHE / 'prototypes.npy', allow_pickle=False))
    provenance = {
        'cache': str(core.CACHE),
        'config_sha256': checkpoint_digest(core.CACHE / 'config.json'),
        'completion_sha256': checkpoint_digest(core.CACHE / 'complete.json'),
    }
    with bindings():
        core.fit(bank, prototypes, 'lacf_moe', args.fold, args.seed, output, provenance, 'cuda')


if __name__ == '__main__':
    main()
