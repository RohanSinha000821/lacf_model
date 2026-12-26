"""Two concurrent fold queues; source-only fresh fits, never target inference."""
import argparse
from contextlib import contextmanager
import gc
import json
import logging
import os
from pathlib import Path
import time

import torch

from audio_deepfake_detection.experiments.clap_adapter import model as model_module
from audio_deepfake_detection.experiments.clap_adapter.model import AdapterMoE, VARIANTS
from audio_deepfake_detection.lacf.probes import FeatureBatches
from audio_deepfake_detection.protocol import FOLDS, checkpoint_digest
from scripts.feature_cache import train_heads_4s as core
from scripts.feature_cache.cache_4s import save_json
from scripts.lacf.train_ablations import fixed_prototypes
from scripts.lacf_moe import train_two_experts_10s as cache_runner

ROOT = core.ROOT
FAMILY = ROOT / 'outputs/experiments/clap_adapter'
SEEDS = (1234, 1235, 1236)


@contextmanager
def bindings(variant, guard=lambda: None):
    names = ('factory', 'recipe', 'batches', 'train_epoch')
    previous = {name: getattr(core, name) for name in names}

    def factory(name, prototypes):
        if name != 'lacf_moe':
            raise ValueError('Only the cached MoE recipe is supported')
        return AdapterMoE(prototypes, variant)

    def recipe(name):
        config = dict(previous['recipe'](name))
        config.update(name='LACF-MoE: ' + variant, segment_seconds=10,
                      train_views='centered plus two fixed random common up-to10s views; uniform logical choice per draw',
                      dev_views='one centered common up-to10s interval',
                      trainable_parameters=1_100_074,
                      adaptation=variant, comparison='exploratory full source folds, not inner-training LOSO',
                      implementation_sha256={'trainer': checkpoint_digest(Path(__file__)),
                                             'model': checkpoint_digest(Path(model_module.__file__)),
                                             'shared_fitter': checkpoint_digest(Path(core.__file__))})
        return config

    def batches(bank, fold, config, device, *, training, seed, domain=None, max_batches=None):
        data = ([bank[d, 'train'] for d in FOLDS[fold]['sources']]
                if training else [bank[domain, 'dev']])
        return FeatureBatches(data, config['inputs'], device, training=training, seed=seed,
                              batch_size=config['batch_size'], max_batches=max_batches)

    def train_epoch(*args, **kwargs):
        guard()
        started = time.monotonic()
        result = previous['train_epoch'](*args, **kwargs)
        if str(args[-1]).startswith('cuda'):
            torch.cuda.synchronize()
        logging.info('Training phase %.1fs', time.monotonic() - started)
        return result

    try:
        core.factory, core.recipe, core.batches, core.train_epoch = factory, recipe, batches, train_epoch
        yield core
    finally:
        for name, value in previous.items():
            setattr(core, name, value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', choices=('a', 'b'), required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    launch = FAMILY / 'launch' / args.worker
    # Resource/cache reader is reused without changing its source bytes.
    cache_runner.LAUNCH = launch
    cache_runner.guards()
    folds = ('f1', 'f2') if args.worker == 'a' else ('f3', 'f4')
    if (launch / 'started.json').exists() or any(
            (FAMILY / v / f / str(s)).exists() for v in VARIANTS for f in folds for s in SEEDS):
        raise FileExistsError('Existing experiment preserved; no automatic retry or overwrite')
    manifest = cache_runner.verify_cache()
    prototypes, identity = fixed_prototypes()
    preparation = json.loads((FAMILY / 'preparation.json').read_text())
    if identity != preparation['prototypes']:
        raise ValueError('Prototype identity changed')
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('CUDA BF16 required')
    torch.set_num_threads(2)
    torch.backends.nnpack.set_flags(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    cache_runner.wait_resources(0)
    torch.cuda.set_per_process_memory_fraction(1024**3 / torch.cuda.get_device_properties(0).total_memory)
    save_json(launch / 'started.json', {'pid': os.getpid(), 'folds': folds, 'seeds': SEEDS,
                                       'target_access': False, 'encoder_execution': False})
    provenance = {'cache': str(cache_runner.CACHE), 'prototypes': identity,
                  'config_sha256': checkpoint_digest(cache_runner.CACHE / 'config.json'),
                  'completion_sha256': checkpoint_digest(cache_runner.CACHE / 'complete.json'),
                  'accelerated_execution_sha256': checkpoint_digest(cache_runner.CACHE / 'execution_accelerated.json')}
    bank, finished = {}, []
    for fold in folds:
        cache_runner.load_fold(bank, fold, manifest)
        for seed in SEEDS:
            for variant in VARIANTS:
                cache_runner.guards()
                cache_runner.wait_resources(0)
                cache_runner.progress(phase='source update/reload preflight then fresh training', fold=fold,
                                      variant=variant, seed=seed, completed_fits=len(finished))
                logging.info('START %s %s seed%d: cached10s, batch132, BCE, BF16 scores', fold, variant, seed)
                output = FAMILY / variant / fold / str(seed)
                with bindings(variant, guard=cache_runner.guards):
                    done = core.fit(bank, prototypes, 'lacf_moe', fold, seed, output, provenance, 'cuda')
                if (not done['full_source_scores_bit_exact'] or
                        not done['selected_checkpoint_reloaded_and_source_verified'] or done['target_access']):
                    raise ValueError('Selected-source completion failed')
                finished.append({'fold': fold, 'seed': seed, 'variant': variant,
                                 'source_macro_eer': done['best_macro_source_dev_eer'],
                                 'best_epoch': done['best_epoch'], 'final_epoch': done['final_epoch'],
                                 'completion_sha256': checkpoint_digest(output / 'training_complete.json')})
                save_json(launch / 'status.json', {'completed_fits': len(finished), 'runs': finished}, replace=True)
                gc.collect()
                torch.cuda.empty_cache()
    cache_runner.guards()
    save_json(launch / 'complete.json', {'runs': finished, 'target_access': False, 'encoder_execution': False})
    cache_runner.progress(phase='all source fits complete', completed_fits=len(finished))


if __name__ == '__main__':
    main()
