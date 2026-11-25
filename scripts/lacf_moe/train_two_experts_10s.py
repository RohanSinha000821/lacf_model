"""Four fresh two-expert LACF-MoE source fits using the existing 10s bank."""

from contextlib import contextmanager
import gc
import json
import logging
import os
from pathlib import Path
import subprocess
import time

import torch

from audio_deepfake_detection.lacf_moe import expert_counts as model_module
from audio_deepfake_detection.lacf_moe.expert_counts import TwoExpertDetector, TWO_PARAMETERS, TWO_GROUPS

TRAINABLE_PARAMETERS = TWO_PARAMETERS
from audio_deepfake_detection.lacf.probes import FeatureBatches, load_split
from audio_deepfake_detection.protocol import FOLDS, checkpoint_digest
from scripts.feature_cache import train_heads_4s as core
from scripts.feature_cache.cache_4s import save_json
from scripts.lacf.train_ablations import fixed_prototypes

ROOT = core.ROOT
CACHE = ROOT / 'outputs/experiments/lacf_diagnostics/frozen_features'
FAMILY = ROOT / 'outputs/lacf_moe/10s/two_experts'
LAUNCH = FAMILY / 'launch'


def read(path):
    return json.loads(Path(path).read_text())


def guards():
    for name, digest in read(LAUNCH / 'source_guards.json').items():
        if checkpoint_digest(ROOT / name) != digest:
            raise ValueError('Guarded source changed: ' + name)


def progress(**status):
    save_json(LAUNCH / 'progress.json', {'at_unix': time.time(), 'target_access': False, **status}, replace=True)


def verify_cache():
    manifest = read(CACHE / 'complete.json')
    config = read(CACHE / 'config.json')
    expected = {f'{d}/{s}' for d in ('asv2019', 'asv5', 'cfad', 'speechfake') for s in ('train', 'dev')}
    if (manifest.get('step') != 2 or config.get('step') != 2
            or not config.get('source_splits_only') or set(manifest['splits']) != expected
            or checkpoint_digest(CACHE / 'config.json') != manifest['config_sha256']
            or checkpoint_digest(CACHE / 'execution_accelerated.json') != manifest['accelerated_execution_sha256']
            or config['processors']['common_crop_seconds'] != 10
            or config['views'] != {'train': ['center', 'random_0', 'random_1'], 'dev': ['center']}
            or config['pretrained']['wavlm_revision'] != '4c66d4806a428f2e922ccfa1a962776e232d487b'
            or config['pretrained']['clap_revision'] != '8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a'):
        raise ValueError('Incompatible or changed 10-second source cache')
    return manifest


@contextmanager
def bindings(*, guard=lambda: None):
    """Only adapt model/view policy; retain the established BF16 source fitter."""
    names = ('factory', 'recipe', 'batches', 'train_epoch')
    previous = {name: getattr(core, name) for name in names}

    def factory(name, prototypes):
        if name != 'lacf_moe':
            raise ValueError('Only two-expert LACF-MoE is authorized')
        return TwoExpertDetector(prototypes)

    def recipe(name):
        if name != 'lacf_moe':
            raise ValueError('Only two-expert LACF-MoE is authorized')
        config = dict(previous['recipe'](name))
        config.pop('groups')
        config.update(
            name='LACF-MoE (2 experts, 10s)', segment_seconds=10,
            train_views='centered plus two fixed random common up-to10s views; uniform logical choice per draw',
            dev_views='one centered common up-to10s interval',
            trainable_parameters=TRAINABLE_PARAMETERS,
            layer_fusion='two residual experts with recording-dependent softmax routing',
            expert_count=2, groups=[list(group) for group in TWO_GROUPS],
            implementation_sha256={
                'trainer': checkpoint_digest(Path(__file__)),
                'model': checkpoint_digest(Path(model_module.__file__)),
                'shared_fitter': checkpoint_digest(Path(core.__file__)),
            },
            comparison_limits=(
                'Only expert count/group boundaries and capacity change versus main cached10s LACF-MoE. '
                'Versus4s, duration and training-view coverage both change. '
                'Short recordings may share all three logical views. '
                'Prior target exposure; exploratory, source-only selection.'
            ),
        )
        return config

    def batches(bank, fold, config, device, *, training, seed, domain=None, max_batches=None):
        datasets = ([bank[d, 'train'] for d in FOLDS[fold]['sources']]
                    if training else [bank[domain, 'dev']])
        return FeatureBatches(datasets, config['inputs'], device, training=training,
                              seed=seed, batch_size=config['batch_size'], max_batches=max_batches)

    def train_epoch(*args, **kwargs):
        guard()
        return previous['train_epoch'](*args, **kwargs)

    try:
        core.factory, core.recipe, core.batches, core.train_epoch = factory, recipe, batches, train_epoch
        yield core
    finally:
        for name, value in previous.items():
            setattr(core, name, value)


def required_free_gpu(state, actual, evaluators, nsf_jobs):
    """Two GiB for this cached head, plus unused peaks of preserved GPU jobs."""
    peak = state.get('worker_allocator_budget_gib', 9) + .7
    return (2 + sum(max(0, peak - actual.get(int(pid), 0))
                    for pid in state.get('running', {}).values())
            + peak * len(state.get('pending', []))
            + sum(max(0, 14.7 - actual.get(pid, 0)) for pid in evaluators)
            + sum(max(0, 7.0 - actual.get(pid, 0)) for pid in nsf_jobs))


def wait_resources(additional_bytes):
    while True:
        guards()
        actual, evaluators, nsf_jobs = {}, [], []
        for row in subprocess.check_output([
            'nvidia-smi', '--query-compute-apps=pid,used_memory',
            '--format=csv,noheader,nounits'], text=True).splitlines():
            pid, used = row.split(','); pid = int(pid)
            actual[pid] = float(used) / 1024
            proc = Path(f'/proc/{pid}/cmdline')
            if proc.exists():
                args = proc.read_bytes().split(b'\0')
                if (b'scripts.wavlm_frozen_base.evaluate' in args or
                        b'scripts.wavlm_frozen_base.evaluate_scores_only' in args):
                    evaluators.append(pid)
                if pid != os.getpid() and any(
                    b'outputs/nsf_pinn_frozen_v1/' in arg and arg.endswith(b'/launch/run.py')
                    for arg in args
                ):
                    nsf_jobs.append(pid)
        status = ROOT / 'outputs/wavlm_wa_frozen_base/launch/progress.json'
        state = read(status) if status.exists() else {}
        if (status.parent / 'complete.json').exists():
            state = {}
        required = required_free_gpu(state, actual, evaluators, nsf_jobs)
        free = float(subprocess.check_output([
            'nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits',
        ], text=True).splitlines()[0]) / 1024
        available = next(int(x.split()[1]) * 1024 for x in Path('/proc/meminfo').read_text().splitlines()
                         if x.startswith('MemAvailable:'))
        if available >= additional_bytes + 12 * 1024**3 and free >= required:
            return
        progress(phase='waiting for resource headroom', additional_bytes=additional_bytes,
                 available_ram_bytes=available, free_gpu_gib=free, required_free_gpu_gib=required)
        logging.info('WAIT GPU %.2fGiB need %.2fGiB; preserve all existing jobs', free, required)
        time.sleep(30)


def load_fold(bank, fold, manifest):
    expected = {(domain, split) for domain in FOLDS[fold]['sources'] for split in ('train', 'dev')}
    for key in list(bank):
        if key not in expected:
            del bank[key]
    gc.collect()
    missing = expected - set(bank)
    needed = sum(manifest['splits'][f'{d}/{s}']['unique_rows'] * 41984 for d, s in missing)
    wait_resources(needed)
    for domain in FOLDS[fold]['sources']:
        for split in ('train', 'dev'):
            if (domain, split) not in bank:
                guards()
                progress(phase='verifying/loading 10s source features', fold=fold, partition=f'{domain}/{split}')
                bank[domain, split] = load_split(CACHE, domain, split,
                                                manifest['splits'][f'{domain}/{split}'], core.DATA,
                                                logger=logging.getLogger(__name__))
    if set(bank) != expected:
        raise ValueError('Only current fold source partitions may enter fitting')


def run_folds(manifest, prototypes, provenance, *, device='cuda'):
    bank = {}
    finished = []
    for fold in FOLDS:
        guards()
        load_fold(bank, fold, manifest)
        progress(phase='discarded source GPU updates and full reload, then fresh training',
                 fold=fold, completed_fits=len(finished))
        logging.info('START %s | 10s cached two-expert LACF-MoE | batch132 | 865897 trainables', fold)
        with bindings(guard=guards):
            done = core.fit(bank, prototypes, 'lacf_moe', fold, 1234,
                            FAMILY / fold / '1234', provenance, device)
        if (done.get('target_access') is not False or not done.get('full_source_scores_bit_exact')
                or not done.get('selected_checkpoint_reloaded_and_source_verified')):
            raise ValueError('Selected source checkpoint did not verify')
        guards()
        finished.append({'fold': fold, 'best_epoch': done['best_epoch'], 'final_epoch': done['final_epoch'],
                         'source_macro_eer': done['best_macro_source_dev_eer'],
                         'completion_sha256': checkpoint_digest(FAMILY / fold / '1234/training_complete.json')})
        save_json(LAUNCH / 'status.json', {'completed_fits': len(finished), 'runs': finished}, replace=True)
        gc.collect()
        if device == 'cuda':
            torch.cuda.empty_cache()
    save_json(LAUNCH / 'complete.json', {'completed_fits': 4, 'runs': finished, 'target_access': False,
                                       'target_evaluation_launched': False, 'encoder_execution': False})
    progress(phase='all four 10s source fits verified complete', completed_fits=4)


def main():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    guards()
    if (LAUNCH / 'started.json').exists() or any((FAMILY / fold / '1234').exists() for fold in FOLDS):
        raise FileExistsError('Previous runs preserved; no overwrite, retry or resume')
    manifest = verify_cache()
    prototypes, prototype_identity = fixed_prototypes()
    if prototype_identity != read(LAUNCH / 'preparation.json')['prototypes']:
        raise ValueError('Original frozen concept prototypes changed')
    wait_resources(0)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('CUDA BF16 required')
    torch.set_num_threads(2)
    torch.backends.nnpack.set_flags(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.cuda.set_per_process_memory_fraction(1024**3 / torch.cuda.get_device_properties(0).total_memory)
    save_json(LAUNCH / 'started.json', {'pid': os.getpid(), 'at_unix': time.time(),
                                      'target_access': False, 'seed': 1234, 'encoder_execution': False})
    provenance = {
        'cache': str(CACHE), 'config_sha256': checkpoint_digest(CACHE / 'config.json'),
        'completion_sha256': checkpoint_digest(CACHE / 'complete.json'),
        'accelerated_execution_sha256': checkpoint_digest(CACHE / 'execution_accelerated.json'),
        'prototypes': prototype_identity,
    }
    run_folds(manifest, prototypes, provenance)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        if LAUNCH.is_dir():
            progress(phase='FAILED; preserve outputs; stop without retry')
        logging.exception('10s two-expert LACF-MoE source queue stopped')
        raise
