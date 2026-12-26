"""Two isolated full-fold workers per host; frozen cache, no target evaluation."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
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

from audio_deepfake_detection.experiments.lacf_moe_js_ablations import model as models
from audio_deepfake_detection.lacf.probes import load_split
from audio_deepfake_detection.lacf.model import CONCEPTS, TEMPLATES
from scripts.experiments.lacf_moe_ablations import train as core
from scripts.experiments.lacf_moe_ablations.verify_losses import verify_completion as verify_reference
from scripts.experiments.lacf_moe_js_ablations.verify import verify_completion

ROOT = core.ROOT
FAMILY = ROOT / 'outputs/experiments/lacf_moe_js_ablations'
REFERENCE = ROOT / 'outputs/experiments/lacf_moe_ablations/losses/C2_bce_bonafide_js'
ASSIGNMENTS = {'ssh2': ('f1', 'f3'), 'ssh1': ('f2', 'f4')}


@contextmanager
def js_controls():
    replacements = {
        'STUDY': models.STUDY, 'CORE': ('R0', *models.VARIANTS), 'NAMES': models.NAMES,
        'PARAMETERS': models.PARAMETERS, 'FEATURE_INPUTS': models.FEATURE_INPUTS,
        'build_model': models.build_model, 'FAMILY': FAMILY, 'verify_completion': verify_completion,
    }
    previous = {key: getattr(core, key) for key in replacements}
    try:
        for key, value in replacements.items():
            setattr(core, key, value)
        yield core
    finally:
        for key, value in previous.items():
            setattr(core, key, value)


def ram_available():
    return int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                    if line.startswith('MemAvailable:'))) * 1024


def required_cache_bytes(fold, manifest):
    return sum(manifest['splits'][f'{domain}/{split}']['unique_rows'] * (13 * 768 + 512) * 4
               for domain in core.FOLDS[fold]['sources'] for split in ('train', 'dev'))


def finite_features(tensor):
    # Bound temporary allocations while checking multi-GiB feature matrices.
    return all(bool(torch.isfinite(tensor[start:start + 4096]).all())
               for start in range(0, len(tensor), 4096))


def source_code_hashes():
    paths = set()
    for module in tuple(sys.modules.values()):
        name = getattr(module, '__file__', None)
        if name:
            path = Path(name).resolve()
            # Some optional libraries register synthetic modules with filenames
            # such as "_classes.py"; only real project source files are guardable.
            if path.suffix == '.py' and path.is_relative_to(ROOT) and path.is_file():
                paths.add(path)
    paths.update(Path(__file__).parent.glob('*.py'))
    paths.update([Path(__file__).parent / 'run.sh', Path(__file__).parent / 'README.md'])
    return {str(path.relative_to(ROOT)): core.checkpoint_digest(path) for path in sorted(paths)}


def prepare(group):
    launch = FAMILY / 'launch' / group
    if launch.exists():
        raise FileExistsError('Existing group preparation preserved; no automatic overwrite')
    manifest = core.read(core.CACHE / 'complete.json')
    references = {}
    for fold in ASSIGNMENTS[group]:
        run = REFERENCE / fold / '1234'
        names = ['training_complete.json', 'config.json', 'best.pt', 'metrics.json',
                 'routing.json', 'source_calibration.json', 'score_manifest.json']
        names += [f'source_dev_{domain}.csv' for domain in core.FOLDS[fold]['sources']]
        references[fold] = {name: core.checkpoint_digest(run / name) for name in names}
    provenance = {
        'study': models.STUDY, 'host': socket.gethostname(), 'group': group,
        'created_at': datetime.now(timezone.utc).isoformat(), 'folds': list(ASSIGNMENTS[group]),
        'code_sha256': source_code_hashes(), 'cache': str(core.CACHE),
        'cache_config_sha256': core.checkpoint_digest(core.CACHE / 'config.json'),
        'cache_completion_sha256': core.checkpoint_digest(core.CACHE / 'complete.json'),
        'cache_execution_sha256': core.checkpoint_digest(core.CACHE / 'execution_accelerated.json'),
        'reference_sha256': references, 'reference_root': str(REFERENCE),
        'target_access': False, 'target_evaluation_queued': False,
        'torch': str(torch.__version__), 'cuda_build': torch.version.cuda,
    }
    launch.mkdir(parents=True, exist_ok=False)
    core.save_json(launch / 'provenance.json', provenance)
    core.save_json(launch / 'plan.json', {
        'study': models.STUDY, 'assignments': ASSIGNMENTS, 'this_group': group,
        'expected_fresh_fits': 4 * len(ASSIGNMENTS[group]), 'global_fresh_fits': 16,
        'reference': 'completed C2 BCE + 0.10 bona-fide JS; source reload before reuse',
        'variants': {v: {'name': models.NAMES[v], 'dimension': models.DIMENSIONS[v],
                        'parameters': models.PARAMETERS[v]} for v in models.VARIANTS},
        'seed_plan': [1234], 'objective': models.OBJECTIVE, 'target_access': False,
        'source_cache_array_bytes': {f: required_cache_bytes(f, manifest) for f in ASSIGNMENTS[group]},
        'parallel_workers': len(ASSIGNMENTS[group]), 'minimum_free_ram_reserve_gib': 12,
        'memory_policy': 'serialized cache loading; arrays plus4GiB worker allowance plus12GiB host reserve',
        'precision': 'BF16 final logits; sensitive FP32; existing cache bytes unchanged',
        'input_policy': 'common up-to10s; center+two fixed train views; centered dev',
        'selection': 'strict equal-source macro EER; ties retain earlier checkpoint',
        'comparison_limits': 'exploratory after prior target exposure; single seed; head capacities differ',
    })
    print(f'Prepared {group}: {launch}', flush=True)


class ObjectiveLogFilter(logging.Filter):
    def filter(self, record):
        if isinstance(record.msg, str):
            record.msg = record.msg.replace('cached encoders; BCE only', 'cached encoders; BCE + 0.10 bona-fide JS')
        return True


def reference_prototypes(fold, provenance):
    """Read the fixed buffer, never initialize new weights from a trained model."""
    run = REFERENCE / fold / '1234'
    for name in ('best.pt', 'config.json'):
        if core.checkpoint_digest(run / name) != provenance['reference_sha256'][fold][name]:
            raise ValueError('Reference prototype source changed')
    config = core.read(run / 'config.json')['model']['backend']
    if config['concepts'] != list(CONCEPTS) or config['templates'] != list(TEMPLATES) or config['temperature'] != 0.07:
        raise ValueError('Reference concept/template/temperature differs')
    state = torch.load(run / 'best.pt', map_location='cpu', weights_only=True, mmap=True)
    values = state['model_state_dict']['backend.prototypes'].detach().float().clone()
    if (values.shape != (8, 512) or not torch.isfinite(values).all()
            or not torch.allclose(values.norm(dim=-1), torch.ones(8), atol=1e-6, rtol=1e-6)):
        raise ValueError('Reference prototype buffer is invalid')
    return values, {'checkpoint': str(run / 'best.pt'),
                    'checkpoint_sha256': provenance['reference_sha256'][fold]['best.pt'],
                    'prototype_bytes_sha256': hashlib.sha256(values.numpy().tobytes()).hexdigest(),
                    'learned_checkpoint_parameters_used_for_fresh_training': False}


def verify_and_reload_reference(bank, prototypes, provenance, fold, launch, logger):
    run = REFERENCE / fold / '1234'
    for name, digest in provenance['reference_sha256'][fold].items():
        if core.checkpoint_digest(run / name) != digest:
            raise ValueError('Launch-bound JS reference changed: ' + name)
    done = verify_reference(run, fold, 'C2', core.labels_for(bank, fold))
    state = torch.load(run / 'best.pt', map_location='cpu', weights_only=True)
    if not torch.equal(state['model_state_dict']['backend.prototypes'], prototypes):
        raise ValueError('Reference prototype bytes differ')
    model = models.build_model('R0', prototypes).cuda()
    model.load_state_dict(state['model_state_dict'], strict=True)
    scores, metrics, _ = core.score_sources(model, bank, fold, 'R0', 'cuda', logger)
    if metrics != state['source_dev']:
        raise ValueError('Reference selected source metrics differ')
    for domain in core.FOLDS[fold]['sources']:
        _, saved = core.read_score_csv(run / f'source_dev_{domain}.csv', domain,
                                      expected_labels=core.labels_for(bank, fold)[domain])
        order = sorted(range(len(bank[domain, 'dev'].ids)), key=bank[domain, 'dev'].ids.__getitem__)
        if not torch.equal(scores[domain][order], torch.from_numpy(saved)):
            raise ValueError('Reference full-source reload differs')
    core.save_json(launch / 'reference_reuse.json', {
        'fold': fold, 'path': str(run), 'variant': 'R0', 'historical_variant': 'C2',
        'artifact_sha256': provenance['reference_sha256'][fold], 'selected_epoch': done['best_epoch'],
        'full_source_reload_bit_exact': True, 'training_rerun': False, 'target_access': False,
    })
    del model, state, scores
    gc.collect()
    torch.cuda.empty_cache()


def worker(group, fold):
    if fold not in ASSIGNMENTS[group]:
        raise ValueError('Fold is not assigned to this host group')
    launch = FAMILY / 'launch' / group / fold
    launch.mkdir(parents=True, exist_ok=False)
    provenance = core.read(launch.parent / 'provenance.json')
    core.guards(provenance)
    if provenance['host'] != socket.gethostname():
        raise ValueError('Prepare on the actual execution host before training')
    torch.set_num_threads(2)
    torch.backends.nnpack.set_flags(False)
    logger = logging.getLogger(f'js_{fold}')
    logger.addFilter(ObjectiveLogFilter())
    core.save_json(launch / 'started.json', {'pid': os.getpid(), 'host': socket.gethostname(),
        'start_ticks': int(Path(f'/proc/{os.getpid()}/stat').read_text().split()[21]),
        'fold': fold, 'target_access': False})
    manifest = core.read(core.CACHE / 'complete.json')
    if (core.checkpoint_digest(core.CACHE / 'config.json') != manifest['config_sha256']
            or core.checkpoint_digest(core.CACHE / 'execution_accelerated.json') != manifest['accelerated_execution_sha256']):
        raise ValueError('Cache completion/configuration identity changed')
    # This lock serializes only the large CPU allocations, not training.
    with (FAMILY / 'launch' / 'cache_loading.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        need = required_cache_bytes(fold, manifest) + 16 * 1024**3
        while ram_available() < need:
            core.guards(provenance)
            core.progress(launch, phase='waiting for cache RAM', available_ram_bytes=ram_available(), required_bytes=need)
            logger.info('WAIT RAM %.1fGiB; need %.1fGiB including worker allowance and host reserve',
                        ram_available() / 1024**3, need / 1024**3)
            time.sleep(15)
        core.progress(launch, phase='verifying/loading this fold source train/dev cache')
        bank = {(domain, split): load_split(core.CACHE, domain, split,
                manifest['splits'][f'{domain}/{split}'], core.DATA, logger=logger)
                for domain in core.FOLDS[fold]['sources'] for split in ('train', 'dev')}
        if any(not finite_features(data.wavlm) or not finite_features(data.clap) for data in bank.values()):
            raise ValueError('Nonfinite source features')
        core.save_json(launch / 'cache_validation.json', {
            'fold': fold, 'all_canonical_memberships_and_payload_sha256_verified': True,
            'all_features_finite': True, 'arrays_bytes': required_cache_bytes(fold, manifest),
            'source_splits': {f'{d}/{s}': len(v.labels) for (d, s), v in bank.items()}, 'target_access': False,
        })
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError('Native BF16 CUDA required; no fallback')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.cuda.set_per_process_memory_fraction(1024**3 / torch.cuda.get_device_properties(0).total_memory)
    while torch.cuda.mem_get_info()[0] < 2 * 1024**3:
        core.guards(provenance)
        core.progress(launch, phase='waiting for GPU headroom')
        time.sleep(15)
    prototypes, evidence = reference_prototypes(fold, provenance)
    provenance = {**provenance, 'prototypes': evidence}
    core.save_json(launch / 'queue_status.json', {'completed_fits': 0, 'runs': []})
    completed = []
    with js_controls():
        core.progress(launch, phase='verifying preserved full-relation JS reference')
        verify_and_reload_reference(bank, prototypes, provenance, fold, launch, logger)
        for variant in models.VARIANTS:
            core.guards(provenance)
            while ram_available() < 12 * 1024**3 or torch.cuda.mem_get_info()[0] < 2 * 1024**3:
                core.guards(provenance)
                core.progress(launch, phase='waiting for host headroom', variant=variant, fold=fold)
                time.sleep(15)
            core.progress(launch, phase='source GPU preflight', variant=variant, fold=fold, completed_fits=len(completed))
            proof = launch / f'source_validation_{variant}.json'
            core.save_json(proof, core.preflight(bank, prototypes, fold, variant, provenance, 'cuda', logger))
            current = {**provenance, 'source_validation_record': str(proof),
                       'source_validation_sha256': core.checkpoint_digest(proof)}
            run = FAMILY / f'{variant}_{models.NAMES[variant]}' / fold / '1234'
            core.fit(bank, prototypes, run, fold, variant, current, 'cuda', logger, launch=launch)
            verify_completion(run, fold, variant, core.labels_for(bank, fold))
            completed.append({'variant': variant, 'fold': fold,
                              'completion_sha256': core.checkpoint_digest(run / 'training_complete.json')})
            core.progress(launch, phase='verified source fit complete', completed_fits=len(completed), variant=variant, fold=fold)
            path = launch / 'queue_status.json'
            temp = path.with_suffix('.json.tmp')
            temp.write_text(json.dumps({'completed_fits': len(completed), 'runs': completed}, indent=2) + '\n')
            temp.replace(path)
            gc.collect()
            torch.cuda.empty_cache()
    core.guards(provenance)
    core.save_json(launch / 'complete.json', {'study': models.STUDY, 'fold': fold,
        'completed_fits': len(completed), 'runs': completed, 'target_access': False})
    core.progress(launch, phase='all four source fits complete', fold=fold, completed_fits=4)


def controller(group):
    launch = FAMILY / 'launch' / group
    provenance = core.read(launch / 'provenance.json')
    core.guards(provenance)
    if provenance['host'] != socket.gethostname() or (launch / 'started.json').exists():
        raise ValueError('Wrong host or already-started group; preserve existing launch')
    for fold in ASSIGNMENTS[group]:
        if (launch / fold).exists() or any((FAMILY / f'{v}_{models.NAMES[v]}' / fold).exists() for v in models.VARIANTS):
            raise FileExistsError('Existing fold launch/run preserved')
    core.save_json(launch / 'started.json', {'pid': os.getpid(), 'folds': list(ASSIGNMENTS[group]), 'target_access': False})
    processes = []
    for fold in ASSIGNMENTS[group]:
        console = (launch / f'{fold}.log').open('x')
        process = subprocess.Popen([sys.executable, '-u', '-B', '-m', __package__ + '.train',
                                    'worker', '--group', group, '--fold', fold],
                                   cwd=ROOT, stdout=console, stderr=subprocess.STDOUT)
        console.close()
        processes.append((fold, process))
    core.save_json(launch / 'workers.json', {fold: {'pid': process.pid} for fold, process in processes})
    failures, remaining = [], dict(processes)
    while remaining:
        for fold, process in list(remaining.items()):
            code = process.poll()
            if code is None:
                continue
            verified = code == 0 and (launch / fold / 'complete.json').is_file()
            core.save_json(launch / f'{fold}_exit.json', {'process_exit': code, 'verified_complete': verified,
                           'automatic_retry': False})
            if not verified:
                failures.append(fold)
            del remaining[fold]
        if remaining:
            time.sleep(2)
    if failures:
        raise RuntimeError('Failed folds preserved without retry: ' + ', '.join(failures))
    core.save_json(launch / 'complete.json', {'study': models.STUDY, 'folds': list(ASSIGNMENTS[group]),
                   'completed_fits': 8, 'target_access': False})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('prepare', 'train', 'worker'))
    parser.add_argument('--group', choices=tuple(ASSIGNMENTS), required=True)
    parser.add_argument('--fold', choices=tuple(core.FOLDS))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    if args.mode == 'prepare':
        prepare(args.group)
    elif args.mode == 'train':
        controller(args.group)
    else:
        if not args.fold:
            parser.error('worker requires --fold')
        worker(args.group, args.fold)


if __name__ == '__main__':
    main()
