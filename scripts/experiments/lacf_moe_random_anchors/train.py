"""Three fixed random banks on four full source folds, BCE only, training seed1234."""

import argparse
from contextlib import contextmanager
import fcntl
import gc
import hashlib
import importlib
import json
import logging
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

import torch

from audio_deepfake_detection.experiments.lacf_moe_random_anchors import model as models
from audio_deepfake_detection.lacf.model import CONCEPTS, TEMPLATES
from audio_deepfake_detection.lacf.probes import load_split
from scripts.experiments.lacf_moe_ablations import train as core
from scripts.experiments.lacf_moe_js_ablations.train import finite_features, ram_available, required_cache_bytes

ROOT = core.ROOT
FAMILY = ROOT / 'outputs/experiments/lacf_moe_random_anchors'
LAUNCH = FAMILY / 'launch'
GROUPS = {'a': ('f1', 'f2'), 'b': ('f3', 'f4')}
REFERENCE = ROOT / 'outputs/lacf_moe'
BASE_VERIFY = core.verify_completion


@contextmanager
def controls():
    replacements = dict(STUDY=models.STUDY, CORE=('reference', *models.VARIANTS),
        NAMES=models.NAMES, PARAMETERS=models.PARAMETERS, FEATURE_INPUTS=models.FEATURE_INPUTS,
        build_model=models.build_model, FAMILY=FAMILY, verify_completion=verify_completion)
    old = {k: getattr(core, k) for k in replacements}
    try:
        for k, v in replacements.items(): setattr(core, k, v)
        yield
    finally:
        for k, v in old.items(): setattr(core, k, v)


def verify_completion(run, fold, variant, labels):
    done = BASE_VERIFY(run, fold, variant, labels)
    state = torch.load(run / 'best.pt', map_location='cpu', weights_only=True)
    values = state['model_state_dict']['backend.prototypes']
    with torch.random.fork_rng(devices=[]):
        model = models.build_model(variant, values)
        model.load_state_dict(state['model_state_dict'], strict=True)
    if json.loads(json.dumps(model.configuration())) != core.read(run / 'config.json')['model']:
        raise ValueError('Random-anchor architecture/bank/BCE-only loss differs')
    return done


def prototypes(variant, provenance):
    directory = FAMILY / 'anchors' / variant
    for name in ('prototypes.pt', 'bank.json'):
        path = directory / name
        if core.checkpoint_digest(path) != provenance['anchor_artifact_sha256'][str(path.relative_to(ROOT))]:
            raise ValueError('Pinned random bank artifact changed')
    values = torch.load(directory / 'prototypes.pt', weights_only=True, map_location='cpu')
    if not torch.equal(values, models.random_prototypes(variant)):
        raise ValueError('Random bank no longer matches its predefined draw')
    return values, dict(prototype_bytes_sha256=models.prototype_digest(values),
        prototype_file=str(directory / 'prototypes.pt'), anchor_seed=models.ANCHOR_SEEDS[variant],
        generation='independent Gaussian then FP32 row L2 normalization; same bank both branches/allfolds',
        learned_checkpoint_parameters_used_for_fresh_training=False)


def verify_reference(bank, fold, provenance, logger, launch):
    from audio_deepfake_detection.lacf_moe.model import LACFMoE
    from scripts.lacf_moe.train import verify_completion as original_verify
    run = REFERENCE / fold / '1234'
    for rel, digest in provenance['semantic_reference_sha256'][fold].items():
        if core.checkpoint_digest(ROOT / rel) != digest:
            raise ValueError('Preserved semantic reference changed')
    done = original_verify(run, fold, expected_labels=core.labels_for(bank, fold))
    state = torch.load(run / 'best.pt', map_location='cpu', weights_only=True)
    fixed = state['model_state_dict']['backend.prototypes']
    model = LACFMoE(fixed).eval().cuda()
    model.load_state_dict(state['model_state_dict'], strict=True)
    scores, metrics, _ = core.score_sources(model, bank, fold, models.VARIANTS[0], 'cuda', logger)
    if metrics != state['source_dev']:
        raise ValueError('Semantic reference source metrics no longer reproduce')
    for domain in core.FOLDS[fold]['sources']:
        data = bank[domain, 'dev']
        _, saved = core.read_score_csv(run / f'source_dev_{domain}.csv', domain,
                                      expected_labels=core.labels_for(bank, fold)[domain])
        order = sorted(range(len(data.ids)), key=data.ids.__getitem__)
        if not torch.equal(scores[domain][order], torch.from_numpy(saved)):
            raise ValueError('Semantic reference source score reload differs')
    core.save_json(launch / 'semantic_reference_reuse.json', dict(
        reference=str(run), checkpoint_sha256=done['best_checkpoint_sha256'],
        full_source_reload_bit_exact=True, training_rerun=False, target_rescoring=False,
        semantic_reference_sha256=provenance['semantic_reference_sha256'][fold], target_access=False))
    del model, state, scores
    gc.collect(); torch.cuda.empty_cache()


def code_hashes():
    paths = {Path(m.__file__).resolve() for m in tuple(sys.modules.values())
             if getattr(m, '__file__', None) and Path(m.__file__).is_file()
             and Path(m.__file__).resolve().is_relative_to(ROOT) and Path(m.__file__).suffix == '.py'}
    paths.update(Path(__file__).parent.glob('*.py'))
    paths.update(Path(__file__).parent / n for n in ('all.sh', 'run.sh', 'README.md'))
    return {str(p.relative_to(ROOT)): core.checkpoint_digest(p) for p in sorted(paths)}


def prepare():
    importlib.import_module(__package__ + '.evaluate')
    if FAMILY.exists():
        raise FileExistsError('Existing random-anchor study preserved; no overwrite/retry')
    references = {}
    for fold in core.FOLDS:
        run = REFERENCE / fold / '1234'
        config = core.read(run / 'config.json')
        if config['model']['objective'] != models.OBJECTIVE or config['seed'] != 1234:
            raise ValueError('Reference must be the main BCE-only, seed1234 model')
        backend = config['model']['backend']
        if (backend['semantic_loss'] or backend['bonafide_loss']
                or backend['semantic_weight'] != 0 or backend['bonafide_weight'] != 0
                or backend['concepts'] != list(CONCEPTS) or backend['templates'] != list(TEMPLATES)):
            raise ValueError('Main reference anchor/loss configuration differs')
        done = core.read(run / 'training_complete.json')
        evaluation = REFERENCE / 'evaluations' / fold / '1234'
        edone = core.read(evaluation / 'evaluation_complete.json')
        if (done['best_checkpoint_sha256'] != core.checkpoint_digest(run / 'best.pt')
                or edone['checkpoint_sha256'] != done['best_checkpoint_sha256']
                or edone['metrics_sha256'] != core.checkpoint_digest(evaluation / 'metrics.json')):
            raise ValueError('Reference source/target checkpoint identities differ')
        paths = [run / name for name in ('best.pt', 'config.json', 'training_complete.json',
                 'metrics.json', 'routing.json', 'source_calibration.json', 'score_manifest.json')]
        paths += list(run.glob('source_dev_*.csv'))
        paths += [evaluation / name for name in ('metrics.json', 'evaluation_complete.json')]
        references[fold] = {str(path.relative_to(ROOT)): core.checkpoint_digest(path) for path in paths}
    p = dict(host=socket.gethostname(), study=models.STUDY, seed=1234,
        code_sha256=code_hashes(), cache=str(core.CACHE),
        cache_config_sha256=core.checkpoint_digest(core.CACHE / 'config.json'),
        cache_completion_sha256=core.checkpoint_digest(core.CACHE / 'complete.json'),
        cache_execution_sha256=core.checkpoint_digest(core.CACHE / 'execution_accelerated.json'),
        semantic_reference_sha256=references, expected_fits=12, objective=models.OBJECTIVE,
        target_evaluation_queued=True, assignments=GROUPS, target_access=False,
        variants=list(models.VARIANTS), anchor_seeds=models.ANCHOR_SEEDS,
        anchor_selection='predeclared three draws; all banks evaluated; no winner selection',
        training_seeds=[1234], comparison_limits='bank variability is not training-seed variability')
    LAUNCH.mkdir(parents=True, exist_ok=False)
    artifacts = {}
    for variant in models.VARIANTS:
        path = FAMILY / 'anchors' / variant; path.mkdir(parents=True, exist_ok=False)
        values = models.random_prototypes(variant)
        torch.save(values, path / 'prototypes.pt')
        core.save_json(path / 'bank.json', dict(variant=variant, anchor_seed=models.ANCHOR_SEEDS[variant],
            shape=[8,512], dtype='float32', prototypes_frozen=True,
            prototype_bytes_sha256=models.prototype_digest(values),
            generation='independent Gaussian N(0,1) coordinates then FP32 row L2 normalization once',
            row_norms=values.norm(dim=-1).tolist(), cosine_matrix=(values @ values.T).tolist(),
            same_bank_all_folds=True, same_bank_both_branches=True, selected_from_audio=False))
        for name in ('prototypes.pt', 'bank.json'):
            item = path / name; artifacts[str(item.relative_to(ROOT))] = core.checkpoint_digest(item)
    p['anchor_artifact_sha256'] = artifacts
    # The shared execution guard checks these tiny immutable input artifacts too.
    p['code_sha256'].update(artifacts)
    core.save_json(LAUNCH / 'provenance.json', p)
    for variant in models.VARIANTS: prototypes(variant, p)
    print('Prepared twelve fresh BCE-only random-anchor fits; evaluation queued', flush=True)


def wait_resources(provenance, *, additional_ram=0, workers=None):
    while True:
        core.guards(provenance)
        allowed = {v['pid'] for v in core.read(workers or LAUNCH / 'workers.json').values()}
        used, unknown = {}, []
        for line in subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,used_memory',
                '--format=csv,noheader,nounits'], text=True).splitlines():
            pid, memory = line.split(','); pid = int(pid)
            if pid not in allowed: unknown.append(pid)
            else: used[pid] = float(memory) * 1024**2
        free = int(subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free',
            '--format=csv,noheader,nounits', '-i', '0'], text=True).strip()) * 1024**2
        reserve = sum(max(0, 2 * 1024**3 - used.get(pid, 0)) for pid in allowed) + 2 * 1024**3
        if not unknown and free >= reserve and ram_available() >= additional_ram + 12 * 1024**3:
            return
        logging.info('WAIT resources: unknown GPU jobs=%s, additional RAM %.1fGiB', unknown, additional_ram/1024**3)
        time.sleep(15)


def worker(group):
    p = core.read(LAUNCH / 'provenance.json')
    if p['host'] != socket.gethostname(): raise ValueError('Prepare on execution host')
    worker_launch = LAUNCH / group; worker_launch.mkdir(exist_ok=False)
    core.save_json(worker_launch / 'started.json', dict(pid=os.getpid(),
        start_ticks=Path('/proc/self/stat').read_text().split()[21]))
    marker = core.read(core.CACHE / 'complete.json'); logger = logging.getLogger('bce_' + group)
    completed = []
    with controls():
        for fold in GROUPS[group]:
            launch = worker_launch / fold; launch.mkdir(exist_ok=False)
            core.save_json(launch / 'queue_status.json', dict(completed_fits=0, runs=[]))
            with (LAUNCH / 'cache_loading.lock').open('a') as lock:
                core.progress(launch, phase='waiting for cache allocation lock')
                fcntl.flock(lock, fcntl.LOCK_EX)
                wait_resources(p, additional_ram=required_cache_bytes(fold, marker) + 4 * 1024**3)
                core.progress(launch, phase='verifying/loading source train/dev cache')
                bank = {(d,s): load_split(core.CACHE,d,s,marker['splits'][d+'/'+s],core.DATA,logger=logger)
                        for d in core.FOLDS[fold]['sources'] for s in ('train','dev')}
                if any(not finite_features(ds.wavlm) or not finite_features(ds.clap) for ds in bank.values()):
                    raise ValueError('Nonfinite source cache')
                core.save_json(launch / 'cache_validation.json', dict(all_canonical_ids_payload_hashes_and_finiteness_verified=True,
                    fold=fold, target_access=False, splits={d+'/'+s:len(ds.labels) for (d,s),ds in bank.items()}))
            from scripts.experiments.lacf_moe_ablations.evaluate import runtime
            wait_resources(p); runtime()
            verify_reference(bank, fold, p, logger, launch)
            runs = []
            for variant in models.VARIANTS:
                fixed, evidence = prototypes(variant, p)
                current_bank = {**p, 'prototypes': evidence}
                wait_resources(p)
                core.progress(launch, phase='actual-source GPU preflight', fold=fold, variant=variant)
                proof = launch / ('source_validation_' + variant + '.json')
                report = core.preflight(bank, fixed, fold, variant, current_bank, 'cuda', logger)
                if report['losses']['semantic'] != 0 or report['losses']['bonafide'] != 0:
                    raise ValueError('Auxiliary loss enabled in BCE-only source preflight')
                core.save_json(proof, report)
                current = {**current_bank, 'source_validation_record':str(proof), 'source_validation_sha256':core.checkpoint_digest(proof)}
                run = FAMILY / (variant + '_' + models.NAMES[variant]) / fold / '1234'
                core.fit(bank, fixed, run, fold, variant, current, 'cuda', logger, launch=launch)
                verify_completion(run, fold, variant, core.labels_for(bank,fold))
                runs.append(dict(fold=fold,variant=variant,completion_sha256=core.checkpoint_digest(run/'training_complete.json')))
                core.progress(launch, phase='verified source fit complete', fold=fold, variant=variant, completed_fits=len(runs))
                path=launch/'queue_status.json';temp=path.with_suffix('.tmp')
                temp.write_text(json.dumps(dict(completed_fits=len(runs),runs=runs)));temp.replace(path)
                gc.collect();torch.cuda.empty_cache()
            core.save_json(launch/'complete.json',dict(fold=fold,completed_fits=3,runs=runs,target_access=False))
            completed.extend(runs);del bank;gc.collect();torch.cuda.empty_cache()
    core.save_json(worker_launch/'complete.json',dict(completed_fits=6,runs=completed,target_access=False))


def controller():
    p=core.read(LAUNCH/'provenance.json');core.guards(p)
    if p['host']!=socket.gethostname() or (LAUNCH/'started.json').exists():raise ValueError('Wrong host or prior attempt')
    if any((FAMILY/(v+'_'+models.NAMES[v])).exists() for v in models.VARIANTS):raise FileExistsError('Existing runs preserved')
    core.save_json(LAUNCH/'started.json',dict(pid=os.getpid(),start_ticks=Path('/proc/self/stat').read_text().split()[21]))
    children=[]
    for group in GROUPS:
        with (LAUNCH/(group+'.log')).open('x') as log:
            child=subprocess.Popen([sys.executable,'-u','-B','-m',__package__+'.train','worker','--group',group],stdout=log,stderr=subprocess.STDOUT,cwd=ROOT)
        children.append((group,child))
    core.save_json(LAUNCH/'workers.json',{g:dict(pid=c.pid) for g,c in children})
    failed=[]
    for group,child in children:
        code=child.wait();ok=code==0 and (LAUNCH/group/'complete.json').exists()
        core.save_json(LAUNCH/(group+'_exit.json'),dict(process_exit=code,verified_complete=ok,automatic_retry=False))
        if not ok:failed.append(group)
    if failed:raise RuntimeError('Failed source workers preserved: '+str(failed))
    core.guards(p);core.save_json(LAUNCH/'complete.json',dict(completed_fits=12,target_access=False))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=('prepare','run','worker'))
    parser.add_argument('--group',choices=GROUPS);args=parser.parse_args()
    torch.set_num_threads(2);logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s')
    if args.mode=='prepare':prepare()
    elif args.mode=='run':controller()
    elif args.group:worker(args.group)
    else:parser.error('worker requires --group')


if __name__=='__main__':main()
