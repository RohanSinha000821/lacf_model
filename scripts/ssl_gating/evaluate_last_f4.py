"""Native completed SSL-last F4 evaluation; preserve all training artifacts."""

import copy
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

import torch

from audio_deepfake_detection.metrics import evaluate_transfer, read_score_csv, write_score_csv
from audio_deepfake_detection.protocol import (
    FOLDS, canonical_score_labels, checkpoint_digest, read_dataset, save_score_manifest,
    verify_completed_run, verify_source_macro,
)
from audio_deepfake_detection.sota.ssl_gating_last import FullAudioDataset, make_eval_loader
from audio_deepfake_detection.sota.ssl_gating_last import LAST_MODEL_CONFIG, RUN_FAMILY, TRAINABLE_PARAMETERS
from scripts.ssl_gating.evaluation import score_rows, verified_sources, verify_run_config, verify_source_parity
from scripts.ssl_gating.resume_last_f4 import RecoveryLastSSLFeatureGating, SAFE_ALLOCATOR, SAFE_SPLIT_MB
from scripts.ssl_gating.train_last_f4 import configure_numerics, verify_pretrained
from scripts.ssl_gating.training import write_json

ROOT = Path(__file__).resolve().parents[2]
TRAIN = ROOT / 'outputs/ssl_gating_last/f4/1234'
OUT = ROOT / 'outputs/ssl_gating_last/evaluations/f4/1234'
LAUNCH = ROOT / 'outputs/ssl_gating_last/f4/evaluation'
PREPARATION = TRAIN.parent / 'launch_corrected'
RECOVERY = TRAIN.parent / 'recovery_20261215'
DATA = Path('/mnt/drive/audio-deepfake-cache')


def check_guards():
    for name, digest in json.loads((LAUNCH / 'source_guards.json').read_text()).items():
        if checkpoint_digest(ROOT / name) != digest:
            raise RuntimeError('Evaluation/preserved runtime changed: ' + name)


def verify_checkpoint(state, done):
    c = state['config']; fold = FOLDS['f4']
    required = dict(fold='f4', seed=1234, run_name=RUN_FAMILY, model_name='SSLFeatureGating',
        model_config=LAST_MODEL_CONFIG, precision='BF16_autocast_FP32_pooling_losses_scores',
        trainable_parameters=TRAINABLE_PARAMETERS, total_parameters=318083586,
        target_domain=fold['target'], target_access=False, train_max_seconds=20, eval_batch_size=1,
        batch_size=24, learning_rate=3e-6, weight_decay=1e-4, optimizer='Adam', scheduler='constant',
        maximum_epochs=10, patience=3, loss='weighted_CE_0.9_0.1_plus_CKA_coefficient1',
        selection='strict_equal_domain_macro_source_dev_eer_ties_earlier',
        deterministic_algorithms=True, cublas_workspace=':4096:8', allocator='max_split_size_mb:128',
        torch=str(torch.__version__), cuda=torch.version.cuda, transformers=__import__('transformers').__version__)
    if (any(c.get(k) != v for k, v in required.items())
            or tuple(c['sources']) != fold['sources'] or state['fold'] != 'f4'
            or state['epoch'] != done['best_epoch'] or done.get('target_access') is not False
            or done.get('selected_checkpoint_reloaded_and_source_verified') is not True):
        raise ValueError('SSL-last F4 checkpoint identity/recipe/source verification differs')
    verify_source_macro(state['macro_dev_eer'], done['best_macro_source_dev_eer'])


def verify_producer(exit_record, complete_record, completion_sha256):
    if (exit_record.get('trainer_exit') != 0 or exit_record.get('verified_complete') is not True
            or exit_record.get('target_access') is not False
            or complete_record.get('target_access') is not False
            or complete_record.get('training_completion_sha256') != completion_sha256):
        raise ValueError('Successful hash-bound F4 recovery producer required')


def verify_inputs():
    for name, digest in json.loads((LAUNCH / 'input_sha256.json').read_text()).items():
        if checkpoint_digest(ROOT / name) != digest:
            raise ValueError('Launch-bound training/evidence artifact changed: ' + name)


def source_gate():
    check_guards(); verify_inputs()
    verify_producer(json.loads((RECOVERY/'exit.json').read_text()),
                    json.loads((RECOVERY/'complete.json').read_text()),
                    checkpoint_digest(TRAIN/'training_complete.json'))
    recovery = json.loads((RECOVERY/'proof.json').read_text())
    if (recovery.get('passed') is not True or recovery.get('target_access') is not False
            or recovery.get('original_checkpoint_sha256') != checkpoint_digest(RECOVERY/'original_recovery.pt')
            or recovery.get('config_sha256') != checkpoint_digest(TRAIN/'config.json')):
        raise ValueError('Historical recovery identity/proof changed')
    for name,digest in recovery['recovery_source_sha256'].items():
        if checkpoint_digest(ROOT/name) != digest:
            raise ValueError('Recovered training runtime changed: '+name)
    for name,digest in recovery['evidence_sha256'].items():
        if checkpoint_digest(RECOVERY/name) != digest:
            raise ValueError('Recovery source validation evidence changed: '+name)
    done, digest = verify_completed_run(TRAIN, 'f4', 1234)
    if digest != done['best_checkpoint_sha256']:
        raise ValueError('Selected checkpoint hash changed')
    for filename, key in [('source_validation.json','source_validation_sha256'),
                          ('score_manifest.json','score_manifest_sha256')]:
        if checkpoint_digest(TRAIN/filename) != done[key]:
            raise ValueError('Training verification artifact changed: '+filename)
    validation = json.loads((TRAIN/'source_validation.json').read_text())
    if (validation.get('all_selected_source_scores_reloaded_bit_exact') is not True
            or validation.get('canonical_ids_labels_verified') is not True
            or validation.get('exact_exported_source_calibration') is not True
            or validation.get('target_access') is not False
            or validation.get('checkpoint_sha256') != digest
            or validation.get('source_scores_sha256') != done['source_scores_sha256']):
        raise ValueError('Completed ALL-source reload/export proof required')
    state = torch.load(TRAIN/'best.pt', map_location='cpu', weights_only=True)
    verify_checkpoint(state, done); config = state['config']
    current = {name: checkpoint_digest(ROOT/name) for name in config['source_sha256']}
    verify_run_config(config, json.loads((TRAIN/'config.json').read_text()), current)
    for filename,key in [('readiness.json','readiness_sha256'),('source_validation.json','source_validation_sha256')]:
        if checkpoint_digest(PREPARATION/filename) != config[key]:
            raise ValueError('Training source preparation changed: '+filename)
    ready = json.loads((PREPARATION/'readiness.json').read_text()); verify_pretrained(ready)
    sources, records = verified_sources(TRAIN, done, config, DATA)
    return done, digest, state, config, ready, sources, records


def wait_for_resources():
    peer = json.loads((ROOT/'outputs/rawgat_st/f4/launch/training_producer.json').read_text())
    while True:
        check_guards()
        processes = {}
        for line in subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory',
                                              '--format=csv,noheader,nounits'],text=True).splitlines():
            pid, used = line.split(','); processes[int(pid)] = float(used)/1024
        stat = Path(f"/proc/{peer['pid']}/stat")
        alive = stat.exists() and stat.read_text().split()[21] == peer['proc_start_ticks']
        unknown = set(processes) - ({peer['pid']} if alive else set())
        free = float(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free',
                    '--format=csv,noheader,nounits'],text=True).strip())/1024
        required = 10 + (max(0,17-processes.get(peer['pid'],0)) if alive else 0) + 2
        ram = next(int(line.split()[1])/1024**2 for line in Path('/proc/meminfo').read_text().splitlines()
                   if line.startswith('MemAvailable:'))
        status = dict(status='waiting_for_resources', free_gpu_gib=free, required_gpu_gib=required,
                      available_ram_gib=ram, unknown_gpu_pids=sorted(unknown), target_access=False)
        write_json(LAUNCH/'progress.json',status)
        if not unknown and free >= required and ram >= 12:
            write_json(LAUNCH/'resource_release.json',status); return
        print('WAIT resources',status,flush=True); time.sleep(30)


def checked_target_rows(model, loader, records):
    start = last = time.monotonic()
    for count,row in enumerate(score_rows(model,loader,records,'asv2019',DATA,torch.device('cuda')),1):
        now = time.monotonic()
        if now-last >= 30 or count == len(records):
            check_guards(); rate = count/max(now-start,1e-6)
            write_json(LAUNCH/'progress.json',dict(status='target_scoring',recordings=count,
                total=len(records),audio_per_second=rate,eta_minutes=(len(records)-count)/rate/60,target_access=True))
            print(f'TARGET {count}/{len(records)} audio/s={rate:.2f} ETAmin={(len(records)-count)/rate/60:.1f}',flush=True)
            last = now
        yield row


def main():
    with (LAUNCH/'evaluation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if OUT.exists() or (LAUNCH/'started.json').exists():
            raise FileExistsError('Existing F4 evaluation preserved; no automatic retry/overwrite')
        done,digest,state,config,ready,sources,records = source_gate()
        print(f'SOURCE CPU GATE PASSED: selected epoch{done["best_epoch"]}, source EER={100*done["best_macro_source_dev_eer"]:.6f}%',flush=True)
        # Resolve HF lazy imports before CUDA, then retain the trained precision.
        from transformers import Wav2Vec2Model
        wait_for_resources(); verify_inputs(); check_guards()
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError('Native CUDA BF16 required; no fallback')
        if os.environ.get('CUBLAS_WORKSPACE_CONFIG') != ':4096:8':
            raise RuntimeError('Deterministic training cuBLAS setting required')
        free,total = torch.cuda.mem_get_info()
        if free < 10*1024**3: raise RuntimeError('Insufficient GPU headroom')
        torch.cuda.set_per_process_memory_fraction(8*1024**3/total)
        configure_numerics()
        if total >= SAFE_SPLIT_MB*1024**2: raise RuntimeError('Allocator workaround requires smaller device')
        torch.cuda.memory._set_allocator_settings(SAFE_ALLOCATOR)
        if torch.cuda.memory._snapshot()['allocator_settings']['max_split_size'] != SAFE_SPLIT_MB*1024**2:
            raise RuntimeError('Allocator workaround not active')
        OUT.mkdir(parents=True,exist_ok=False)
        write_json(LAUNCH/'started.json',dict(status='source_gpu_parity',target_access=False))
        model = RecoveryLastSSLFeatureGating.from_frontend_config(copy.deepcopy(config['frontend_config']))
        model.load_state_dict(state['model_state_dict'],strict=True); del state
        model.cuda().eval(); torch.cuda.reset_peak_memory_stats()
        bounded = {d:[rows[i] for i in sorted({0,len(rows)//2,len(rows)-1})] for d,rows in records.items()}
        parity = []
        for domain,rows in bounded.items():
            for row in rows:
                parity += verify_source_parity(model,{domain:[row]},TRAIN,DATA,torch.device('cuda'))
        long_domain = 'speechfake'
        long_row = ready['long_dev_record']
        if not any(str(path) == str(long_row[0]) and label == long_row[1]
                   for path,label in records[long_domain]):
            raise ValueError('Long probe is not canonical F4 source development')
        parity += verify_source_parity(model,{long_domain:[ready['long_dev_record']]},TRAIN,DATA,torch.device('cuda'))
        check_guards(); verify_inputs()
        write_json(OUT/'source_validation.json',dict(checkpoint_sha256=digest,target_access=False,
            full_source_reload_verified_during_training=True,bounded_fresh_reload_parity=parity,
            source_calibration_sha256=done['source_calibration_sha256'],source_scores_sha256=done['source_scores_sha256'],
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved()))
        fold = FOLDS['f4']
        manifest = dict(model=RUN_FAMILY,fold='f4',seed=1234,checkpoint_sha256=digest,
            training_run=str(TRAIN),training_completion_sha256=checkpoint_digest(TRAIN/'training_complete.json'),
            source_score_paths={d:str(TRAIN/f'source_dev_{d}.csv') for d in fold['sources']},
            score_sha256=dict(done['source_scores_sha256']))
        save_score_manifest(OUT,manifest)
        print('SOURCE GPU PARITY PASSED: first/middle/tail and full long source; opening ASV2019 LA eval',flush=True)
        target = read_dataset(fold['target'],fold['target_split'],DATA)
        expected = canonical_score_labels(fold['target'],fold['target_split'],DATA,records=target)
        print(f'TARGET: {len(target):,} full recordings; batch1 BF16/FP32; workers4/prefetch2',flush=True)
        loader = make_eval_loader(FullAudioDataset(target),num_workers=4,prefetch_factor=2)
        write_score_csv(OUT/'target_scores.csv',checked_target_rows(model,loader,target))
        labels,scores = read_score_csv(OUT/'target_scores.csv',fold['target'],expected_labels=expected)
        manifest['score_sha256']['target_scores.csv'] = checkpoint_digest(OUT/'target_scores.csv')
        save_score_manifest(OUT,manifest); del model,loader; torch.cuda.empty_cache()
        write_json(LAUNCH/'progress.json',dict(status='metrics_and_1000_bootstrap',target_access=True))
        report = evaluate_transfer(sources,labels,scores,bootstrap_resamples=1000,bootstrap_seed=2026)
        report.update(model=RUN_FAMILY,fold='f4',seed=1234,sources=list(fold['sources']),
            target_domain=fold['target'],target_split=fold['target_split'],checkpoint_sha256=digest,
            checkpoint_epoch=done['best_epoch'],training_run=str(TRAIN),score_sha256=manifest['score_sha256'],
            precision=config['precision'],input_policy=LAST_MODEL_CONFIG['input_policy'],
            train_input_policy=LAST_MODEL_CONFIG['train_input_policy'],train_max_seconds=20,
            eval_batch_size=1,num_workers=4,prefetch_factor=2,gpu_allocator_budget_gib=8,
            effective_allocator=SAFE_ALLOCATOR,inactive_cache_cleanup_before_forward=True,
            source_exports_reused_after_completed_full_reload_and_hash_verification=True,
            evaluator_sha256=checkpoint_digest(Path(__file__)),comparison_wide_freeze_confirmed_by_operator=False)
        check_guards(); verify_inputs()
        write_json(OUT/'metrics.json',report)
        write_json(OUT/'evaluation_complete.json',dict(fold='f4',seed=1234,target_access=True,
            checkpoint_sha256=digest,metrics_sha256=checkpoint_digest(OUT/'metrics.json'),
            target_scores_sha256=checkpoint_digest(OUT/'target_scores.csv'),
            source_validation_sha256=checkpoint_digest(OUT/'source_validation.json'),
            score_manifest_sha256=checkpoint_digest(OUT/'score_manifest.json')))
        write_json(LAUNCH/'progress.json',dict(status='complete',target_access=True))
        print(f'COMPLETE EER={100*report["target"]["eer"]:.4f}% AUROC={report["target"]["auroc"]:.6f}',flush=True)


if __name__ == '__main__':
    main()
