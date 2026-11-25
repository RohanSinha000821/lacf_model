"""Eight fresh source-only4s fits: two/four experts, F1--F4, seed1234."""
from contextlib import contextmanager
import gc
import json
import logging
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

from audio_deepfake_detection.features.frozen_4s import load_source_split,verify_cache_header
from audio_deepfake_detection.lacf_moe.expert_counts import TwoExpertDetector,TWO_PARAMETERS,TWO_GROUPS
from audio_deepfake_detection.experiments.layer_fusion.four_experts import FourExpertDetector,TRAINABLE_PARAMETERS,GROUPS
from audio_deepfake_detection.protocol import checkpoint_digest,FOLDS
from scripts.feature_cache import train_heads_4s as core
from scripts.feature_cache.cache_4s import save_json

ROOT=Path(__file__).resolve().parents[2]
FAMILY=ROOT/'outputs/lacf_moe/4s'
LAUNCH=FAMILY/'expert_counts_launch'
MODELS={2:TwoExpertDetector,4:FourExpertDetector}
PARAMETERS={2:TWO_PARAMETERS,4:TRAINABLE_PARAMETERS}
GROUPS_BY_COUNT={2:TWO_GROUPS,4:GROUPS}
NAMES={2:'two_experts',4:'four_experts'}


def guards():
    for name,digest in json.loads((LAUNCH/'source_guards.json').read_text()).items():
        if checkpoint_digest(ROOT/name)!=digest:raise ValueError('Guarded source changed: '+name)

def progress(**status):save_json(LAUNCH/'progress.json',{'at_unix':time.time(),**status,'target_access':False},replace=True)


@contextmanager
def bindings(count):
    """Reuse the verified4s fit loop without editing other processes' sources."""
    if count not in MODELS:raise ValueError('Only two/four experts authorized')
    original_factory,original_recipe=core.factory,core.recipe
    def factory(name,prototypes):
        if name!='lacf_moe':raise ValueError('Only LACF-MoE source fitting authorized')
        return MODELS[count](prototypes)
    def recipe(name):
        if name!='lacf_moe':raise ValueError('Only LACF-MoE source fitting authorized')
        return {**original_recipe(name),'name':f'LACF-MoE ({count} experts,4s)',
            'trainable_parameters':PARAMETERS[count],'expert_count':count,
            'groups':[list(g)for g in GROUPS_BY_COUNT[count]],
            'comparison_limits':'Expert count, group boundaries and capacity change; all13layers remain inputs'}
    try:
        core.factory,core.recipe=factory,recipe
        yield core
    finally:core.factory,core.recipe=original_factory,original_recipe


def wait_resources(additional_bytes):
    needed=additional_bytes+12*1024**3
    while True:
        guards()
        available=next(int(x.split()[1])*1024 for x in Path('/proc/meminfo').read_text().splitlines()if x.startswith('MemAvailable:'))
        free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])*1024**2
        if available>=needed and free>=2*1024**3:return
        progress(phase='waiting for source-bank RAM/GPU headroom',additional_bank_bytes=additional_bytes,
            available_ram_bytes=available,required_ram_bytes=needed,free_gpu_bytes=free)
        logging.info('WAIT RAM%.2fGiB need%.2fGiB, GPU%.2fGiB; otherjobs preserved',available/1024**3,needed/1024**3,free/1024**3)
        time.sleep(30)


def main():
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s');guards()
    if (LAUNCH/'started.json').exists():raise FileExistsError('Previous queue preserved')
    for fold in FOLDS:
        for count in MODELS:
            if(FAMILY/NAMES[count]/fold/'1234').exists():raise FileExistsError('Previous fit preserved')
    cache_config,complete=verify_cache_header(core.CACHE)
    save_json(LAUNCH/'started.json',{'pid':os.getpid(),'at_unix':time.time(),'target_access':False})
    bank={};device_ready=False;finished=[]
    for fold,spec in FOLDS.items():
        expected={(d,s)for d in spec['sources']for s in ['train','dev']}
        for key in list(bank):
            if key not in expected:del bank[key]
        gc.collect()
        missing=expected-set(bank)
        needed=sum(complete['splits'][f'{d}/{s}']['records']*41984 for d,s in missing)
        progress(phase='waiting/loading current fold source cache',fold=fold,completed_fits=len(finished))
        wait_resources(needed)
        if not device_ready:
            torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
            if not torch.cuda.is_available()or not torch.cuda.is_bf16_supported():raise RuntimeError('CUDA BF16 required')
            torch.cuda.set_per_process_memory_fraction(1024**3/torch.cuda.get_device_properties(0).total_memory)
            device_ready=True
        for domain in spec['sources']:
            for split in ['train','dev']:
                if(domain,split)not in bank:
                    bank[domain,split]=load_source_split(core.CACHE,domain,split,core.DATA,logger=logging.getLogger(__name__))
        if set(bank)!=expected:raise ValueError('Excluded target entered source bank')
        prototypes=torch.from_numpy(np.load(core.CACHE/'prototypes.npy',allow_pickle=False))
        provenance={'cache':str(core.CACHE),'config_sha256':checkpoint_digest(core.CACHE/'config.json'),
            'completion_sha256':checkpoint_digest(core.CACHE/'complete.json')}
        for count in MODELS:
            guards();wait_resources(0)
            output=FAMILY/NAMES[count]/fold/'1234'
            progress(phase='source GPU proof then fresh fit',fold=fold,expert_count=count,completed_fits=len(finished))
            logging.info('START %s %s batch132 parameters%d; source-only',fold,NAMES[count],PARAMETERS[count])
            with bindings(count):done=core.fit(bank,prototypes,'lacf_moe',fold,1234,output,provenance,'cuda')
            if not done['full_source_scores_bit_exact']or not done['selected_checkpoint_reloaded_and_source_verified']:
                raise ValueError('Selected source reload failed')
            guards();finished.append({'fold':fold,'expert_count':count,'output':str(output),
                'completion_sha256':checkpoint_digest(output/'training_complete.json'),'best_epoch':done['best_epoch'],
                'final_epoch':done['final_epoch'],'source_macro_eer':done['best_macro_source_dev_eer']})
            save_json(LAUNCH/'status.json',{'completed_fits':len(finished),'runs':finished,'target_access':False},replace=True)
            gc.collect();torch.cuda.empty_cache()
    guards();save_json(LAUNCH/'complete.json',{'completed_fits':8,'runs':finished,'target_access':False})
    progress(phase='all eight source fits verified complete',completed_fits=8)


if __name__=='__main__':
    try:main()
    except Exception:
        if LAUNCH.is_dir():progress(phase='FAILED; stop without retry and preserve artifacts')
        logging.exception('Expert-count4s training stopped');raise
