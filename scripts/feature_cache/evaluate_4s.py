"""Matched centered4s WavLM-WA Base+ / three-expert LACF-MoE evaluation."""
import gc
import hashlib
import itertools
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
import torch

from audio_deepfake_detection.features.frozen_4s import (
    WAVLM_REVISION, CLAP_REVISION, crop_interval, load_source_split, verify_cache_header,
)
from audio_deepfake_detection.protocol import (
    FOLDS, canonical_score_labels, checkpoint_digest, read_dataset,
    verify_completed_run, load_score_manifest, save_score_manifest,
)
from audio_deepfake_detection.metrics import calibrate_source_scores, read_score_csv, write_score_csv
from audio_deepfake_detection.lacf.pretrained import load_local_model
from scripts.evaluate_scores import evaluate_run
from scripts.feature_cache.cache_4s import save_json, stream, pinned_files
from scripts.feature_cache.train_heads_4s import FAMILIES, recipe, factory
from scripts.feature_cache.evaluate_wavlm_full import verify_source_head, TARGET_COUNTS
from scripts.experiments.lacf_diagnostics.cache_diagnostics import encode_chunk

ROOT = Path(__file__).resolve().parents[2]
DATA = Path('/mnt/drive/audio-deepfake-cache')
SOURCE = ROOT/'outputs/frozen_features/4s'
CACHE = ROOT/'outputs/frozen_features/4s_targets'
LAUNCH = CACHE/'launch'
SCHEMA = 'frozen_audio_features_center4s_target_v1'
EVALUATIONS = {name: path/'evaluations_center4s' for name,path in FAMILIES.items()}


def read(path): return json.loads(Path(path).read_text())
def normalized(value): return json.loads(json.dumps(value))
def guards():
    for name,digest in read(LAUNCH/'source_guards.json').items():
        if checkpoint_digest(ROOT/name)!=digest: raise ValueError('Source changed: '+name)
def progress(**status):
    save_json(LAUNCH/'progress.json',{'at_unix':time.time(),**status},replace=True)


def wait_training():
    """CPU-only dependency wait; failed producers never unlock evaluation."""
    while True:
        guards();pending=[]
        for fold in FOLDS:
            launch=FAMILIES['lacf_moe']/fold/'launch'
            if (launch/'exit.json').exists():
                if read(launch/'exit.json').get('verified_complete') is not True:
                    raise RuntimeError('MoE producer failed: '+fold)
            else:
                pid=read(launch/'started.json')['pid']
                try: os.kill(pid,0)
                except ProcessLookupError: raise RuntimeError('MoE producer disappeared: '+fold)
                pending.append(fold)
        if not pending: return
        progress(phase='waiting for verified four-second MoE source fits',pending=pending,target_access=False)
        logging.info('WAIT MoE source fits: %s',','.join(pending));time.sleep(30)


def verify_training(name,fold):
    run=FAMILIES[name]/fold/'1234';done,digest=verify_completed_run(run,fold,1234)
    config=read(run/'config.json');verify_cache_header(SOURCE)
    if (done.get('target_access') is not False or not done.get('full_source_scores_bit_exact')
            or not done.get('selected_checkpoint_reloaded_and_source_verified')
            or done['best_checkpoint_sha256']!=digest or config.get('fold')!=fold
            or config.get('seed')!=1234 or config.get('sources')!=list(FOLDS[fold]['sources'])
            or config.get('excluded_target')!=FOLDS[fold]['target']):
        raise ValueError('Completed source-fold identity changed')
    for key,value in recipe(name).items():
        if config.get(key)!=normalized(value): raise ValueError('Training recipe changed: '+key)
    for filename,key in [('config.json','config_sha256'),('source_calibration.json','source_calibration_sha256')]:
        if checkpoint_digest(run/filename)!=done[key]: raise ValueError('Training artifact changed')
    expected={'cache':str(SOURCE),'config_sha256':checkpoint_digest(SOURCE/'config.json'),
              'completion_sha256':checkpoint_digest(SOURCE/'complete.json')}
    if config.get('cache_provenance')!=expected or done.get('cache_provenance')!=expected:
        raise ValueError('Wrong four-second source bank')
    names={f'source_dev_{d}.csv' for d in FOLDS[fold]['sources']}
    if set(done['source_scores_sha256'])!=names: raise ValueError('Wrong source exports')
    source={}
    for domain in FOLDS[fold]['sources']:
        filename=f'source_dev_{domain}.csv'
        if checkpoint_digest(run/filename)!=done['source_scores_sha256'][filename]: raise ValueError('Source score changed')
        source[domain]=read_score_csv(run/filename,domain,expected_labels=canonical_score_labels(domain,'dev',DATA))
    calibration=calibrate_source_scores(source)
    if calibration!=read(run/'source_calibration.json') or abs(calibration['source_dev']['macro_eer']-done['best_macro_source_dev_eer'])>1e-12:
        raise ValueError('Frozen source calibration changed')
    checkpoint=torch.load(run/'best.pt',map_location='cpu',weights_only=True)
    if (normalized(checkpoint['config'])!=config or checkpoint['epoch']!=done['best_epoch']
            or checkpoint['fold']!=fold or checkpoint['seed']!=1234
            or checkpoint['source_dev']['macro_eer']!=done['best_macro_source_dev_eer']):
        raise ValueError('Checkpoint metadata changed')
    prototypes=torch.from_numpy(np.load(SOURCE/'prototypes.npy',allow_pickle=False))
    model=factory(name,prototypes).eval()
    if normalized(model.configuration())!=config['model']: raise ValueError('Architecture changed')
    model.load_state_dict(checkpoint['model_state_dict'],strict=True)
    model.requires_grad_(False)
    return model,config,done


def check_encoders(model,collator,revisions,bank):
    config,_=verify_cache_header(SOURCE)
    if revisions['wavlm_revision']!=WAVLM_REVISION or revisions['clap_revision']!=CLAP_REVISION:
        raise ValueError('Loaded encoder revision changed')
    if normalized(collator.configuration())!=config['processors']:
        raise ValueError('Processor or common-interval policy changed')
    if not np.array_equal(model.prototypes.detach().cpu().numpy(),np.load(SOURCE/'prototypes.npy',allow_pickle=False)):
        raise ValueError('Concept bank changed')
    if any(p.requires_grad for encoder in [model.wavlm,model.clap] for p in encoder.parameters()):
        raise ValueError('Frozen encoders required')
    checks=[]
    for domain in ['asv2019','asv5','cfad','speechfake']:
        ds=bank[domain,'dev'];n=min(512,len(ds.ids))
        prepared=list(stream(ds.records[:n],[f'{domain}/dev/{x}' for x in ds.ids[:n]],collator,training=False,workers=0))
        a=encode_chunk(model,prepared,16,16);b=encode_chunk(model,prepared,16,16)
        if (not np.array_equal(a['wavlm_layers'],ds.wavlm[:n].numpy())
                or not np.array_equal(a['clap_projected'],ds.clap[:n].numpy())
                or any(not np.array_equal(a[k],b[k])for k in a)):
            raise ValueError('Actual source encoder/cache parity failed: '+domain)
        checks.append({'domain':domain,'records':n,'both_raw_features_bit_exact':True,'repeat_bit_exact':True})
    proof={'passed':True,'target_access':False,'checks':checks,'encoder_batch':16,
           'peak_reserved_bytes':torch.cuda.max_memory_reserved(),
           'scope':'first512 centered source-dev recordings per domain; bounded parity',
           'source_config_sha256':checkpoint_digest(SOURCE/'config.json')}
    save_json(LAUNCH/'encoder_source_validation.json',proof)
    return proof


def write_chunk(directory,index,prepared,arrays):
    for row in prepared:
        interval=list(crop_interval(row['frames'],row['rate'],row['id'],training=False))
        if row['intervals']!=[interval] or len(row.get('view_rows',[]))!=1:
            raise ValueError('Expected one common centered4s interval')
    destination=directory/f'chunk_{index:05d}';temporary=directory/f'chunk_{index:05d}.partial'
    if destination.exists() or temporary.exists(): raise FileExistsError('Preserve prior cache shard')
    temporary.mkdir()
    for name,shape in [('wavlm_layers',(len(prepared),13,768)),('clap_projected',(len(prepared),512))]:
        array=arrays[name]
        if array.dtype!=np.float32 or array.shape!=shape or not np.isfinite(array).all(): raise ValueError('Invalid target features')
        with (temporary/f'{name}.npy').open('xb')as f: np.save(f,array,allow_pickle=False)
    save_json(temporary/'records.json',[{**{k:v for k,v in r.items()if k!='views'},'view_rows':[i]} for i,r in enumerate(prepared)])
    save_json(temporary/'complete.json',{'records':len(prepared),'files_sha256':{
        name:checkpoint_digest(temporary/name)for name in ['wavlm_layers.npy','clap_projected.npy','records.json']}})
    temporary.rename(destination)
    return {'path':destination.name,'records':len(prepared),'completion_sha256':checkpoint_digest(destination/'complete.json')}


def extract_target(fold,model,collator,validation):
    if not validation.get('passed'): raise ValueError('Source gate failed; target remains unopened')
    guards();spec=FOLDS[fold];domain,split=spec['target'],spec['target_split'];directory=CACHE/domain/split
    if directory.exists(): raise FileExistsError('Prior target cache preserved')
    records=read_dataset(domain,split,DATA);expected=canonical_score_labels(domain,split,DATA,records=records)
    if len(expected)!=TARGET_COUNTS[fold]: raise ValueError('Target count changed')
    ids=list(expected);directory.mkdir(parents=True)
    save_json(directory/'config.json',{'schema':SCHEMA,'domain':domain,'split':split,'segment_seconds':4,
        'input_policy':'one centered common interval up to4s; short recordings retained',
        'wavlm_revision':WAVLM_REVISION,'clap_revision':CLAP_REVISION,'encoder_batch':16,
        'workers':16,'prefetch':2,'pin_memory':True,'source_config_sha256':checkpoint_digest(SOURCE/'config.json'),
        'encoder_source_validation_sha256':checkpoint_digest(LAUNCH/'encoder_source_validation.json'),
        'precision':'BF16 encoders; FP32 normalization/pooling/storage'})
    loader=stream(records,[f'{domain}/{split}/{x}'for x in ids],collator,training=False,workers=16)
    iterator=iter(loader);offset=0;chunks=[];started=time.monotonic()
    while prepared:=list(itertools.islice(iterator,512)):
        guards()
        for i,row in enumerate(prepared):
            j=offset+i
            if (row['index'],row['id'],row['label'])!=(j,f'{domain}/{split}/{ids[j]}',expected[ids[j]]):
                raise ValueError('Canonical target identity changed')
        arrays=encode_chunk(model,prepared,16,16);chunks.append(write_chunk(directory,len(chunks),prepared,arrays))
        offset+=len(prepared);elapsed=time.monotonic()-started
        progress(phase='extracting matched centered4s target features',fold=fold,done=offset,total=len(ids),
            recordings_per_second=offset/elapsed,estimated_remaining_hours=(len(ids)-offset)*elapsed/offset/3600,target_access=True)
        logging.info('%s CENTER4S %d/%d | %.2f recordings/s',fold,offset,len(ids),offset/elapsed)
    if offset!=len(ids): raise ValueError('Incomplete target cache')
    save_json(directory/'complete.json',{'schema':SCHEMA,'records':offset,'chunks':chunks,
        'config_sha256':checkpoint_digest(directory/'config.json'),
        'canonical_ids_labels_sha256':hashlib.sha256(json.dumps(list(expected.items())).encode()).hexdigest()})
    del loader,iterator;gc.collect()
    return directory


def iter_target(directory,data_root=DATA):
    directory=Path(directory);config=read(directory/'config.json');done=read(directory/'complete.json')
    if (config.get('schema')!=SCHEMA or done.get('schema')!=SCHEMA or config.get('segment_seconds')!=4
            or config.get('wavlm_revision')!=WAVLM_REVISION or config.get('clap_revision')!=CLAP_REVISION
            or config.get('encoder_batch')!=16 or config.get('source_config_sha256')!=checkpoint_digest(SOURCE/'config.json')
            or done['config_sha256']!=checkpoint_digest(directory/'config.json')):
        raise ValueError('Wrong centered4s target cache')
    domain,split=config['domain'],config['split']
    if not any((domain,split)==(r['target'],r['target_split'])for r in FOLDS.values()): raise ValueError('Wrong target partition')
    expected=canonical_score_labels(domain,split,data_root);ids=list(expected)
    member=hashlib.sha256(json.dumps(list(expected.items())).encode()).hexdigest()
    if done['records']!=len(ids) or done['canonical_ids_labels_sha256']!=member: raise ValueError('Target membership changed')
    offset=0
    for index,chunk in enumerate(done['chunks']):
        if chunk['path']!=f'chunk_{index:05d}': raise ValueError('Wrong shard order')
        folder=directory/chunk['path']
        if checkpoint_digest(folder/'complete.json')!=chunk['completion_sha256']: raise ValueError('Shard marker changed')
        marker=read(folder/'complete.json')
        if set(marker['files_sha256'])!={'wavlm_layers.npy','clap_projected.npy','records.json'}: raise ValueError('Wrong feature payloads')
        for filename,digest in marker['files_sha256'].items():
            if checkpoint_digest(folder/filename)!=digest: raise ValueError('Target payload changed')
        metadata=read(folder/'records.json');n=len(metadata)
        if n!=chunk['records'] or n!=marker['records']: raise ValueError('Wrong target row count')
        for i,row in enumerate(metadata):
            j=offset+i
            if (j>=len(ids) or row['index']!=j or row['id']!=f'{domain}/{split}/{ids[j]}'
                    or row['label']!=expected[ids[j]] or row['view_rows']!=[i]
                    or row['intervals']!=[list(crop_interval(row['frames'],row['rate'],row['id'],training=False))]):
                raise ValueError('Wrong centered crop or canonical row')
        arrays={k:np.load(folder/f'{k}.npy',allow_pickle=False)for k in ['wavlm_layers','clap_projected']}
        for key,shape in [('wavlm_layers',(n,13,768)),('clap_projected',(n,512))]:
            if arrays[key].dtype!=np.float32 or arrays[key].shape!=shape or not np.isfinite(arrays[key]).all(): raise ValueError('Invalid target arrays')
        yield ids[offset:offset+n],arrays
        offset+=n
    if offset!=len(ids): raise ValueError('Incomplete target features')


@torch.inference_mode()
def score_arrays(model,arrays,config,device):
    values=[];names={'wavlm':'wavlm_layers'}
    if config['inputs']=='concat': names['clap']='clap_projected'
    tensors={k:torch.from_numpy(arrays[v])for k,v in names.items()}
    if torch.device(device).type=='cuda': tensors={k:v.pin_memory()for k,v in tensors.items()}
    n=len(arrays['wavlm_layers'])
    for start in range(0,n,config['batch_size']):
        batch={k:v[start:start+config['batch_size']].to(device,non_blocking=True)for k,v in tensors.items()}
        with torch.autocast(torch.device(device).type,dtype=torch.bfloat16): scores=model(batch)['logit']
        if scores.dtype!=torch.bfloat16 or not torch.isfinite(scores).all(): raise ValueError('Actual finite BF16 scores required')
        values.append(scores.float().cpu())
    return torch.cat(values).numpy()


def evaluate_case(name,fold,job,directory,*,device='cuda',bootstrap_resamples=1000):
    model,config,done,validation=job
    if not validation.get('passed'): raise ValueError('Source gate failed; no target access')
    run=FAMILIES[name]/fold/'1234';output=EVALUATIONS[name]/fold/'1234'
    output.mkdir(parents=True,exist_ok=False)
    for filename in ['best.pt','config.json','training_complete.json','source_calibration.json','source_metrics.json']:
        shutil.copy2(run/filename,output/filename)
    save_json(output/'source_validation.json',validation)
    inference={'train_input':'one fixed random common up-to4s interval','source_dev_input':'centered up-to4s',
        'target_input':'one centered common interval up to4s; short recordings retained','encoder_batch':16,
        'head_batch':config['batch_size'],'precision':config['precision'],'matched_duration_for_both_models':True,
        'exploratory_after_prior_target_exposure':True,'no_target_tuning':True}
    save_json(output/'evaluation_config.json',{'fold':fold,'seed':1234,'training_run':str(run),'inference':inference,
        'target_cache':str(directory),'bootstrap_resamples':bootstrap_resamples,'bootstrap_seed':2026})
    manifest=load_score_manifest(output,fold,1234,done['best_checkpoint_sha256'],create=True)
    manifest.update(model_family=name+'_center4s',inference=inference,
        source_validation_sha256=checkpoint_digest(output/'source_validation.json'),
        scorer_sha256={'exporter':checkpoint_digest(Path(__file__))})
    for domain in FOLDS[fold]['sources']:
        filename=f'source_dev_{domain}.csv';shutil.copy2(run/filename,output/filename)
        manifest['score_sha256'][filename]=checkpoint_digest(output/filename)
    spec=FOLDS[fold];expected=canonical_score_labels(spec['target'],spec['target_split'],DATA)
    def rows():
        for ids,arrays in iter_target(directory,DATA):
            for identifier,score in zip(ids,score_arrays(model,arrays,config,device)):
                yield identifier,spec['target'],expected[identifier],float(score)
    write_score_csv(output/'target_scores.csv',rows())
    read_score_csv(output/'target_scores.csv',spec['target'],expected_labels=expected)
    manifest['score_sha256']['target_scores.csv']=checkpoint_digest(output/'target_scores.csv')
    manifest['target_features_sha256']=checkpoint_digest(directory/'complete.json');save_score_manifest(output,manifest)
    guards();progress(phase='metrics and1000bootstrap',model=name,fold=fold,target_access=True)
    report=evaluate_run(output,fold,seed=1234,source_data_root=DATA,target_data_root=DATA,bootstrap_resamples=bootstrap_resamples)
    save_json(output/'evaluation_complete.json',{'fold':fold,'seed':1234,'checkpoint_sha256':done['best_checkpoint_sha256'],
        'metrics_sha256':checkpoint_digest(output/'metrics.json'),'score_sha256':manifest['score_sha256'],
        'source_validation_sha256':checkpoint_digest(output/'source_validation.json'),
        'target_features_sha256':manifest['target_features_sha256'],'input_policy':'matched centered4s',
        'no_target_tuning':True,'source_selected_checkpoint_only':True})
    logging.info('COMPLETE %s %s EER%.4f%% AUROC%.6f',name,fold,100*report['target']['eer'],report['target']['auroc'])


def main():
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s');guards()
    if (LAUNCH/'started.json').exists(): raise FileExistsError('Prior queue preserved')
    save_json(LAUNCH/'started.json',{'pid':os.getpid(),'at_unix':time.time(),'target_access':False})
    wait_training()
    for name in FAMILIES:
        for fold in FOLDS:
            if(EVALUATIONS[name]/fold/'1234').exists(): raise FileExistsError('Prior evaluation preserved')
    while True:
        guards()
        free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])*1024**2
        available=next(int(x.split()[1])*1024 for x in Path('/proc/meminfo').read_text().splitlines()if x.startswith('MemAvailable:'))
        if free>=4*1024**3 and available>=25*1024**3: break
        progress(phase='waiting for GPU/RAM headroom',free_gpu_bytes=free,available_ram_bytes=available,target_access=False);time.sleep(30)
    if shutil.disk_usage(ROOT).free<60*10**9: raise RuntimeError('Need60GBfree to retain target features')
    torch.set_num_threads(2);torch.manual_seed(1234);np.random.seed(1234)
    torch.backends.nnpack.set_flags(False);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    if not torch.cuda.is_available()or not torch.cuda.is_bf16_supported(): raise RuntimeError('CUDA BF16 required')
    torch.cuda.set_per_process_memory_fraction(3*1024**3/torch.cuda.get_device_properties(0).total_memory)
    weights=pinned_files();config,_=verify_cache_header(SOURCE)
    if weights!=config['pretrained_local_files']: raise ValueError('Pinned weight bytes changed')
    bank={};jobs={}
    for name in FAMILIES:
        for fold in FOLDS:
            model,config,done=verify_training(name,fold)
            for domain in FOLDS[fold]['sources']:
                if(domain,'dev')not in bank: bank[domain,'dev']=load_source_split(SOURCE,domain,'dev',DATA,logger=logging.getLogger(__name__))
            model=model.cuda();validation=verify_source_head(model,FAMILIES[name]/fold/'1234',fold,config,bank,'cuda')
            save_json(LAUNCH/f'source_validation_{name}_{fold}.json',validation)
            jobs[name,fold]=(model,config,done,validation)
    model,collator,revisions=load_local_model(segment_seconds=4);model=model.cuda().eval()
    proof=check_encoders(model,collator,revisions,bank)
    del bank;gc.collect();torch.cuda.empty_cache()
    for fold in FOLDS:
        guards();directory=extract_target(fold,model,collator,proof)
        for name in FAMILIES: evaluate_case(name,fold,jobs[name,fold],directory)
    guards();progress(phase='all eight matched centered4s evaluations complete',target_access=True)


if __name__=='__main__':
    try: main()
    except Exception:
        if LAUNCH.is_dir(): progress(phase='FAILED; preserve outputs and stop without retry',target_access='see prior progress')
        logging.exception('Matched4s evaluation stopped');raise
