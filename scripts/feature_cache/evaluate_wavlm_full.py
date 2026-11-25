"""Full-recording native evaluation of frozen Base+ heads trained on 4s features.

Keep centered4s source calibration fixed; save full-recording 13-layer target
features separately. No training, cropping, padding, skipped inputs or fallback.
"""
import gc
import hashlib
import itertools
import json
import logging
import os
from pathlib import Path
import shutil
import time

import numpy as np
import torch
from torch.utils.data import DataLoader,Dataset
from transformers import WavLMModel,Wav2Vec2FeatureExtractor

from audio_deepfake_detection.data import load_audio_segment,resample_audio
from audio_deepfake_detection.features.frozen_4s import (
    WAVLM_REVISION,SingleCropDataset,load_source_split,verify_cache_header,
)
from audio_deepfake_detection.lacf.precision import keep_normalization_fp32
from audio_deepfake_detection.lacf.data import _initialize_worker
from audio_deepfake_detection.lacf.diagnostic_cache import pooled_wavlm_layers
from audio_deepfake_detection.metrics import calibrate_source_scores,read_score_csv,write_score_csv
from audio_deepfake_detection.protocol import (
    FOLDS,canonical_score_labels,checkpoint_digest,read_dataset,utterance_id,
    verify_completed_run,load_score_manifest,save_score_manifest,
)
from audio_deepfake_detection.sota.wavlm_wa_frozen import FrozenWavLMBasePlusWA
from scripts.feature_cache.cache_4s import save_json
from scripts.feature_cache.train_heads_4s import recipe,score_sources
from scripts.evaluate_scores import evaluate_run

ROOT=Path(__file__).resolve().parents[2]
SOURCE_CACHE=ROOT/'outputs/frozen_features/4s'
FAMILY=ROOT/'outputs/wavlm_wa_frozen_base_plus/4s'
EVALUATIONS=FAMILY/'evaluations'
LAUNCH=EVALUATIONS/'launch'
TARGET_CACHE=ROOT/'outputs/frozen_features/wavlm_base_plus_full/targets'
DATA=Path('/mnt/drive/audio-deepfake-cache')
TARGET_COUNTS={'f1':346307,'f2':21000,'f3':680774,'f4':71237}
SCHEMA='frozen_wavlm_base_plus_full_recording_v1'


def read(path):return json.loads(Path(path).read_text())
def normalized(value):return json.loads(json.dumps(value))
def guards():
    for name,digest in read(LAUNCH/'source_guards.json').items():
        if checkpoint_digest(ROOT/name)!=digest:raise ValueError('Source changed: '+name)
def progress(**status):save_json(LAUNCH/'progress.json',{'at_unix':time.time(),**status},replace=True)


class WavLMRecordingDataset(Dataset):
    def __init__(self,records,identifiers,processor):
        if len(records)!=len(identifiers)or len(set(identifiers))!=len(identifiers):
            raise ValueError('Unique aligned canonical IDs required')
        self.records,self.ids,self.processor=records,identifiers,processor
    def __len__(self):return len(self.records)
    def __getitem__(self,index):
        path,label=self.records[index]
        if label not in (0,1):raise ValueError('Binary labels required')
        waveform,rate=load_audio_segment(path,seconds=None,random_crop=False)
        frames=len(waveform);waveform=resample_audio(waveform,rate,16000).float()
        if len(waveform)<400 or not torch.isfinite(waveform).all():
            raise ValueError('Invalid full recording; no input may be skipped')
        inputs=self.processor([waveform.numpy()],sampling_rate=16000,padding=True,
                              return_attention_mask=True,return_tensors='pt')
        if inputs['input_values'].shape[-1]!=len(waveform)or not inputs['attention_mask'].bool().all():
            raise ValueError('Full-recording input changed or was padded')
        return {'index':index,'id':self.ids[index],'label':label,'rate':rate,'frames':frames,
                'intervals':[[0,frames]],'resampled_samples':len(waveform),'wavlm':dict(inputs)}


def audio_loader(records,ids,processor,workers):
    return DataLoader(WavLMRecordingDataset(records,ids,processor),batch_size=None,
        num_workers=workers,pin_memory=True,worker_init_fn=_initialize_worker,
        generator=torch.Generator().manual_seed(1234),
        **({'prefetch_factor':2,'persistent_workers':True}if workers else{}))


@torch.inference_mode()
def score_array(model,array,device):
    if array.dtype!=np.float32 or array.ndim!=3 or array.shape[1:]!=(13,768)or not np.isfinite(array).all():
        raise ValueError('Invalid 13-layer frozen features')
    values=[]
    for start in range(0,len(array),96):
        inputs=torch.from_numpy(array[start:start+96]).to(device)
        with torch.autocast(torch.device(device).type,dtype=torch.bfloat16):out=model({'wavlm':inputs})['logit']
        if out.dtype!=torch.bfloat16 or not torch.isfinite(out).all():raise ValueError('Actual BF16 score required')
        values.append(out.float().cpu())
    return torch.cat(values).numpy()


def verify_training(run,fold):
    done,digest=verify_completed_run(run,fold,1234)
    config=read(run/'config.json');cache_config,cache_done=verify_cache_header(SOURCE_CACHE)
    if (not done.get('selected_checkpoint_reloaded_and_source_verified')or not done.get('full_source_scores_bit_exact')
            or done.get('target_access')is not False or done['best_checkpoint_sha256']!=digest
            or config.get('fold')!=fold or config.get('seed')!=1234
            or config.get('sources')!=list(FOLDS[fold]['sources'])or config.get('excluded_target')!=FOLDS[fold]['target']):
        raise ValueError('Completed frozen Base+ source-fold identity changed')
    for key,value in recipe('wavlm_wa').items():
        if config.get(key)!=normalized(value):raise ValueError('Training recipe changed: '+key)
    for name,key in [('config.json','config_sha256'),('source_calibration.json','source_calibration_sha256')]:
        if checkpoint_digest(run/name)!=done[key]:raise ValueError('Training artifact changed: '+name)
    expected={'cache':str(SOURCE_CACHE),'config_sha256':checkpoint_digest(SOURCE_CACHE/'config.json'),
              'completion_sha256':checkpoint_digest(SOURCE_CACHE/'complete.json')}
    if config.get('cache_provenance')!=expected or done.get('cache_provenance')!=expected:
        raise ValueError('Four-second training cache provenance differs')
    names={f'source_dev_{d}.csv'for d in FOLDS[fold]['sources']}
    if set(done['source_scores_sha256'])!=names:raise ValueError('Wrong source-score file set')
    source={}
    for domain in FOLDS[fold]['sources']:
        path=run/f'source_dev_{domain}.csv'
        if checkpoint_digest(path)!=done['source_scores_sha256'][path.name]:raise ValueError('Source scores changed')
        source[domain]=read_score_csv(path,domain,expected_labels=canonical_score_labels(domain,'dev',DATA))
    calibration=calibrate_source_scores(source)
    if calibration!=read(run/'source_calibration.json')or abs(calibration['source_dev']['macro_eer']-done['best_macro_source_dev_eer'])>1e-12:
        raise ValueError('Frozen source calibration changed')
    checkpoint=torch.load(run/'best.pt',map_location='cpu',weights_only=True)
    if (checkpoint['epoch']!=done['best_epoch']or checkpoint['fold']!=fold or checkpoint['seed']!=1234
            or checkpoint['config']!=config or checkpoint['source_dev']['macro_eer']!=done['best_macro_source_dev_eer']):
        raise ValueError('Selected checkpoint metadata changed')
    model=FrozenWavLMBasePlusWA().requires_grad_(False).eval()
    if normalized(model.configuration())!=config['model']:raise ValueError('Frozen WA architecture changed')
    model.load_state_dict(checkpoint['model_state_dict'],strict=True)
    return model,config,done


def verify_source_head(model,run,fold,config,bank,device):
    scores,metrics=score_sources(model,bank,fold,config,device,1234);checks=[]
    for domain in FOLDS[fold]['sources']:
        ds=bank[domain,'dev'];_,expected=read_score_csv(run/f'source_dev_{domain}.csv',domain,
            expected_labels=dict(zip(ds.ids,ds.labels.tolist())))
        order=sorted(range(len(ds.ids)),key=ds.ids.__getitem__)
        if not np.array_equal(scores[domain].numpy()[order],expected):
            raise ValueError('Fresh full-source selected scores differ; target remains unopened')
        checks.append({'domain':domain,'count':len(expected),'score_bit_exact':True})
    if metrics['macro_eer']!=read(run/'training_complete.json')['best_macro_source_dev_eer']:
        raise ValueError('Fresh source EER changed')
    return {'passed':True,'target_access':False,'checks':checks,'calibration_input':'centered up-to4s source dev; preserved',
            'checkpoint_sha256':checkpoint_digest(run/'best.pt')}


def load_encoder():
    config,_=verify_cache_header(SOURCE_CACHE)
    snapshot=Path('/home/ubuntu/.cache/huggingface/hub/models--microsoft--wavlm-base-plus/snapshots')/WAVLM_REVISION
    expected=config['pretrained_local_files']['models--microsoft--wavlm-base-plus']
    for name,digest in expected['files_sha256'].items():
        if checkpoint_digest(snapshot/name)!=digest:raise ValueError('Pinned WavLM file changed: '+name)
    encoder=WavLMModel.from_pretrained('microsoft/wavlm-base-plus',revision=WAVLM_REVISION,
        local_files_only=True,dtype=torch.float32)
    keep_normalization_fp32(encoder)
    encoder=encoder.requires_grad_(False).eval().cuda()
    processor=Wav2Vec2FeatureExtractor.from_pretrained('microsoft/wavlm-base-plus',revision=WAVLM_REVISION,local_files_only=True)
    if (encoder.config._commit_hash!=WAVLM_REVISION or normalized(processor.to_dict())!=config['processors']['wavlm']
            or processor.do_normalize or processor.sampling_rate!=16000):raise ValueError('Encoder/processor identity changed')
    return encoder,processor


def encoder_source_check(encoder,processor,bank):
    checks=[]
    for domain in ('asv2019','asv5','cfad','speechfake'):
        ds=bank[domain,'dev'];n=min(512,len(ds.ids));rows=[]
        for row in SingleCropDataset(ds.records[:n],[f'{domain}/dev/{s}'for s in ds.ids[:n]],training=False):
            waveform=row['views'][0][0]
            inp=processor([waveform.numpy()],sampling_rate=16000,padding=True,return_attention_mask=True,return_tensors='pt')
            rows.append(dict(inp))
        observed=np.empty((n,13,768),np.float32)
        lengths={}
        for i,row in enumerate(rows):lengths.setdefault(row['input_values'].shape[-1],[]).append(i)
        for indices in lengths.values():
            for start in range(0,len(indices),16):
                selected=indices[start:start+16]
                inputs={k:torch.cat([rows[i][k]for i in selected])for k in rows[selected[0]]}
                observed[selected]=pooled_wavlm_layers(encoder,inputs,'cuda')
        if not np.array_equal(observed,ds.wavlm[:n].numpy()):raise ValueError('Standalone encoder differs from source cache')
        checks.append({'domain':domain,'records':n,'raw_13_layers_bit_exact':True})
    # Existing source-only duration evidence supplies an actual long-audio stress
    # check. No target header/audio is consulted to choose this test.
    stress=read(ROOT/'docs/local/lacf_part2_20261008/source_checks.json')['splits']['speechfake/dev']['longest']
    if (stress[1],stress[2])not in bank['speechfake','dev'].records:raise ValueError('Stress input left canonical source dev')
    item=WavLMRecordingDataset([(stress[1],stress[2])],['source_longest'],processor)[0]
    torch.cuda.reset_peak_memory_stats();a=pooled_wavlm_layers(encoder,item['wavlm'],'cuda')
    b=pooled_wavlm_layers(encoder,item['wavlm'],'cuda')
    if not np.array_equal(a,b):raise ValueError('Full-recording source extraction is not repeatable')
    result={'passed':True,'target_access':False,'cache_checks':checks,'source_longest_seconds':stress[0],
        'source_longest_native_frames':item['frames'],'full_recording_repeat_bit_exact':True,
        'peak_reserved_GiB':torch.cuda.max_memory_reserved()/1024**3,
        'policy':'full unpadded batch1 target; centered4s cached source calibration preserved',
        'limitation':'bounded source stress is not a maximum target-length memory guarantee'}
    save_json(LAUNCH/'encoder_source_validation.json',result)
    return result


def write_target_chunk(directory,index,prepared,array):
    if array.shape!=(len(prepared),13,768)or array.dtype!=np.float32 or not np.isfinite(array).all():
        raise ValueError('Invalid full-recording features')
    if any(row['intervals']!=[[0,row['frames']]]for row in prepared):raise ValueError('Target audio was cropped')
    chunk=directory/f'chunk_{index:05d}';temporary=directory/f'chunk_{index:05d}.partial';temporary.mkdir()
    with (temporary/'wavlm_layers.npy').open('xb')as f:np.save(f,array,allow_pickle=False)
    save_json(temporary/'records.json',[{k:v for k,v in row.items()if k!='wavlm'}for row in prepared])
    save_json(temporary/'complete.json',{'records':len(prepared),'files_sha256':{
        name:checkpoint_digest(temporary/name)for name in ['wavlm_layers.npy','records.json']}})
    if chunk.exists():raise FileExistsError('Existing full-recording cache preserved')
    temporary.rename(chunk)
    return {'path':chunk.name,'records':len(prepared),'completion_sha256':checkpoint_digest(chunk/'complete.json')}


def target_features(fold,encoder,processor,validation):
    if not validation.get('passed'):raise ValueError('Source gate failed; no target access')
    guards();spec=FOLDS[fold];domain,split=spec['target'],spec['target_split']
    destination=TARGET_CACHE/domain/split
    if destination.exists():raise FileExistsError('Existing full-recording cache preserved; no retry/overwrite')
    records=read_dataset(domain,split,DATA);expected=canonical_score_labels(domain,split,DATA,records=records)
    if len(records)!=TARGET_COUNTS[fold]:raise ValueError('Target membership count changed')
    ids=list(expected);destination.mkdir(parents=True,exist_ok=False)
    save_json(destination/'config.json',{'schema':SCHEMA,'domain':domain,'split':split,'input_policy':'complete physical recording; no crop or padding',
        'wavlm_revision':WAVLM_REVISION,'source_cache_config_sha256':checkpoint_digest(SOURCE_CACHE/'config.json'),
        'encoder_source_validation_sha256':checkpoint_digest(LAUNCH/'encoder_source_validation.json'),
        'encoder_batch_size':1,'workers':16,'prefetch':2,'pin_memory':True,
        'precision':'BF16 encoder; FP32 masked pooling and storage','shape':[13,768],
        'branches':['wavlm'],'clap_features_saved':False,'purpose':'reusable full-recording frozen WavLM features'})
    stream=iter(audio_loader(records,[f'{domain}/{split}/{s}'for s in ids],processor,16))
    offset=0;descriptors=[];started=time.monotonic()
    while prepared:=list(itertools.islice(stream,512)):
        guards();n=len(prepared)
        if any((r['index'],r['id'],r['label'])!=(offset+i,f'{domain}/{split}/{ids[offset+i]}',records[offset+i][1])for i,r in enumerate(prepared)):
            raise ValueError('Canonical target order or labels changed')
        array=np.empty((n,13,768),np.float32)
        for i,row in enumerate(prepared):array[i]=pooled_wavlm_layers(encoder,row['wavlm'],'cuda')[0]
        descriptors.append(write_target_chunk(destination,len(descriptors),prepared,array))
        current_ids=ids[offset:offset+n];offset+=n;elapsed=time.monotonic()-started
        progress(phase='full-recording target extraction and frozen-head scoring',fold=fold,scored=offset,total=len(records),
            recordings_per_second=offset/elapsed,estimated_remaining_hours=(len(records)-offset)*elapsed/offset/3600,target_access=True)
        logging.info('%s FULL TARGET %d/%d | %.2f recordings/s | ETA %.2fh',fold.upper(),offset,len(records),offset/elapsed,(len(records)-offset)*elapsed/offset/3600)
        yield current_ids,array
    if offset!=len(expected):raise ValueError('Incomplete full-recording target cache')
    save_json(destination/'complete.json',{'schema':SCHEMA,'records':offset,'chunks':descriptors,
        'config_sha256':checkpoint_digest(destination/'config.json'),
        'canonical_ids_labels_sha256':hashlib.sha256(json.dumps(list(expected.items())).encode()).hexdigest()})


def iter_target_cache(directory,data_root=DATA):
    """Verified reusable full-audio features; cannot masquerade as a4s bank."""
    directory=Path(directory);config=read(directory/'config.json');done=read(directory/'complete.json')
    if (config.get('schema')!=SCHEMA or done.get('schema')!=SCHEMA
            or config.get('wavlm_revision')!=WAVLM_REVISION or config.get('encoder_batch_size')!=1
            or config.get('input_policy')!='complete physical recording; no crop or padding'
            or done.get('config_sha256')!=checkpoint_digest(directory/'config.json')):
        raise ValueError('Full-recording feature identity changed')
    domain,split=config['domain'],config['split']
    if not any((domain,split)==(f['target'],f['target_split'])for f in FOLDS.values()):
        raise ValueError('Wrong native target partition')
    expected=canonical_score_labels(domain,split,data_root);ids=list(expected)
    member=hashlib.sha256(json.dumps(list(expected.items())).encode()).hexdigest()
    if done['records']!=len(ids)or done['canonical_ids_labels_sha256']!=member:raise ValueError('Target membership changed')
    offset=0
    for index,chunk in enumerate(done['chunks']):
        if chunk['path']!=f'chunk_{index:05d}':raise ValueError('Nonsequential full-recording cache')
        folder=directory/chunk['path']
        if checkpoint_digest(folder/'complete.json')!=chunk['completion_sha256']:raise ValueError('Target completion changed')
        marker=read(folder/'complete.json')
        if set(marker['files_sha256'])!={'records.json','wavlm_layers.npy'}:raise ValueError('Wrong cache payload set')
        for name,digest in marker['files_sha256'].items():
            if checkpoint_digest(folder/name)!=digest:raise ValueError('Target payload changed')
        meta=read(folder/'records.json');n=len(meta)
        if n!=chunk['records']or n!=marker['records']:raise ValueError('Target shard count changed')
        for i,row in enumerate(meta):
            j=offset+i
            if (j>=len(ids)or row['index']!=j or row['id']!=f'{domain}/{split}/{ids[j]}'
                    or row['label']!=expected[ids[j]]or row['intervals']!=[[0,row['frames']]]
                    or row['frames']<=0 or row['rate']<=0
                    or row['resampled_samples']!=(row['frames']*16000+row['rate']-1)//row['rate']):
                raise ValueError('Full recording/canonical identity changed')
        array=np.load(folder/'wavlm_layers.npy',allow_pickle=False)
        if array.dtype!=np.float32 or array.shape!=(n,13,768)or not np.isfinite(array).all():raise ValueError('Invalid target features')
        yield ids[offset:offset+n],array
        offset+=n
    if offset!=len(ids):raise ValueError('Incomplete full-recording target features')


def evaluate_fold(fold,model,config,done,validation,encoder,processor,*,bootstrap_resamples=1000):
    if not validation.get('passed'):raise ValueError('Source validation failed; no target access')
    run=FAMILY/fold/'1234';output=EVALUATIONS/fold/'1234'
    if output.exists():raise FileExistsError('Existing evaluation preserved')
    output.mkdir(parents=True,exist_ok=False)
    for name in ['best.pt','config.json','training_complete.json','source_calibration.json','source_metrics.json']:
        shutil.copy2(run/name,output/name)
    save_json(output/'source_validation.json',validation)
    inference={'training_input':'one fixed random up-to4s crop','source_dev_input':'centered up-to4s; thresholds unchanged',
        'target_input':'complete recording; no cropping or padding','encoder_batch':1,'head_batch':96,'chunk_records':512,
        'workers':16,'prefetch':2,'pin_memory':True,'precision':config['precision'],
        'source_target_duration_policies_differ':True,'exploratory_after_prior_target_exposure':True}
    save_json(output/'evaluation_config.json',{'fold':fold,'seed':1234,'training_run':str(run),'inference':inference,
        'bootstrap_resamples':bootstrap_resamples,'bootstrap_seed':2026,'no_target_tuning':True})
    manifest=load_score_manifest(output,fold,1234,done['best_checkpoint_sha256'],create=True)
    manifest.update(model_family='wavlm_wa_frozen_base_plus_4s',inference=inference,
        source_validation_sha256=checkpoint_digest(output/'source_validation.json'),
        scorer_sha256={'exporter':checkpoint_digest(Path(__file__)),'head':checkpoint_digest(ROOT/'src/audio_deepfake_detection/sota/wavlm_wa_frozen.py')})
    for domain in FOLDS[fold]['sources']:
        name=f'source_dev_{domain}.csv';shutil.copy2(run/name,output/name)
        manifest['score_sha256'][name]=checkpoint_digest(output/name)
    spec=FOLDS[fold]
    def rows():
        for ids,array in target_features(fold,encoder,processor,validation):
            # Canonical metadata in each saved chunk supplies the labels in input
            # order; no target information changes inference or calibration.
            for identifier,score in zip(ids,score_array(model,array,'cuda')):
                yield identifier,spec['target'],labels[identifier],float(score)
    # The source gate above passed before any target protocol read.
    labels=canonical_score_labels(spec['target'],spec['target_split'],DATA)
    write_score_csv(output/'target_scores.csv',rows())
    read_score_csv(output/'target_scores.csv',spec['target'],expected_labels=labels)
    manifest['score_sha256']['target_scores.csv']=checkpoint_digest(output/'target_scores.csv')
    feature_root=TARGET_CACHE/spec['target']/spec['target_split']
    manifest['target_features_sha256']=checkpoint_digest(feature_root/'complete.json')
    save_score_manifest(output,manifest);guards()
    progress(phase='target metrics and 1000 conditional bootstrap resamples',fold=fold,target_access=True)
    logging.info('%s METRICS: EER/AUROC, raw/z1/5/10 and%dbootstrap',fold.upper(),bootstrap_resamples)
    report=evaluate_run(output,fold,seed=1234,source_data_root=DATA,target_data_root=DATA,bootstrap_resamples=bootstrap_resamples)
    save_json(output/'evaluation_complete.json',{'fold':fold,'seed':1234,'checkpoint_sha256':done['best_checkpoint_sha256'],
        'metrics_sha256':checkpoint_digest(output/'metrics.json'),'source_validation_sha256':checkpoint_digest(output/'source_validation.json'),
        'score_sha256':manifest['score_sha256'],'target_features_sha256':manifest['target_features_sha256'],
        'source_selected_checkpoint_only':True,'no_target_tuning':True,'input_policy':'full-recording target; centered4s source calibration'})
    logging.info('%s COMPLETE EER%.4f%% AUROC%.6f',fold.upper(),100*report['target']['eer'],report['target']['auroc'])


def main():
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s');guards()
    if (LAUNCH/'started.json').exists():raise FileExistsError('Prior evaluation queue preserved')
    for fold in FOLDS:
        if (EVALUATIONS/fold/'1234').exists():raise FileExistsError('Prior fold evaluation preserved')
    if shutil.disk_usage(ROOT).free<55*10**9:raise RuntimeError('Need55GBfree to retain evaluation features')
    save_json(LAUNCH/'started.json',{'pid':os.getpid(),'at_unix':time.time(),'target_access':False})
    torch.set_num_threads(2);torch.manual_seed(1234);np.random.seed(1234)
    torch.backends.nnpack.set_flags(False);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    if not torch.cuda.is_available()or torch.cuda.mem_get_info()[0]<16*1024**3:raise RuntimeError('16GiBfree GPU required; preserve existing jobs')
    torch.cuda.set_per_process_memory_fraction(14*1024**3/torch.cuda.get_device_properties(0).total_memory)
    jobs={};bank={}
    for fold in FOLDS:
        progress(phase='verifying completed checkpoint and full source scores',fold=fold,target_access=False)
        model,config,done=verify_training(FAMILY/fold/'1234',fold)
        for domain in FOLDS[fold]['sources']:
            if (domain,'dev')not in bank:
                bank[domain,'dev']=load_source_split(SOURCE_CACHE,domain,'dev',DATA,logger=logging.getLogger(__name__))
        model=model.cuda();validation=verify_source_head(model,FAMILY/fold/'1234',fold,config,bank,'cuda')
        save_json(LAUNCH/f'source_validation_{fold}.json',validation)
        jobs[fold]=(model,config,done,validation)
        logging.info('%s source checkpoint/full-score parity passed',fold.upper())
    encoder,processor=load_encoder();progress(phase='source-only encoder parity and full-recording memory check',target_access=False)
    encoder_proof=encoder_source_check(encoder,processor,bank)
    del bank;gc.collect();torch.cuda.empty_cache()
    for fold,job in jobs.items():
        guards();job[3]['encoder_source_validation_sha256']=checkpoint_digest(LAUNCH/'encoder_source_validation.json')
        evaluate_fold(fold,*job,encoder,processor)
    guards();progress(phase='all four full-recording evaluations complete; reusable target features saved',target_access=True)


if __name__=='__main__':
    try:main()
    except Exception:
        if LAUNCH.is_dir():progress(phase='FAILED; preserve partial evaluation/cache; no automatic retry',target_access='see prior progress and artifacts')
        logging.exception('Frozen WavLM evaluation stopped; no crop/skip/precision fallback')
        raise
