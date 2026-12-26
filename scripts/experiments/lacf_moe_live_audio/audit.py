"""Discarded source updates/reload, actual-length stress and paired crop audit."""
import gc
import io
import json
import time

import numpy as np
import soundfile as sf
import torch

from audio_deepfake_detection.experiments.lacf_moe_live_audio.live import (
    BATCH,SEED,NativeCollator,audio_loader,
)
from audio_deepfake_detection.lacf.diagnostic_cache import crop_intervals
from audio_deepfake_detection.lacf.training import make_optimizer
from audio_deepfake_detection.protocol import FOLDS,checkpoint_digest
from scripts.lacf.train_probes import seed_all


def head_scores(head,batch):
    head.eval()
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        result=head(batch)['logit']
    if result.dtype!=torch.bfloat16 or not torch.isfinite(result).all():raise ValueError('Nonfinite/wrong-precision source scores')
    return result.float().cpu()


def preflight(datasets,fixed,encoders,collator,fold,p,logger):
    from scripts.experiments.lacf_moe_live_audio.train import build_head
    seed_all(SEED);torch.cuda.reset_peak_memory_stats()
    loader=audio_loader([datasets[d,'train']for d in FOLDS[fold]['sources']],collator,training=True,workers=0)
    raw=next(iter(loader));started=time.monotonic();batch=encoders.encode(raw);torch.cuda.synchronize()
    encode_seconds=time.monotonic()-started
    head=build_head(fixed,'cuda');optimizer=make_optimizer(head);head.train();before={k:v.detach().clone()for k,v in head.state_dict().items()}
    with torch.autocast('cuda',dtype=torch.bfloat16):loss=head.objective(head(batch),batch['labels'])
    if not torch.isfinite(loss['total'])or loss['semantic']!=0 or loss['bonafide']!=0:raise ValueError('Source BCE-only finite loss required')
    loss['total'].backward()
    if any(v.grad is not None and not torch.isfinite(v.grad).all()for v in head.parameters()):raise ValueError('Nonfinite source gradients')
    optimizer.step();encoders.assert_frozen()
    if not any(not torch.equal(before[k],v)for k,v in head.state_dict().items()):raise ValueError('No source training update')
    if any(v.grad is not None for e in(encoders.wavlm,encoders.clap)for v in e.parameters()):raise ValueError('Encoder gradients prohibited')
    memory=io.BytesIO();torch.save(head.state_dict(),memory);memory.seek(0)
    reload=build_head(fixed,'cuda');reload.load_state_dict(torch.load(memory,map_location='cpu',weights_only=True),strict=True)
    del batch,optimizer,before;proofs={};dev_seconds=[]
    native=NativeCollator(collator)
    for d in FOLDS[fold]['sources']:
        ds=datasets[d,'dev'];indices=list(dict.fromkeys([*range(min(BATCH,len(ds))),len(ds)//2,len(ds)-1]))
        rawdev=native([ds[i]for i in indices[:BATCH]])
        started=time.monotonic();a=encoders.encode(rawdev);torch.cuda.synchronize();dev_seconds.append(time.monotonic()-started)
        a_scores=head_scores(head,a);del a
        b=encoders.encode(rawdev);b_scores=head_scores(reload,b);del b
        if not torch.equal(a_scores,b_scores):raise ValueError('Live source serialized reload score parity failed')
        # Explicit midpoint and tail, including incomplete head batches.
        tail=native([ds[i]for i in indices[-2:]])
        a=encoders.encode(tail);a_scores=head_scores(head,a);del a
        b=encoders.encode(tail);b_scores=head_scores(reload,b);del b
        if not torch.equal(a_scores,b_scores):raise ValueError('Source midpoint/tail reload parity failed')
        proofs[d]=dict(first_batch_records=len(rawdev['labels']),midpoint=len(ds)//2,tail=len(ds)-1,bit_exact=True)
    # Worst duration of an actual sampled source crop, duplicated only for a
    # discarded memory stress: maximum microbatch32 WavLM /64 CLAP.
    longest=max(range(len(raw['labels'])),key=lambda i:raw['wavlm_items'][i]['input_values'].shape[-1])
    stress=dict(wavlm_items=[raw['wavlm_items'][longest]]*BATCH,
        clap={k:v[longest:longest+1].repeat(BATCH,*([1]*(v.ndim-1)))for k,v in raw['clap'].items()},labels=raw['labels'][longest:longest+1].repeat(BATCH))
    stress_batch=encoders.encode(stress);head_scores(reload,stress_batch);del stress_batch
    encoders.assert_frozen()
    peak=torch.cuda.max_memory_reserved();seconds_per_record=max(encode_seconds/BATCH,max(dev_seconds)/BATCH)
    result=dict(passed=True,device='cuda',fold=fold,seed=SEED,discarded_finite_bce_update=True,
        trainable_parameters=sum(v.numel()for v in head.parameters()),encoders_frozen_eval_no_grad=True,
        bounded_live_source_serialized_reload_bit_exact=True,source_domains=proofs,
        native_stress_seconds=raw['wavlm_items'][longest]['input_values'].shape[-1]/16000,
        stress_head_batch=BATCH,encoder_microbatches=dict(wavlm=encoders.wavlm_batch,clap=encoders.clap_batch),
        peak_reserved_gib=peak/1024**3,peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3,
        sampled_train_encode_seconds=encode_seconds,source_dev_encode_seconds=dev_seconds,
        encoder_seconds_per_record_upper_observed=seconds_per_record,
        estimated_encoder_hours_per_epoch=(sum(len(ds)for ds in datasets.values()))*seconds_per_record/3600,
        estimate_limits='bounded single-process source samples; excludes audio I/O, updates and final reload; domain/length mix changes throughput',
        feature_cache_reads_for_training=False,feature_cache_writes=False,target_access=False)
    logger.info('DISCARDED SOURCE PREFLIGHT PASSED %s peak%.2fGiB encode%.2fs/132 estimated%.2fh/epoch',fold,result['peak_reserved_gib'],encode_seconds,result['estimated_encoder_hours_per_epoch'])
    del head,reload,raw,rawdev,tail,stress;gc.collect();torch.cuda.empty_cache()
    return result


def difference(live,reference):
    live=np.asarray(live,dtype=np.float64).reshape(len(live),-1)
    reference=np.asarray(reference,dtype=np.float64).reshape(len(reference),-1)
    if live.shape!=reference.shape or not np.isfinite(reference).all():raise ValueError('Invalid paired reference features')
    norm=np.linalg.norm(reference,axis=1);other=np.linalg.norm(live,axis=1)
    return dict(max_abs=float(np.abs(live-reference).max()),
        relative_l2_max=float((np.linalg.norm(live-reference,axis=1)/np.maximum(norm,1e-12)).max()),
        cosine_min=float(((live*reference).sum(1)/np.maximum(norm*other,1e-12)).min()))


def paired_audit(datasets,encoders,collator,root):
    """Read a few verified cache rows ONLY as references, never fit/validate with them."""
    marker=json.loads((root/'complete.json').read_text());result={};native=NativeCollator(collator)
    for (domain,part),ds in datasets.items():
        indices={0,len(ds)//2,len(ds)-1};items=[];w=[];c=[];identities=[];remaining=set(indices)
        for desc in marker['splits'][f'{domain}/{part}']['chunks']:
            directory=root/domain/part/desc['path']
            records=json.loads((directory/'records.json').read_text())
            selected=[r for r in records if r['index']in remaining]
            if not selected:continue
            if checkpoint_digest(directory/'complete.json')!=desc['completion_sha256']:raise ValueError('Paired cache marker changed')
            complete=json.loads((directory/'complete.json').read_text())
            for name,digest in complete['files_sha256'].items():
                if checkpoint_digest(directory/name)!=digest:raise ValueError('Paired cache payload changed')
            wa=np.load(directory/'wavlm_layers.npy',mmap_mode='r',allow_pickle=False)
            ca=np.load(directory/'clap_projected.npy',mmap_mode='r',allow_pickle=False)
            for row in selected:
                i=row['index'];info=sf.info(ds.records[i][0]);intervals,aliases=crop_intervals(info.frames,info.samplerate,ds.identifiers[i],training=part=='train')
                if (row['id']!=ds.identifiers[i]or row['label']!=ds.records[i][1]or row['rate']!=info.samplerate
                    or row['frames']!=info.frames or row['intervals']!=[list(x)for x in intervals]):raise ValueError('Matched physical crop mismatch')
                for view,offset in enumerate(row['view_rows']):
                    items.append(ds[(i,view)]);w.append(np.array(wa[offset],copy=True));c.append(np.array(ca[offset],copy=True))
                    identities.append(dict(id=row['id'],logical_view=view,interval=intervals[aliases[view]]))
                remaining.remove(i)
            if not remaining:break
        if remaining:raise ValueError('Missing paired source reference')
        live=encoders.encode(native(items))
        result[f'{domain}/{part}']=dict(records=len(indices),logical_views=len(items),identities=identities,
            wavlm=difference(live['wavlm'].cpu().numpy(),np.stack(w)),clap=difference(live['clap'].cpu().numpy(),np.stack(c)))
        del live,items,w,c
    return dict(scope='source-only first/middle/tail train all3 views + centered dev; existing features read for comparison ONLY',
        bit_exact_expected=False,reason='historical accelerated BF16 batch cohorts differ; report observed numerical drift',by_split=result)
