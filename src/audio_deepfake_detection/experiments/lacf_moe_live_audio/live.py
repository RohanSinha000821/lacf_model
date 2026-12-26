"""Run both frozen encoders for each batch; retain no feature bank or encoder graph."""
from collections import defaultdict
import json

import numpy as np
import torch
from torch.utils.data import DataLoader

from audio_deepfake_detection.lacf.diagnostic_cache import pooled_wavlm_layers, projected_clap_audio
from audio_deepfake_detection.lacf.data import _initialize_worker
from audio_deepfake_detection.lacf.pretrained import load_local_model
from audio_deepfake_detection.token_fusion.adaptation_data import source_split,verify_source_membership,combined_sources,ViewSampler
from audio_deepfake_detection.features.frozen_4s import WAVLM_REVISION,CLAP_REVISION

BATCH=132
SEED=42


class NativeCollator:
    """Preprocess every newly selected raw crop in CPU workers, preserving native lengths."""
    def __init__(self,collator):self.collator=collator

    def __call__(self,items):
        views=[self.collator([item]) for item in items]
        return dict(wavlm_items=[v['wavlm'] for v in views],
            clap={key:torch.cat([v['clap'][key] for v in views]) for key in views[0]['clap']},
            labels=torch.cat([v['labels'] for v in views]))


def audio_loader(datasets,collator,*,training,workers,seed=SEED):
    if not datasets or workers<0 or not training and len(datasets)!=1:raise ValueError('Invalid raw source loader')
    # Identical record/logical-view generators to cached FeatureBatches. Physical
    # center/random0/random1 offsets remain keyed by canonical ID and seed1234.
    dataset=combined_sources(datasets) if training else datasets[0]
    return DataLoader(dataset,batch_size=BATCH,
        sampler=ViewSampler(datasets,seed) if training else None,
        shuffle=False,drop_last=False,collate_fn=NativeCollator(collator),
        num_workers=workers,pin_memory=True,worker_init_fn=_initialize_worker,
        generator=torch.Generator().manual_seed(seed+1),
        **(dict(prefetch_factor=2,persistent_workers=True) if workers else {}))


def source_datasets(fold,data_root,marker):
    from audio_deepfake_detection.protocol import FOLDS
    result={(d,s):source_split(data_root,d,s) for d in FOLDS[fold]['sources'] for s in ('train','dev')}
    evidence=verify_source_membership(list(result.values()),marker)
    return result,evidence


class LiveEncoders:
    """Keep the historical encoder arithmetic separate from the trainable detector."""
    def __init__(self,model,device,*,wavlm_batch=32,clap_batch=64):
        if wavlm_batch<1 or clap_batch<1:raise ValueError('Positive encoder microbatches required')
        self.wavlm,self.clap=model.wavlm,model.clap
        self.device=device;self.wavlm_batch=wavlm_batch;self.clap_batch=clap_batch
        self.records_encoded=0;self.batches_encoded=0
        for encoder in (self.wavlm,self.clap):encoder.requires_grad_(False).eval().to(device)

    def assert_frozen(self):
        if any(e.training or any(p.requires_grad for p in e.parameters())for e in (self.wavlm,self.clap)):
            raise ValueError('Both live encoders must remain frozen/eval')

    def encode(self,raw):
        self.assert_frozen();n=len(raw['labels'])
        if len(raw['wavlm_items'])!=n or n>BATCH or n<1:raise ValueError('Native head batch must remain <=132')
        # Only this head batch lives in memory; outputs are discarded after use.
        wavlm=np.empty((n,13,768),np.float32);clap=np.empty((n,512),np.float32)
        groups=defaultdict(list)
        for i,item in enumerate(raw['wavlm_items']):
            if not item['attention_mask'].bool().all():raise ValueError('No WavLM waveform padding permitted')
            groups[item['input_values'].shape[-1]].append(i)
        for indices in groups.values():
            for start in range(0,len(indices),self.wavlm_batch):
                rows=indices[start:start+self.wavlm_batch]
                inputs={key:torch.cat([raw['wavlm_items'][i][key] for i in rows])for key in raw['wavlm_items'][rows[0]]}
                wavlm[rows]=pooled_wavlm_layers(self.wavlm,inputs,self.device)
        for start in range(0,n,self.clap_batch):
            stop=min(n,start+self.clap_batch)
            clap[start:stop]=projected_clap_audio(self.clap,{k:v[start:stop]for k,v in raw['clap'].items()},self.device)
        if not np.isfinite(wavlm).all() or not np.isfinite(clap).all():raise ValueError('Nonfinite live features')
        self.records_encoded+=n;self.batches_encoded+=1
        # Create ordinary detached tensors outside encoder inference_mode, so
        # the adapter/MoE backward can safely retain these batch inputs.
        return dict(wavlm=torch.from_numpy(wavlm).to(self.device),
            clap=torch.from_numpy(clap).to(self.device),labels=raw['labels'].to(self.device,non_blocking=True))


class LiveBatches:
    def __init__(self,loader,encoders,*,limit=None):
        self.loader,self.encoders,self.limit=loader,encoders,limit
        self.count=len(loader.dataset) if limit is None else min(len(loader.dataset),limit*BATCH)
    def __len__(self):return len(self.loader) if self.limit is None else min(len(self.loader),self.limit)
    def __iter__(self):
        for i,raw in enumerate(self.loader):
            if self.limit is not None and i>=self.limit:break
            yield self.encoders.encode(raw)


def load_encoders(reference_config,*,device='cuda',wavlm_batch=32,clap_batch=64):
    # prepare verifies refs/main and all local pinned files before this loader;
    # loads remain offline and the returned revisions must match the reference.
    model,collator,identity=load_local_model()
    if (identity['wavlm_revision']!=WAVLM_REVISION or identity['clap_revision']!=CLAP_REVISION
        or json.loads(json.dumps(collator.configuration()))!=reference_config['processors']):
        raise ValueError('Official revisions or physical processor policy changed')
    encoder=LiveEncoders(model,device,wavlm_batch=wavlm_batch,clap_batch=clap_batch)
    return encoder,collator,identity
