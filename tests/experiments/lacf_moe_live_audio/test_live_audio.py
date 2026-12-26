"""CPU-only checks of matched-view raw decoding and isolated training contracts."""
import json
import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import torch

from audio_deepfake_detection.experiments.lacf_moe_live_audio import live
from audio_deepfake_detection.lacf.probes import FeatureBatches,FeatureSplit
from audio_deepfake_detection.lacf.diagnostic_cache import crop_intervals
from audio_deepfake_detection.lacf_moe.model import LACFMoE
from audio_deepfake_detection.token_fusion.adaptation_data import SelectedCropDataset
from scripts.experiments.lacf_moe_live_audio import train


def domains(tmp_path):
    result=[]
    for d,count in enumerate((5,7,9)):
        records=[];ids=[]
        for i in range(count):
            p=tmp_path/f'd{d}_{i}.wav';sf.write(p,np.linspace(-.9,.9,192000,dtype=np.float32),16000,subtype='FLOAT')
            records.append((p,i%2));ids.append(f'd{d}/train/{p.name}')
        result.append(SelectedCropDataset(records,ids,training=True))
    return result


class Processor:
    def __call__(self,items):
        w,c,y=items[0]
        return dict(wavlm=dict(input_values=w[None],attention_mask=torch.ones_like(w,dtype=torch.long)[None]),
            clap=dict(input_features=c[:20][None]),labels=torch.tensor([y]))


def test_sampler_matches_cached_every_epoch(tmp_path):
    ds=domains(tmp_path);count=sum(map(len,ds));offset=0;fake=[]
    for d in ds:
        n=len(d);rows=torch.arange(offset,offset+n*3).reshape(n,3);offset+=n*3
        w=torch.arange(offset,dtype=torch.float32)[:,None,None].expand(-1,13,768).clone()
        # Local rows with a domain-distinct value make selected record+view visible.
        local=torch.arange(n*3).reshape(n,3)
        w=torch.arange(n*3,dtype=torch.float32)[:,None,None].expand(-1,13,768).clone()+sum(len(x)*3 for x in ds[:len(fake)])
        fake.append(FeatureSplit(d.records,d.identifiers,torch.tensor([r[1]for r in d.records]),local,w,torch.zeros(n*3,512)))
    cached=FeatureBatches(fake,'concat','cpu',training=True,seed=42,batch_size=132)
    loader=live.audio_loader(ds,Processor(),training=True,workers=0)
    for epoch in range(3):
        selected=list(loader.sampler);expected=next(iter(cached))['wavlm'][:,0,0].long().tolist()
        assert [i*3+view for i,view in selected]==expected
        assert len(selected)==count


def test_exact_physical_views_and_no_fresh_crop(tmp_path):
    ds=domains(tmp_path)[0]
    p=ds.records[0][0];audio,rate=sf.read(p,dtype='float32');intervals,aliases=crop_intervals(len(audio),rate,ds.identifiers[0],training=True)
    for v in range(3):
        a=ds[0,v][0];b=ds[0,v][0];start,n=intervals[aliases[v]]
        assert torch.equal(a,b);assert np.array_equal(a.numpy(),audio[start:start+n])


def test_native_grouping_inference_tensor_safe_backward(monkeypatch):
    calls=[]
    class Enc(torch.nn.Module):pass
    def wavlm(e,inputs,device):
        calls.append(tuple(inputs['input_values'].shape))
        assert inputs['attention_mask'].bool().all()
        with torch.inference_mode():out=torch.ones(len(inputs['input_values']),13,768)
        return out.numpy()
    def clap(e,inputs,device):return np.ones((len(inputs['input_features']),512),np.float32)
    monkeypatch.setattr(live,'pooled_wavlm_layers',wavlm);monkeypatch.setattr(live,'projected_clap_audio',clap)
    enc=live.LiveEncoders(SimpleNamespace(wavlm=Enc(),clap=Enc()),'cpu',wavlm_batch=2,clap_batch=2)
    raw=live.NativeCollator(Processor())([(torch.zeros(n),torch.zeros(30),i%2)for i,n in enumerate((800,1200,800,800))])
    out=enc.encode(raw);assert calls==[(2,800),(1,800),(1,1200)]
    assert not out['wavlm'].is_inference()
    m=LACFMoE(torch.nn.functional.normalize(torch.randn(8,512),dim=-1));loss=m.objective(m(out),out['labels']);loss['total'].backward()
    assert loss['semantic']==0 and loss['bonafide']==0
    assert any(p.grad is not None for p in m.parameters())
    enc.wavlm.train()
    with pytest.raises(ValueError,match='frozen'):enc.encode(raw)


@pytest.mark.parametrize('fold',('f1','f2','f3','f4'))
def test_source_only_training_final_export_and_reload(tmp_path,monkeypatch,fold):
    torch.set_num_threads(2)
    fixed=torch.nn.functional.normalize(torch.randn(8,512),dim=-1);datasets={};streams={};g=torch.Generator().manual_seed(19)
    for d in train.FOLDS[fold]['sources']:
        records=[(Path(f'z{i}.wav'),i%2)for i in range(10)]
        ds=SelectedCropDataset(records,[f'{d}/dev/z{i}.wav'for i in range(10)],training=False)
        datasets[d,'dev']=ds
        b=dict(wavlm=torch.randn(10,13,768,generator=g),clap=torch.randn(10,512,generator=g),labels=torch.tensor([i%2 for i in range(10)]))
        streams[d]=[b]
    class Batches(list):count=10
    training=Batches([next(iter(streams.values()))[0]])
    launch=tmp_path/'launch';launch.mkdir()
    (launch/'preflight.json').write_text(json.dumps(dict(passed=True,fold=fold,seed=42,device='cuda',bounded_live_source_serialized_reload_bit_exact=True)))
    monkeypatch.setattr(train,'guards',lambda *a,**k:None)
    original=train.build_head
    monkeypatch.setattr(train,'build_head',lambda fixed,device:original(fixed,'cpu'))
    monkeypatch.setattr(train,'make_streams',lambda *a,**k:(training,streams))
    shared=train.train_epoch
    monkeypatch.setattr(train,'train_epoch',lambda m,l,o,d,**k:shared(m,l,o,'cpu',**k))
    p=dict(training='matched physical seed1234 views',development='centered')
    enc=SimpleNamespace(assert_frozen=lambda:None,records_encoded=0)
    run=tmp_path/fold
    done=train.fit(run,fold,p,fixed,datasets,enc,None,launch,logging.getLogger('test'),max_epochs=2,patience=1)
    assert done['selected_checkpoint_reloaded_and_source_verified']
    assert done['target_access']is False
    assert len(list(run.glob('source_dev_*.csv')))==3
    cfg=json.loads((run/'config.json').read_text());assert cfg['seed']==42
    assert cfg['model']['trainable_parameters']==967338
    assert cfg['feature_cache_reads']is False and cfg['feature_cache_writes']is False
    with pytest.raises(FileExistsError):train.fit(run,fold,p,fixed,datasets,enc,None,launch,logging.getLogger('test'))


def test_four_fold_assignment_and_no_target_queue():
    assert set(sum((list(v)for v in train.ASSIGNMENTS.values()),[]))=={'f1','f2','f3','f4'}
    assert train.SEED==42 and live.BATCH==132


def test_fresh_attempt_isolated_and_existing_preparation_preserved(tmp_path,monkeypatch):
    monkeypatch.setattr(train,'FAMILY',tmp_path)
    fresh=train.attempt_family('restart_20261222')
    assert fresh==tmp_path/'attempts/restart_20261222'
    old=tmp_path/'f1/42';old.mkdir(parents=True)
    (old/'history.jsonl').write_text('original')
    monkeypatch.setattr(train,'FAMILY',fresh)
    monkeypatch.setattr(train.socket,'gethostname',lambda:train.HOSTS['ssh1'])
    (fresh/'launch/ssh1').mkdir(parents=True)
    with pytest.raises(FileExistsError,match='Existing preparation'):
        train.prepare('ssh1')
    assert (old/'history.jsonl').read_text()=='original'


@pytest.mark.parametrize('name',('../old','/tmp/old','a/b','','x'*65))
def test_attempt_rejects_unsafe_names(name):
    with pytest.raises(ValueError):train.attempt_family(name)
