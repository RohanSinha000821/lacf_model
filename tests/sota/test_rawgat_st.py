"""CUDA-hidden CPU tests of released RawGAT-ST parity and source-only fitting."""

from copy import deepcopy
import json
import random
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import torch
from torch import nn

from audio_deepfake_detection.protocol import FOLDS, checkpoint_digest, dataset_root
from audio_deepfake_detection.sota.rawgat_st import CachedSinc, MODEL_CONFIG, PARAMETER_COUNT, RawGATST, RawGATDataset
from audio_deepfake_detection.sota.rawgat_st_arch import CONV, RawGAT_ST
from scripts.rawgat_st import train


@pytest.mark.parametrize("masked", [False,True])
def test_cached_sinc_exact_mask_rng_and_input_gradient(masked):
    original=CONV('cpu',70,128)
    cached=CachedSinc(original)
    waves=torch.randn(2,1,700,requires_grad=True)
    random.seed(7);np.random.seed(7)
    expected=original(waves,mask=masked)
    g1=torch.autograd.grad(expected.sum(),waves)[0]
    random.seed(7);np.random.seed(7)
    actual=cached(waves,mask=masked)
    g2=torch.autograd.grad(actual.sum(),waves)[0]
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    torch.testing.assert_close(g2,g1,rtol=0,atol=0)
    assert not cached.state_dict()


def test_complete_released_model_eval_and_training_gradient_parity():
    torch.manual_seed(1234)
    original=RawGAT_ST(deepcopy(MODEL_CONFIG),'cpu').eval()
    adapted=RawGATST().eval();adapted.load_state_dict(original.state_dict(),strict=True)
    assert sum(p.numel() for p in adapted.parameters())==PARAMETER_COUNT
    waves=torch.randn(2,64600)
    with torch.no_grad():
        torch.testing.assert_close(adapted(waves),original(waves,Freq_aug=False).flip(1),rtol=0,atol=0)
    # Check both released branches with their native full64600 input geometry.
    random.seed(9);np.random.seed(9);torch.manual_seed(9)
    original.train();a=original(waves,Freq_aug=True)
    torch.nn.functional.cross_entropy(a,torch.tensor([1,0]),weight=torch.tensor([.1,.9])).backward()
    random.seed(9);np.random.seed(9);torch.manual_seed(9)
    adapted.train();b=adapted(waves)
    torch.nn.functional.cross_entropy(b,torch.tensor([0,1]),weight=torch.tensor([.9,.1])).backward()
    torch.testing.assert_close(b,a.flip(1),rtol=0,atol=0)
    for (n,p),(name,q) in zip(original.named_parameters(),adapted.named_parameters()):
        assert n==name
        if p.grad is None:
            assert q.grad is None
        else:
            torch.testing.assert_close(q.grad,p.grad,rtol=0,atol=0)
    assert sum(p.numel() for p in adapted.parameters() if p.grad is not None)==435754
    assert all(torch.isfinite(p.grad).all() for p in adapted.parameters() if p.grad is not None)


@pytest.mark.parametrize("length",[400,64600,70000])
def test_native_input_first_repeat_and_amplitude_preserved(tmp_path,length):
    path=tmp_path/'audio.wav';wave=np.linspace(-.25,.25,length,dtype=np.float32)
    sf.write(path,wave,16000,subtype='FLOAT')
    actual,label=RawGATDataset([(path,1)])[0]
    expected=torch.from_numpy(np.tile(wave,int(np.ceil(64600/length)))[:64600])
    torch.testing.assert_close(actual,expected,rtol=0,atol=0);assert label==1


class Tiny(nn.Module):
    def __init__(self):
        super().__init__();self.head=nn.Linear(1,2)
    def forward(self,waves):
        return self.head(waves.mean(1,keepdim=True))
    spoof_score=staticmethod(lambda logits: logits[:,1]-logits[:,0])


@pytest.fixture
def synthetic(tmp_path,monkeypatch):
    records={d:{s:[(dataset_root(tmp_path,d)/s/f'{i}.wav',i%2) for i in range(4)]
                 for s in ['train','dev']} for d in FOLDS['f1']['sources']}
    def dataset(rows):
        return [(torch.full((64600,),1. if y else -1.),y) for _,y in rows]
    monkeypatch.setattr(train,'RawGATDataset',dataset)
    monkeypatch.setattr(train,'source_records',lambda f,r:records)
    args=SimpleNamespace(seed=1234,num_workers=0,eval_workers=0,prefetch_factor=2)
    loader,dev=train.loaders(records,args)
    run=tmp_path/'run';run.mkdir()
    config={'fold':'f1','seed':1234,'data_root':str(tmp_path),'source_sha256':train.source_guards(),
            'source_identity':train.source_identity(records,tmp_path)}
    (run/'config.json').write_text(json.dumps(config))
    return run,records,loader,dev,config


def test_source_probe_and_complete_selected_source_export(synthetic):
    run,records,loader,dev,config=synthetic
    proof=train.preflight(Tiny(),loader,dev,'cpu',factory=Tiny)
    assert proof['full_training_batch_size']==10 and proof['target_access'] is False
    done=train.fit(Tiny(),loader,dev,'cpu',run,config,max_epochs=1)
    train.finalize(Tiny(),dev,'cpu',run,config,records,done)
    marker=json.loads((run/'training_complete.json').read_text())
    assert marker['selected_checkpoint_reloaded_and_source_verified']
    assert marker['score_manifest_sha256']==checkpoint_digest(run/'score_manifest.json')
    assert len(marker['source_scores_sha256'])==3 and not (run/'target_scores.csv').exists()


def test_source_score_tamper_prevents_completion(synthetic):
    run,records,loader,dev,config=synthetic
    done=train.fit(Tiny(),loader,dev,'cpu',run,config,max_epochs=1)
    cp=torch.load(run/'best.pt',weights_only=True);cp['source_dev_scores']['asv5'][0]+=1
    torch.save(cp,run/'best.pt')
    with pytest.raises(RuntimeError,match='ALL selected-source'):
        train.finalize(Tiny(),dev,'cpu',run,config,records,done)
    assert not (run/'training_complete.json').exists()


def test_loader_workers_prefetch_pinned_and_no_dropped_tail():
    from audio_deepfake_detection.sota.aasist import make_train_loader
    ds=[(torch.zeros(64600),i%2) for i in range(11)]
    loader=make_train_loader([ds],batch_size=10,num_workers=2,prefetch_factor=2)
    assert loader.pin_memory and loader.persistent_workers and loader.prefetch_factor==2
    assert not loader.drop_last and len(loader)==2


def test_nonfinite_refuses_update():
    model=Tiny();before=model.head.weight.detach().clone()
    with pytest.raises(RuntimeError,match='Nonfinite'):
        train.update(model,torch.full((10,100),float('nan')),torch.tensor([0,1]*5),train.make_optimizer(model))
    assert torch.equal(before,model.head.weight)
