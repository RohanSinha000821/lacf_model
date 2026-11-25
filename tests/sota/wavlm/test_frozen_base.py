"""Frozen Base gradients, temporal pooling, source-only selection and queue gates."""

import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn
from transformers import WavLMConfig, WavLMModel

from audio_deepfake_detection.sota.wavlm_wa import WavLMWA, WavLMDataset
from audio_deepfake_detection.sota.wavlm_wa_frozen_base import FrozenWavLMBaseWA
from audio_deepfake_detection.protocol import FOLDS
from scripts.wavlm_frozen_base import common, queue, train


def tiny():
    config = WavLMConfig(hidden_size=16, num_hidden_layers=12, num_attention_heads=2,
        intermediate_size=32, conv_dim=(8,8,8), conv_stride=(5,2,2), conv_kernel=(10,3,3),
        num_conv_pos_embeddings=16, num_conv_pos_embedding_groups=2, num_buckets=32,
        hidden_dropout=.2, attention_dropout=.2, activation_dropout=.2, feat_proj_dropout=.2,
        layerdrop=.2, apply_spec_augment=False)
    model = FrozenWavLMBaseWA.__new__(FrozenWavLMBaseWA)
    nn.Module.__init__(model)
    model.wavlm = WavLMModel(config).requires_grad_(False).eval()
    model.wavlm.feature_extractor._requires_grad = False
    model.layer_weights = nn.Parameter(torch.zeros(13))
    model.classifier = nn.Linear(16,2)
    return model


def test_actual_transformers_frozen_gradients_pooling_and_sparse_reload():
    torch.set_num_threads(2)
    model = tiny().train()
    assert model.training and not model.wavlm.training
    waves = torch.randn(2,1600)
    mask = torch.ones_like(waves,dtype=torch.bool)
    mask[1,1200:] = False
    parent = copy.deepcopy(model).eval()
    expected = WavLMWA.forward(parent,waves,mask)
    actual = model(waves,mask)
    torch.testing.assert_close(actual,expected,atol=2e-7,rtol=2e-6)
    before = {k:p.clone() for k,p in model.wavlm.named_parameters()}
    nn.CrossEntropyLoss()(actual,torch.tensor([0,1])).backward()
    assert all(p.grad is None for p in model.wavlm.parameters())
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=.005)
    optimizer.step()
    assert all(torch.equal(before[k],p) for k,p in model.wavlm.named_parameters())
    fresh = tiny().eval()
    # Official encoder is identical across real instances; bind our synthetic encoder too.
    fresh.wavlm.load_state_dict(model.wavlm.state_dict())
    fresh.load_backend(model.backend_state())
    model.eval()
    with torch.autocast('cpu',dtype=torch.bfloat16):
        assert model(waves,mask).dtype==torch.bfloat16
        assert torch.equal(model(waves,mask),fresh(waves,mask))
        assert torch.equal(model(waves,mask),model.forward_features(model.pooled_layers(waves,mask)))
    with pytest.raises(ValueError,match='unexpected keys'):
        fresh.load_backend({'wavlm.invalid':torch.zeros(1)})


def test_original_dataset_keeps_fresh_crop_and_full_dev_policy(monkeypatch):
    from audio_deepfake_detection.sota import wavlm_wa
    calls=[]
    def audio(path,*,seconds,random_crop):
        calls.append((seconds,random_crop))
        return torch.arange(48000 if seconds else 96000).float(),16000
    monkeypatch.setattr(wavlm_wa,'load_audio_segment',audio)
    dataset=WavLMDataset([('record',0)],training=True)
    a,m,y=dataset[0];dataset[0]
    assert a.shape==(64000,)and m.sum()==48000
    b,m,y=WavLMDataset([('record',0)],training=False)[0]
    assert b.shape==(96000,)and m.all()
    assert calls==[(4.,True),(4.,True),(None,False)]


def test_pending_dependency_does_no_cuda_and_failed_dependency_blocks(monkeypatch,tmp_path):
    monkeypatch.setattr(common,'DEPENDENCY',tmp_path)
    (tmp_path/'started.json').write_text(json.dumps({'pid':123}))
    monkeypatch.setattr(common,'guards',lambda:None)
    monkeypatch.setattr(queue,'progress',lambda **k:None)
    monkeypatch.setattr(queue.os,'kill',lambda *a:None)
    monkeypatch.setattr(torch.cuda,'is_available',lambda:pytest.fail('CUDA checked while waiting'))
    monkeypatch.setattr(queue.time,'sleep',lambda *a:(_ for _ in ()).throw(RuntimeError('waiting')))
    with pytest.raises(RuntimeError,match='waiting'):
        queue.wait_dependency()
    (tmp_path/'exit.json').write_text(json.dumps({'queue_exit':1,'logger_exit':0,'verified_complete':True}))
    (tmp_path/'complete.json').write_text(json.dumps({'completed_cases':4}))
    with pytest.raises(ValueError,match='did not finish'):
        queue.wait_dependency()


def test_scheduler_reserves_pending_workers_before_gpu_allocation():
    running={'f1':SimpleNamespace(pid=1),'f2':SimpleNamespace(pid=2)}
    assert not queue.can_start(8,100,{},running,3)
    assert queue.can_start(16,100,{},running,3)
    assert not queue.can_start(20,30,{1:3.5,2:3.5},running,3)


def test_full_source_cache_rejects_base_plus_and_wrong_membership(monkeypatch,tmp_path):
    monkeypatch.setattr(common,'CACHE',tmp_path)
    directory=tmp_path/'asv2019';directory.mkdir()
    (directory/'config.json').write_text(json.dumps({'schema':'base_plus_features'}))
    (directory/'complete.json').write_text('{}')
    with pytest.raises(ValueError,match='Wrong full-recording frozen Base'):
        common.source_features('asv2019')


def test_synthetic_selected_source_reload_and_exports(monkeypatch,tmp_path):
    torch.set_num_threads(2)
    monkeypatch.setattr(common,'guards',lambda:None)
    model=tiny()
    # Tiny waveform dimensions exercise real frozen Transformer updates.
    waves=torch.randn(4,1600);mask=torch.ones_like(waves,dtype=torch.bool);labels=torch.tensor([0,1,0,1])
    loader=[(waves,mask,labels)]
    bank={d:None for d in FOLDS['f1']['sources']}
    with torch.no_grad():
        for domain in bank:
            features=model.pooled_layers(waves,mask).numpy()
            bank[domain]=(features,[[f'{i}.wav',i%2]for i in range(4)],'synthetic')
    # A dimension-generic scoring adapter allows the tiny Transformer features
    # to exercise selection/export; production768-D scoring is checked separately.
    def score(model,bank,device):
        values,metrics={},{}
        from audio_deepfake_detection.metrics import compute_eer,compute_auroc
        for domain,(features,rows,_)in bank.items():
            with torch.no_grad(),torch.autocast('cpu',dtype=torch.bfloat16):
                s=model.spoof_score(model.forward_features(torch.from_numpy(features))).float().numpy()
            values[domain]=s
            metrics[domain]={'eer':compute_eer([r[1]for r in rows],s),'auroc':compute_auroc([r[1]for r in rows],s)}
        return values,{'by_domain':metrics,'macro_eer':sum(r['eer']for r in metrics.values())/len(metrics)}
    monkeypatch.setattr(train,'source_scores',score)
    done=train.fit(model,loader,bank,'f1',tmp_path/'run',{'fold':'f1'},'cpu',max_epochs=1)
    assert done['target_access']is False and done['full_source_scores_bit_exact']
    assert done['selected_checkpoint_reloaded_and_source_verified']
    assert len(done['source_scores_sha256'])==3
    state=torch.load(tmp_path/'run/best.pt',weights_only=True)
    assert set(state['backend_state_dict'])=={'layer_weights','classifier.weight','classifier.bias'}
    with pytest.raises(FileExistsError):
        train.fit(model,loader,bank,'f1',tmp_path/'run',{},'cpu',max_epochs=1)
    with pytest.raises(ValueError,match='Only current fold source'):
        train.fit(model,loader,{'speechfake':None},'f1',tmp_path/'bad',{},'cpu',max_epochs=1)


def test_production_batch_one_cached_head_scores_are_actual_bf16():
    torch.set_num_threads(2)
    model=FrozenWavLMBaseWA.__new__(FrozenWavLMBaseWA)
    nn.Module.__init__(model)
    model.wavlm=nn.Identity()
    model.layer_weights=nn.Parameter(torch.zeros(13))
    model.classifier=nn.Linear(768,2)
    features=np.random.default_rng(12).normal(size=(4,13,768)).astype(np.float32)
    bank={'asv2019':(features,[[f'{i}.wav',i%2]for i in range(4)],'synthetic')}
    scores,metrics=train.source_scores(model,bank,'cpu')
    expected=[]
    with torch.no_grad(),torch.autocast('cpu',dtype=torch.bfloat16):
        for i in range(4):
            logits=model.forward_features(torch.from_numpy(features[i:i+1]))
            assert logits.dtype==torch.bfloat16
            expected.append(float(model.spoof_score(logits).float().item()))
    assert np.array_equal(scores['asv2019'],np.asarray(expected,dtype=np.float32))
    assert np.isfinite(metrics['macro_eer'])
