"""Global layer weights, fixed BCE recipe, source exports and target gates."""

import json
import logging
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from audio_deepfake_detection.experiments.lacf_moe_ablations.model import Ablation
from audio_deepfake_detection.lacf.model import unit_vectors
from audio_deepfake_detection.lacf.probes import FeatureBatches, FeatureSplit, score_probe
from scripts.experiments.lacf_weighted_concat_bce import train, evaluate as ev


@pytest.fixture(autouse=True)
def threads():
    torch.set_num_threads(2)


@pytest.mark.parametrize('labels', [[0,1,0,1,0], [0]*5, [1]*5])
def test_exact_weighted_layer_concat_and_bce_gradients(labels):
    model = train.models.build_model('WC1').eval()
    layers, clap = torch.randn(5,13,768), torch.randn(5,512)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        model.layer_weights.data.copy_(torch.linspace(-2,2,13))
        out = model(dict(wavlm=layers, clap=clap))
        with torch.autocast('cpu',enabled=False):
            pooled=(layers.float()*model.layer_weights.float().softmax(0)[None,:,None]).sum(1)
        expected_w=unit_vectors(model.adapter(pooled))
        losses = model.objective(out, torch.tensor(labels))
    assert torch.equal(out['features'], torch.cat((out['v_w'],out['v_c']),-1))
    assert torch.equal(out['v_c'],unit_vectors(unit_vectors(clap)))
    assert torch.equal(out['v_w'],expected_w)
    assert model.layer_weights.grad is None
    assert out['features'].shape == (5,1024) and out['logit'].dtype == torch.bfloat16
    assert set(out) == {'v_w','v_c','features','logit'}
    assert losses['semantic'] == losses['bonafide'] == 0
    assert torch.equal(losses['total'], F.binary_cross_entropy_with_logits(
        out['logit'].float(),torch.tensor(labels).float()))
    losses['total'].backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert sum(p.numel() for p in model.parameters()) == 726766
    assert list(model.state_dict()) and all(k.startswith(('adapter.','classifier.')) or k=='layer_weights' for k in model.state_dict())
    with pytest.raises(ValueError,match='thirteen'):
        model(dict(wavlm=layers[:,-1],clap=clap))


def test_common_adapter_head_initialization_matches_existing_concat():
    fixed=unit_vectors(torch.randn(8,512))
    torch.manual_seed(1234);old=Ablation('A2',fixed);rng=torch.get_rng_state()
    torch.manual_seed(1234);new=train.models.build_model('WC1')
    assert torch.equal(torch.get_rng_state(),rng)
    for module in ('adapter','classifier'):
        left,right=getattr(old,module).state_dict(),getattr(new,module).state_dict()
        assert left.keys()==right.keys()
        assert all(torch.equal(v,right[k]) for k,v in left.items())


def bank(fold, *, full=True, n=7):
    result={}
    for d in train.core.FOLDS[fold]['sources']:
        for split in ('train','dev'):
            y=torch.arange(n)%2;ids=[f'{d}_{split}_{n-i:04}' for i in range(n)]
            result[d,split]=FeatureSplit(list(zip(ids,y.tolist())),ids,y,
                torch.arange(n)[:,None].repeat(1,3 if split=='train' else 1),
                torch.randn(n,13,768) if full else torch.randn(n,768),torch.randn(n,512))
    return result


def test_zero_initialized_global_softmax_and_no_input_dependent_router():
    model=train.models.build_model('WC1')
    assert torch.equal(model.layer_weights,torch.zeros(13))
    config=model.configuration()
    assert config['layer_weights_shared_across_recordings']
    assert config['learned_layer_parameters']==13 and not config['last_layer_only']
    assert not config['layer_moe'] and config['concepts'] is None
    assert not any('router' in k or 'expert' in k for k in model.state_dict())


def test_registry_restores_on_exception():
    before={k:getattr(train.core,k) for k in ('STUDY','CORE','FAMILY','FeatureBatches','verify_completion')}
    with pytest.raises(RuntimeError):
        with train.controls():
            raise RuntimeError('synthetic')
    assert all(getattr(train.core,k) is v for k,v in before.items())


def test_discarded_actual_source_preflight_math_on_cpu():
    with train.controls():
        p=train.core.preflight(bank('f1'),None,'f1','WC1',{'code_sha256':{}},'cpu',logging.getLogger('test'))
    assert p['passed'] and p['full_source_dev_reload_bit_exact']
    assert not p['probe_weights_used_for_final_training']
    assert p['losses']['semantic']==p['losses']['bonafide']==0


@pytest.mark.parametrize('fold',tuple(train.core.FOLDS))
def test_four_fold_selected_export_reload_and_calibration(tmp_path,fold):
    data=bank(fold);proof=tmp_path/'preflight.json'
    report=dict(passed=True,fold=fold,variant='WC1',device='cpu',trainable_parameters=726766,
        full_source_dev_reload_bit_exact=True,probe_weights_used_for_final_training=False,
        target_access=False,code_sha256={},cache_completion_sha256=None)
    train.core.save_json(proof,report)
    p=dict(code_sha256={},source_validation_record=str(proof),source_validation_sha256=train.core.checkpoint_digest(proof))
    run=tmp_path/'WC1'/fold/'1234'
    with train.controls():
        done=train.core.fit(data,None,run,fold,'WC1',p,'cpu',logging.getLogger('test'),max_epochs=1,patience=1)
        assert train.verify_completion(run,fold,'WC1',train.core.labels_for(data,fold))==done
        assert done['selected_checkpoint_reloaded_and_source_verified'] and not done['target_access']
        config=json.loads((run/'config.json').read_text())['model']
        assert not config['last_layer_only'] and not config['relations'] and not config['layer_moe']
        assert config['concepts'] is None and config['objective']=='detection BCE only'
        with pytest.raises(FileExistsError):
            train.core.fit(data,None,run,fold,'WC1',p,'cpu',logging.getLogger('test'),max_epochs=1)
        (run/'source_calibration.json').write_text('{}')
        with pytest.raises(ValueError):train.verify_completion(run,fold,'WC1',train.core.labels_for(data,fold))


@pytest.mark.parametrize('n',[1,132,135])
def test_source_target_bf16_parity_and_all_layers_required(n):
    ds=bank('f1',full=True,n=n)['asv2019','dev'];model=train.models.build_model('WC1').eval()
    arrays=dict(wavlm_layers=ds.wavlm.numpy(),clap_projected=ds.clap.numpy())
    with torch.inference_mode(), torch.autocast('cpu',dtype=torch.bfloat16):
        expected=torch.cat([model(batch)['logit'].float() for batch in FeatureBatches(
            [ds],'concat','cpu',training=False,seed=1234)])
    actual=ev.shared.score_arrays(model,arrays,'cpu',last_layer_only=False)
    assert np.array_equal(expected.numpy(),actual)
    ds.wavlm[:,:-1].fill_(float('nan'))
    with pytest.raises(ValueError,match='nonfinite'):
        ev.shared.score_arrays(model,arrays,'cpu',last_layer_only=False)


def test_failed_source_parity_blocks_target(tmp_path,monkeypatch):
    monkeypatch.setattr(ev,'OUTPUT',tmp_path/'eval');monkeypatch.setattr(ev,'guards',lambda *a:None)
    monkeypatch.setattr(ev,'verify_fit',lambda *a:(tmp_path,{}, {},SimpleNamespace(to=lambda *a:None)))
    monkeypatch.setattr(train,'wait_resources',lambda *a,**k:None);monkeypatch.setattr(ev.shared,'runtime',lambda:None)
    monkeypatch.setattr(ev.shared,'source_reload',lambda *a:{'passed':False})
    monkeypatch.setattr(ev.shared,'finish_evaluation',lambda *a,**k:pytest.fail('target opened'))
    with pytest.raises(ValueError,match='ALL-source parity'):ev.evaluate_one('f1','WC1',{},None,{})
    assert not (tmp_path/'eval').exists()


@pytest.mark.parametrize('bad',['exit','logger','incomplete'])
def test_failed_bound_producer_blocks_target(tmp_path,monkeypatch,bad):
    monkeypatch.setattr(train,'LAUNCH',tmp_path)
    x=dict(process_exit=0,logger_exit=0,verified_complete=True)
    if bad=='exit':x['process_exit']=1
    if bad=='logger':x['logger_exit']=1
    train.core.save_json(tmp_path/'exit.json',x)
    train.core.save_json(tmp_path/'complete.json',dict(completed_fits=3 if bad=='incomplete' else 4))
    monkeypatch.setattr(ev,'canonical_score_labels',lambda *a:pytest.fail('producer bypassed'))
    with pytest.raises(ValueError,match='producer required'):ev.verify_fit('f1','WC1')
