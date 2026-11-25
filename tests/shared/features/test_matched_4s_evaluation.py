"""Matched physical intervals, provenance and real two-model metric exports."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from audio_deepfake_detection.features.frozen_4s import SingleCropDataset
from audio_deepfake_detection.lacf.model import unit_vectors
from audio_deepfake_detection.protocol import checkpoint_digest
from scripts.feature_cache import evaluate_4s as e
from scripts.feature_cache import train_heads_4s as t
from tests.shared.features.test_train_heads_4s import bank


def test_both_encoders_receive_same_centered_four_seconds(tmp_path):
    rate=32000;p=tmp_path/'six.wav';wave=np.linspace(-.5,.5,6*rate,dtype=np.float32)
    sf.write(p,wave,rate,subtype='FLOAT')
    row=SingleCropDataset([(str(p),1)],['speechfake/test/a'],training=False)[0]
    assert row['intervals']==[[32000,128000]]
    w,c,label=row['views'][0]
    assert w.shape==(64000,)and c.shape==(192000,)and label==1


def target_cache(tmp_path,monkeypatch):
    source=tmp_path/'source';source.mkdir();(source/'config.json').write_text('{}')
    monkeypatch.setattr(e,'SOURCE',source)
    directory=tmp_path/'target';directory.mkdir()
    expected={f't{i}.wav':i%2 for i in range(8)}
    rows=[{'index':i,'id':f'speechfake/test/{s}','label':label,'frames':96000,'rate':16000,
           'intervals':[[16000,64000]],'view_rows':[0]}for i,(s,label)in enumerate(expected.items())]
    rng=np.random.default_rng(12);arrays={'wavlm_layers':rng.normal(size=(8,13,768)).astype(np.float32),
                                        'clap_projected':rng.normal(size=(8,512)).astype(np.float32)}
    chunk=e.write_chunk(directory,0,rows,arrays)
    config={'schema':e.SCHEMA,'domain':'speechfake','split':'test','segment_seconds':4,
            'wavlm_revision':e.WAVLM_REVISION,'clap_revision':e.CLAP_REVISION,'encoder_batch':16,
            'source_config_sha256':checkpoint_digest(source/'config.json')}
    e.save_json(directory/'config.json',config)
    done={'schema':e.SCHEMA,'records':8,'chunks':[chunk],'config_sha256':checkpoint_digest(directory/'config.json'),
          'canonical_ids_labels_sha256':hashlib.sha256(json.dumps(list(expected.items())).encode()).hexdigest()}
    e.save_json(directory/'complete.json',done)
    monkeypatch.setattr(e,'canonical_score_labels',lambda *a,**k:expected)
    return directory,expected,arrays


def test_shared_cache_payload_and_center_semantics(tmp_path,monkeypatch):
    directory,expected,arrays=target_cache(tmp_path,monkeypatch)
    ids,observed=next(e.iter_target(directory,tmp_path))
    assert ids==list(expected)and all(np.array_equal(arrays[k],observed[k])for k in arrays)
    folder=directory/'chunk_00000';meta=e.read(folder/'records.json');meta[0]['intervals']=[[0,64000]]
    (folder/'records.json').write_text(json.dumps(meta))
    marker=e.read(folder/'complete.json');marker['files_sha256']['records.json']=checkpoint_digest(folder/'records.json')
    (folder/'complete.json').write_text(json.dumps(marker))
    done=e.read(directory/'complete.json');done['chunks'][0]['completion_sha256']=checkpoint_digest(folder/'complete.json')
    (directory/'complete.json').write_text(json.dumps(done))
    with pytest.raises(ValueError,match='Wrong centered crop'):list(e.iter_target(directory,tmp_path))


def test_failed_gate_keeps_targets_unopened(monkeypatch):
    monkeypatch.setattr(e,'canonical_score_labels',lambda *a,**k:pytest.fail('Target opened'))
    with pytest.raises(ValueError,match='Source gate failed'):e.extract_target('f1',None,None,{'passed':False})
    with pytest.raises(ValueError,match='Source gate failed'):e.evaluate_case('lacf_moe','f1',(None,None,None,{'passed':False}),None)


def test_failed_training_producer_never_unlocks_queue(tmp_path,monkeypatch):
    families={'lacf_moe':tmp_path/'training'};monkeypatch.setattr(e,'FAMILIES',families);monkeypatch.setattr(e,'guards',lambda:None)
    p=families['lacf_moe']/'f1/launch';p.mkdir(parents=True);e.save_json(p/'exit.json',{'verified_complete':False})
    with pytest.raises(RuntimeError,match='producer failed'):e.wait_training()


@pytest.mark.parametrize('name',['wavlm_wa','lacf_moe'])
def test_actual_selected_source_proof_and_matched_metrics(tmp_path,monkeypatch,name):
    from scripts import evaluate_scores
    b=bank();prototypes=unit_vectors(torch.randn(8,512));family=tmp_path/'trained';run=family/'f1/1234'
    source=tmp_path/'source';source.mkdir()
    for filename in ['config.json','complete.json']:(source/filename).write_text('{}')
    np.save(source/'prototypes.npy',prototypes.numpy())
    provenance={'cache':str(source),'config_sha256':checkpoint_digest(source/'config.json'),'completion_sha256':checkpoint_digest(source/'complete.json')}
    done=t.fit(b,prototypes,name,'f1',1234,run,provenance,'cpu',max_epochs=1)
    monkeypatch.setattr(e,'SOURCE',source);monkeypatch.setattr(e,'verify_cache_header',lambda *a:({},{}))
    monkeypatch.setattr(e,'FAMILIES',{name:family});monkeypatch.setattr(e,'EVALUATIONS',{name:tmp_path/'eval'})
    monkeypatch.setattr(e,'LAUNCH',tmp_path/'launch');(tmp_path/'launch').mkdir();monkeypatch.setattr(e,'guards',lambda:None)
    expected={f't{i}.wav':i%2 for i in range(8)}
    def canonical(domain,split,*a,**k):
        return expected if split=='test'else dict(zip(b[domain,'dev'].ids,b[domain,'dev'].labels.tolist()))
    monkeypatch.setattr(e,'canonical_score_labels',canonical);monkeypatch.setattr(evaluate_scores,'canonical_score_labels',canonical)
    model,config,verified=e.verify_training(name,'f1')
    validation=e.verify_source_head(model,run,'f1',config,b,'cpu');assert validation['passed']
    directory=tmp_path/'target';directory.mkdir();e.save_json(directory/'complete.json',{'records':8})
    rng=np.random.default_rng(77);arrays={'wavlm_layers':rng.normal(size=(8,13,768)).astype(np.float32),'clap_projected':rng.normal(size=(8,512)).astype(np.float32)}
    monkeypatch.setattr(e,'iter_target',lambda *a:iter([(list(expected),arrays)]))
    scores=e.score_arrays(model,arrays,config,'cpu')
    assert np.array_equal(scores,torch.from_numpy(scores).bfloat16().float().numpy())
    e.evaluate_case(name,'f1',(model,config,verified,validation),directory,device='cpu',bootstrap_resamples=3)
    out=tmp_path/'eval/f1/1234';report=e.read(out/'metrics.json')
    assert len(report['confidence_intervals']['intervals'])==20
    assert checkpoint_digest(out/'source_calibration.json')==done['source_calibration_sha256']
    assert e.read(out/'evaluation_config.json')['inference']['matched_duration_for_both_models']
    _,exported=e.read_score_csv(out/'target_scores.csv','speechfake',expected_labels=expected)
    assert np.array_equal(exported,scores)
    # Changed source checkpoint/export bytes must block reuse.
    p=run/'source_dev_asv2019.csv';p.write_text(p.read_text()+'\n')
    with pytest.raises(ValueError,match='Source score changed'):e.verify_training(name,'f1')
