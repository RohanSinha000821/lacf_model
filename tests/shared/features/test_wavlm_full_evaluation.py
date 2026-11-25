"""Full-audio/cache preservation and source gates for frozen Base+ evaluation."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
from transformers import Wav2Vec2FeatureExtractor

from audio_deepfake_detection.protocol import checkpoint_digest
from audio_deepfake_detection.sota.wavlm_wa_frozen import FrozenWavLMBasePlusWA
from scripts.feature_cache import evaluate_wavlm_full as evaluator
from scripts.feature_cache import train_heads_4s as trainer
from audio_deepfake_detection.lacf.probes import FeatureSplit


def processor():
    return Wav2Vec2FeatureExtractor(feature_size=1,sampling_rate=16000,padding_value=0.,
                                    do_normalize=False,return_attention_mask=True)


def test_full_recording_over_four_seconds_is_never_cropped_or_padded(tmp_path):
    rate=32000;wave=np.linspace(-.5,.5,6*rate,dtype=np.float32)
    path=tmp_path/'long.wav';sf.write(path,np.stack([wave,wave*.5],1),rate,subtype='FLOAT')
    row=evaluator.WavLMRecordingDataset([(str(path),1)],['target/a'],processor())[0]
    assert row['frames']==6*rate and row['intervals']==[[0,6*rate]]
    assert row['resampled_samples']==96000 and row['wavlm']['input_values'].shape==(1,96000)
    assert row['wavlm']['attention_mask'].bool().all()
    expected=evaluator.resample_audio(torch.from_numpy(np.stack([wave,wave*.5],1)).mean(1),rate,16000)
    assert torch.equal(row['wavlm']['input_values'][0],expected)


def test_invalid_short_recording_fails_instead_of_skipping(tmp_path):
    p=tmp_path/'short.wav';sf.write(p,np.zeros(100,np.float32),16000)
    with pytest.raises(ValueError,match='no input may be skipped'):
        evaluator.WavLMRecordingDataset([(str(p),0)],['a'],processor())[0]


def test_reusable_full_cache_checks_payloads_and_physical_interval(tmp_path,monkeypatch):
    cache=tmp_path/'features';cache.mkdir();ids=['a','b'];meta=[{'index':i,'id':f'speechfake/test/{x}',
        'label':i,'frames':96000,'rate':16000,'intervals':[[0,96000]],'resampled_samples':96000}for i,x in enumerate(ids)]
    array=np.random.default_rng(1).normal(size=(2,13,768)).astype(np.float32)
    descriptor=evaluator.write_target_chunk(cache,0,meta,array)
    config={'schema':evaluator.SCHEMA,'domain':'speechfake','split':'test','wavlm_revision':evaluator.WAVLM_REVISION,
            'encoder_batch_size':1,'input_policy':'complete physical recording; no crop or padding'}
    evaluator.save_json(cache/'config.json',config)
    expected=dict(zip(ids,[0,1]));monkeypatch.setattr(evaluator,'canonical_score_labels',lambda *a,**k:expected)
    done={'schema':evaluator.SCHEMA,'records':2,'chunks':[descriptor],'config_sha256':checkpoint_digest(cache/'config.json'),
          'canonical_ids_labels_sha256':hashlib.sha256(json.dumps(list(expected.items())).encode()).hexdigest()}
    evaluator.save_json(cache/'complete.json',done)
    result=list(evaluator.iter_target_cache(cache,tmp_path));assert result[0][0]==ids and np.array_equal(result[0][1],array)
    # Recompute the complete hash chain: the semantic interval check must still fail.
    folder=cache/'chunk_00000';meta[0]['intervals']=[[16000,64000]]
    (folder/'records.json').write_text(json.dumps(meta))
    marker=evaluator.read(folder/'complete.json');marker['files_sha256']['records.json']=checkpoint_digest(folder/'records.json')
    (folder/'complete.json').write_text(json.dumps(marker));done['chunks'][0]['completion_sha256']=checkpoint_digest(folder/'complete.json')
    (cache/'complete.json').write_text(json.dumps(done))
    with pytest.raises(ValueError,match='Full recording/canonical'):
        list(evaluator.iter_target_cache(cache,tmp_path))


def test_chunk_rejects_crop_and_overwrite(tmp_path):
    meta=[{'frames':90000,'intervals':[[0,64000]]}]
    array=np.zeros((1,13,768),np.float32)
    with pytest.raises(ValueError,match='cropped'):evaluator.write_target_chunk(tmp_path,0,meta,array)
    meta[0]['intervals']=[[0,90000]];evaluator.write_target_chunk(tmp_path,0,meta,array)
    with pytest.raises(FileExistsError):evaluator.write_target_chunk(tmp_path,0,meta,array)


def test_actual_bf16_scores_and_reload_with_96_batch_policy(tmp_path):
    torch.manual_seed(1);m=FrozenWavLMBasePlusWA().eval()
    array=np.random.default_rng(9).normal(size=(101,13,768)).astype(np.float32)
    a=evaluator.score_array(m,array,'cpu')
    assert a.dtype==np.float32 and np.array_equal(a,torch.from_numpy(a).bfloat16().float().numpy())
    p=tmp_path/'model.pt';torch.save(m.state_dict(),p);other=FrozenWavLMBasePlusWA().eval();other.load_state_dict(torch.load(p,weights_only=True))
    assert np.array_equal(a,evaluator.score_array(other,array,'cpu'))


def test_failed_source_gate_never_reads_target(tmp_path,monkeypatch):
    monkeypatch.setattr(evaluator,'EVALUATIONS',tmp_path/'outputs')
    def forbidden(*a,**k):pytest.fail('Target accessed before source gate')
    monkeypatch.setattr(evaluator,'canonical_score_labels',forbidden)
    with pytest.raises(ValueError,match='Source validation failed'):
        evaluator.evaluate_fold('f1',None,None,None,{'passed':False},None,None)
    with pytest.raises(ValueError,match='Source gate failed'):
        list(evaluator.target_features('f1',None,None,{'passed':False}))
    assert not(tmp_path/'outputs').exists()


def synthetic_bank():
    torch.manual_seed(1234)
    return {(d,s):FeatureSplit([(f'{i}.wav',i%2)for i in range(8)],[f'{i}.wav'for i in range(8)],
        torch.tensor([0,1]*4),torch.arange(8)[:,None],torch.randn(8,13,768),torch.randn(8,512))
        for d in trainer.FOLDS['f1']['sources']for s in ['train','dev']}


def test_fresh_full_source_scores_pass_and_tamper_holds_target(tmp_path):
    bank=synthetic_bank();run=tmp_path/'f1/1234'
    trainer.fit(bank,torch.zeros(8,512),'wavlm_wa','f1',1234,run,{},'cpu',max_epochs=1)
    model=FrozenWavLMBasePlusWA().eval();model.load_state_dict(torch.load(run/'best.pt',weights_only=True)['model_state_dict'])
    proof=evaluator.verify_source_head(model,run,'f1',trainer.recipe('wavlm_wa'),bank,'cpu')
    assert proof['passed']and len(proof['checks'])==3
    with torch.no_grad():model.classifier.weight[1].add_(.2)
    with pytest.raises(ValueError,match='target remains unopened'):
        evaluator.verify_source_head(model,run,'f1',trainer.recipe('wavlm_wa'),bank,'cpu')


def test_completed_training_recipe_checkpoint_scores_and_cache_bound(tmp_path,monkeypatch):
    bank=synthetic_bank();cache=tmp_path/'cache';cache.mkdir()
    for name in ['config.json','complete.json']:(cache/name).write_text('{}')
    proof={'cache':str(cache),'config_sha256':checkpoint_digest(cache/'config.json'),'completion_sha256':checkpoint_digest(cache/'complete.json')}
    run=tmp_path/'f1/1234';trainer.fit(bank,torch.zeros(8,512),'wavlm_wa','f1',1234,run,proof,'cpu',max_epochs=1)
    monkeypatch.setattr(evaluator,'SOURCE_CACHE',cache)
    monkeypatch.setattr(evaluator,'verify_cache_header',lambda p:({},{}))
    monkeypatch.setattr(evaluator,'canonical_score_labels',lambda d,s,r:dict(zip(bank[d,'dev'].ids,bank[d,'dev'].labels.tolist())))
    model,config,done=evaluator.verify_training(run,'f1')
    assert done['best_epoch']==1 and config['model']['trainable_parameters']==1551
    p=run/'source_dev_asv2019.csv';p.write_text(p.read_text()+'\n')
    with pytest.raises(ValueError,match='Source scores changed'):evaluator.verify_training(run,'f1')


def test_end_to_end_metrics_export_preserves_calibration_and_actual_bf16(tmp_path,monkeypatch):
    from scripts import evaluate_scores
    bank=synthetic_bank();family=tmp_path/'trained';run=family/'f1/1234'
    done=trainer.fit(bank,torch.zeros(8,512),'wavlm_wa','f1',1234,run,{},'cpu',max_epochs=1)
    model=FrozenWavLMBasePlusWA().eval();model.load_state_dict(torch.load(run/'best.pt',weights_only=True)['model_state_dict'])
    validation=evaluator.verify_source_head(model,run,'f1',trainer.recipe('wavlm_wa'),bank,'cpu')
    monkeypatch.setattr(evaluator,'FAMILY',family);monkeypatch.setattr(evaluator,'EVALUATIONS',tmp_path/'eval')
    monkeypatch.setattr(evaluator,'TARGET_CACHE',tmp_path/'features');monkeypatch.setattr(evaluator,'LAUNCH',tmp_path/'launch')
    (tmp_path/'launch').mkdir();monkeypatch.setattr(evaluator,'guards',lambda:None)
    expected={f't{i}.wav':i%2 for i in range(8)}
    def canonical(d,s,r):
        return expected if s=='test'else dict(zip(bank[d,'dev'].ids,bank[d,'dev'].labels.tolist()))
    monkeypatch.setattr(evaluator,'canonical_score_labels',canonical)
    monkeypatch.setattr(evaluate_scores,'canonical_score_labels',canonical)
    real_score=evaluator.score_array
    monkeypatch.setattr(evaluator,'score_array',lambda m,a,d:real_score(m,a,'cpu'))
    array=np.random.default_rng(456).normal(size=(8,13,768)).astype(np.float32)
    def features(*args):
        path=tmp_path/'features/speechfake/test';path.mkdir(parents=True)
        yield list(expected),array
        evaluator.save_json(path/'complete.json',{'records':8,'input_policy':'full recording'})
    monkeypatch.setattr(evaluator,'target_features',features)
    evaluator.evaluate_fold('f1',model,trainer.recipe('wavlm_wa'),done,validation,None,None,bootstrap_resamples=3)
    output=tmp_path/'eval/f1/1234';report=json.loads((output/'metrics.json').read_text())
    assert report['fold']=='f1'and report['confidence_intervals']['resamples']==3
    assert len(report['confidence_intervals']['intervals'])==20
    assert checkpoint_digest(output/'source_calibration.json')==done['source_calibration_sha256']
    result=json.loads((output/'evaluation_complete.json').read_text());assert result['no_target_tuning']
    labels,scores=evaluator.read_score_csv(output/'target_scores.csv','speechfake',expected_labels=expected)
    assert np.array_equal(scores,real_score(model,array,'cpu'))
