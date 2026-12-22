"""F4 evaluation must gate targets on completed source evidence and preserve it."""

import copy
import json

import pytest
import torch

from audio_deepfake_detection.protocol import FOLDS
from scripts.ssl_gating import evaluate_last_f4 as evaluate


def config():
    return dict(fold='f4', seed=1234, run_name='ssl_gating_last', model_name='SSLFeatureGating',
        model_config=evaluate.LAST_MODEL_CONFIG, precision='BF16_autocast_FP32_pooling_losses_scores',
        trainable_parameters=15241090,total_parameters=318083586,sources=list(FOLDS['f4']['sources']),
        target_domain='asv2019',target_access=False,train_max_seconds=20,eval_batch_size=1,batch_size=24,
        learning_rate=3e-6,weight_decay=1e-4,optimizer='Adam',scheduler='constant',maximum_epochs=10,
        patience=3,loss='weighted_CE_0.9_0.1_plus_CKA_coefficient1',
        selection='strict_equal_domain_macro_source_dev_eer_ties_earlier',deterministic_algorithms=True,
        cublas_workspace=':4096:8',allocator='max_split_size_mb:128',torch=str(torch.__version__),
        cuda=torch.version.cuda,transformers=__import__('transformers').__version__)


@pytest.mark.parametrize('field,value',[('fold','f3'),('seed',1235),('train_max_seconds',4),
    ('trainable_parameters',2644866),('batch_size',5),('precision','float32'),
    ('target_domain','asv5'),('deterministic_algorithms',False),('torch','changed')])
def test_checkpoint_scope_recipe_gates(field,value):
    state=dict(config=config(),fold='f4',epoch=8,macro_dev_eer=.1)
    done=dict(best_epoch=8,best_macro_source_dev_eer=.1,target_access=False,
              selected_checkpoint_reloaded_and_source_verified=True)
    evaluate.verify_checkpoint(state,done)
    state['config'][field]=value
    with pytest.raises(ValueError):evaluate.verify_checkpoint(state,done)


@pytest.mark.parametrize('change',['exit','not_complete','target','hash'])
def test_successful_hash_bound_recovery_producer_required(change):
    exit_record=dict(trainer_exit=0,verified_complete=True,target_access=False)
    complete_record=dict(training_completion_sha256='sha',target_access=False)
    evaluate.verify_producer(exit_record,complete_record,'sha')
    if change=='exit':exit_record['trainer_exit']=-11
    if change=='not_complete':exit_record['verified_complete']=False
    if change=='target':exit_record['target_access']=True
    if change=='hash':complete_record['training_completion_sha256']='other'
    with pytest.raises(ValueError):evaluate.verify_producer(exit_record,complete_record,'sha')


def test_existing_output_is_not_overwritten(tmp_path,monkeypatch):
    out=tmp_path/'evaluations/f4/1234';out.mkdir(parents=True)
    launch=tmp_path/'launch';launch.mkdir()
    marker=out/'metrics.json';marker.write_text('original')
    monkeypatch.setattr(evaluate,'OUT',out);monkeypatch.setattr(evaluate,'LAUNCH',launch)
    monkeypatch.setattr(evaluate,'source_gate',lambda:pytest.fail('Existing output reached source gate'))
    with pytest.raises(FileExistsError):evaluate.main()
    assert marker.read_text()=='original'


def test_bad_producer_precedes_gpu_and_target(tmp_path,monkeypatch):
    train=tmp_path/'train';train.mkdir();recovery=tmp_path/'recovery';recovery.mkdir()
    (train/'training_complete.json').write_text('{}')
    (recovery/'exit.json').write_text(json.dumps(dict(trainer_exit=-11,verified_complete=False,target_access=False)))
    (recovery/'complete.json').write_text('{}')
    monkeypatch.setattr(evaluate,'TRAIN',train);monkeypatch.setattr(evaluate,'RECOVERY',recovery)
    monkeypatch.setattr(evaluate,'check_guards',lambda:None);monkeypatch.setattr(evaluate,'verify_inputs',lambda:None)
    monkeypatch.setattr(evaluate.torch,'load',lambda *a,**k:pytest.fail('Bad producer reached model'))
    monkeypatch.setattr(evaluate,'read_dataset',lambda *a,**k:pytest.fail('Bad producer opened target'))
    with pytest.raises(ValueError,match='producer'):evaluate.source_gate()
    assert not (tmp_path/'target_scores.csv').exists()


def test_launch_bound_input_change_refused(tmp_path,monkeypatch):
    launch=tmp_path/'launch';launch.mkdir();artifact=tmp_path/'saved.csv';artifact.write_text('changed')
    (launch/'input_sha256.json').write_text(json.dumps({'saved.csv':'oldhash'}))
    monkeypatch.setattr(evaluate,'ROOT',tmp_path);monkeypatch.setattr(evaluate,'LAUNCH',launch)
    with pytest.raises(ValueError,match='Launch-bound'):evaluate.verify_inputs()


def test_training_and_evaluation_paths_are_separate():
    assert evaluate.TRAIN != evaluate.OUT
    assert evaluate.OUT == evaluate.ROOT/'outputs/ssl_gating_last/evaluations/f4/1234'
