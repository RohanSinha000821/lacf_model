"""CUDA-hidden tests of isolated F4 scope, canonical export order and run refusal."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from audio_deepfake_detection.metrics import calibrate_source_scores, write_score_csv
from audio_deepfake_detection.protocol import dataset_root, utterance_id
from scripts.sam_aasist.train import source_identity
from scripts.ssl_gating import train_last_f4 as train


def source_rows(root, domain='speechfake'):
    return [(dataset_root(root, domain)/f'{name}.wav', y) for name,y in [('z',1),('a',0),('m',1),('b',0)]]


def test_fixed_f4_scope_and_recipe():
    assert tuple(train.SOURCES) == ('asv5','cfad','speechfake')
    assert train.BASE == train.ROOT/'outputs/ssl_gating_last/f4'
    assert train.TRAINABLE_PARAMETERS == 15241090
    assert train.LAST_MODEL_CONFIG['trainable_encoder_blocks'] == [23]
    assert train.LEARNING_RATE == 3e-6 and train.WEIGHT_DECAY == 1e-4
    assert train.MAX_EPOCHS == 10 and train.PATIENCE == 3


def test_export_keeps_unsorted_canonical_order_and_exact_calibration(tmp_path, monkeypatch):
    monkeypatch.setattr(train,'DATA',tmp_path)
    scores=np.array([2.125,-3.5,1.125,-2.],dtype=np.float32)
    scored={}
    for domain in train.SOURCES:
        rows=source_rows(tmp_path,domain);p=tmp_path/f'{domain}.csv'
        write_score_csv(p,((utterance_id(audio,domain,tmp_path),domain,label,float(score))
                          for (audio,label),score in zip(rows,scores)))
        labels,actual=train.read_ordered_export(p,domain,rows)
        assert np.array_equal(actual,scores) and labels.tolist()==[1,0,1,0]
        scored[domain]=(labels,actual)
    expected={d:(np.array([1,0,1,0]),scores) for d in train.SOURCES}
    assert calibrate_source_scores(scored)==calibrate_source_scores(expected)


@pytest.mark.parametrize('corruption',['same_label_swap','duplicate','missing','foreign','label','domain','nan'])
def test_export_rejects_canonical_corruption(tmp_path,monkeypatch,corruption):
    monkeypatch.setattr(train,'DATA',tmp_path)
    records=source_rows(tmp_path);p=tmp_path/'source.csv'
    rows=[{'utterance_id':utterance_id(a,'speechfake',tmp_path),'dataset':'speechfake','label':y,'raw_score':1.}
          for a,y in records]
    if corruption=='same_label_swap':rows[0],rows[2]=rows[2],rows[0]
    elif corruption=='duplicate':rows[2]=rows[0].copy()
    elif corruption=='missing':rows.pop()
    elif corruption=='foreign':rows[0]['utterance_id']='foreign.wav'
    elif corruption=='label':rows[0]['label']=0
    elif corruption=='domain':rows[0]['dataset']='asv2019'
    else:rows[0]['raw_score']='nan'
    with p.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    with pytest.raises(ValueError):train.read_ordered_export(p,'speechfake',records)


def test_membership_refuses_wrong_domain_or_reordered_ids(tmp_path,monkeypatch):
    monkeypatch.setattr(train,'DATA',tmp_path)
    records={d:{s:source_rows(tmp_path,d) for s in ['train','dev']} for d in train.SOURCES}
    ready={'source_identity':source_identity(records,tmp_path)}
    train.verify_membership(records,ready)
    records['asv5']['dev'].reverse()
    with pytest.raises(ValueError,match='membership'):train.verify_membership(records,ready)


@pytest.mark.parametrize('complete',[False,True])
def test_existing_run_refused_before_cuda(tmp_path,monkeypatch,complete):
    run=tmp_path/'1234';run.mkdir()
    if complete:(run/'training_complete.json').write_text('{}')
    monkeypatch.setattr(train,'RUN',run)
    monkeypatch.setattr(sys,'argv',['train_last_f4'])
    monkeypatch.setattr(train.torch.cuda,'is_available',lambda:pytest.fail('Existing run reached CUDA'))
    with pytest.raises(FileExistsError):train.main()


def test_recovery_rejects_foreign_fold(tmp_path,monkeypatch):
    monkeypatch.setattr(train,'RUN',tmp_path)
    (tmp_path/'config.json').write_text('{}')
    from audio_deepfake_detection.protocol import checkpoint_digest
    state={'format_version':1,'config_sha256':checkpoint_digest(tmp_path/'config.json'),'config':{'fold':'f3'}}
    with pytest.raises(ValueError,match='mismatch'):train.verify_recovery(state,{'fold':'f3'})


def test_actual_precision_flag_setup_without_cuda_allocation(monkeypatch):
    before=(train.torch.backends.cuda.matmul.allow_tf32,
            train.torch.are_deterministic_algorithms_enabled())
    monkeypatch.setattr(train.torch.cuda,'_lazy_init',lambda:pytest.fail('Numerics setup allocated CUDA'))
    try:
        train.configure_numerics()
        assert train.torch.backends.cuda.matmul.allow_tf32 is False
        assert train.torch.backends.cudnn.deterministic is True
        assert train.torch.backends.cudnn.benchmark is False
        assert train.torch.are_deterministic_algorithms_enabled()
    finally:
        train.torch.backends.cuda.matmul.allow_tf32=before[0]
        train.torch.use_deterministic_algorithms(before[1])
