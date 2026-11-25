"""Two-expert10s recipe/view parity, source-only fit and resource reservations."""
import json
import pytest
import torch
from audio_deepfake_detection.lacf.model import unit_vectors
from audio_deepfake_detection.lacf.probes import FeatureBatches
from scripts.lacf_moe import train_two_experts_10s as runner
from scripts.feature_cache import train_heads_4s as core
from tests.experiments.lacf_layer_average.test_ten_second import source_bank


def test_sampler_and_ten_second_recipe_match_main():
    torch.set_num_threads(2); data=source_bank()
    original=FeatureBatches([data[d,'train'] for d in core.FOLDS['f1']['sources']],
                          'concat','cpu',training=True,seed=1234,batch_size=132)
    with runner.bindings():
        config=core.recipe('lacf_moe'); candidate=core.batches(data,'f1',config,'cpu',training=True,seed=1234)
        for _ in range(2):
            left,right=list(original),list(candidate)
            assert all(torch.equal(a[k],b[k]) for a,b in zip(left,right) for k in a)
        assert config['segment_seconds']==10 and config['expert_count']==2
        assert config['groups']==[[0,6],[6,13]] and config['trainable_parameters']==865897
        assert config['precision'].startswith('BF16') and config['loss']=='detection BCE only'
        assert config['batch_size']==132 and config['sampling']=='domain_class'
        assert config['lr']==3e-4 and config['weight_decay']==1e-4
        assert config['max_epochs']==30 and config['patience']==5


def test_fresh_selected_source_reload_and_canonical_exports(tmp_path):
    torch.set_num_threads(2); original=(core.factory,core.recipe,core.batches,core.train_epoch)
    out=tmp_path/'f1/1234'
    with runner.bindings():
        done=core.fit(source_bank(),unit_vectors(torch.randn(8,512)),'lacf_moe','f1',1234,
                      out,{'cache':'synthetic10s'},'cpu',max_epochs=1)
        with pytest.raises(FileExistsError):
            core.fit(source_bank(),unit_vectors(torch.randn(8,512)),'lacf_moe','f1',1234,
                     out,{'cache':'synthetic10s'},'cpu',max_epochs=1)
    assert original==(core.factory,core.recipe,core.batches,core.train_epoch)
    assert done['full_source_scores_bit_exact'] and done['selected_checkpoint_reloaded_and_source_verified']
    assert done['target_access'] is False and len(done['source_scores_sha256'])==3
    config=json.loads((out/'config.json').read_text())
    assert config['model']['expert_count']==2 and config['segment_seconds']==10
    assert config['model']['trainable_parameters']==865897


def test_resource_reservations_keep_existing_peaks():
    state={'running':{'f4':10},'pending':[],'worker_allocator_budget_gib':9}
    assert runner.required_free_gpu(state,{10:8,20:11,30:4.5},[20],[30])==pytest.approx(9.9)
    assert runner.required_free_gpu({}, {}, [], [])==2
