"""Two/four-expert4s source fits retain the original backend, recipe and gates."""
import json

import pytest
import torch

from audio_deepfake_detection.lacf.model import unit_vectors
from audio_deepfake_detection.lacf_moe.model import LACFMoE
from audio_deepfake_detection.lacf_moe.expert_counts import TwoExpertDetector,TWO_GROUPS,TWO_PARAMETERS
from audio_deepfake_detection.experiments.layer_fusion.four_experts import FourExpertDetector
from scripts.lacf_moe import train_experts_4s as runner
from scripts.feature_cache import train_heads_4s as core
from tests.shared.features.test_train_heads_4s import bank


def test_two_groups_cover_all_thirteen_once_and_route_uniformly():
    assert [i for start,end in TWO_GROUPS for i in range(start,end)]==list(range(13))
    prototypes=unit_vectors(torch.randn(8,512));model=TwoExpertDetector(prototypes)
    assert sum(p.numel()for p in model.parameters())==TWO_PARAMETERS==865897
    batch={'wavlm':torch.randn(6,13,768),'clap':torch.randn(6,512)}
    with torch.autocast('cpu',dtype=torch.bfloat16):output=model(batch)
    assert output['logit'].dtype==torch.bfloat16
    assert output['routing'].dtype==torch.float32
    assert torch.equal(output['routing'],torch.full((6,2),.5))
    loss=model.objective(output,torch.tensor([0,1,0,1,0,1]))['total'];loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all()for p in model.layer_fusion.parameters())
    assert model.configuration()['objective']=='detection BCE only'


def test_two_experts_preserve_common_backend_and_initialization_rng():
    prototypes=unit_vectors(torch.randn(8,512))
    torch.manual_seed(1234);reference=LACFMoE(prototypes);after=torch.rand(4)
    torch.manual_seed(1234);candidate=TwoExpertDetector(prototypes);other=torch.rand(4)
    assert torch.equal(after,other)
    assert all(torch.equal(v,candidate.backend.state_dict()[k])for k,v in reference.backend.state_dict().items())
    for i in range(2):
        assert all(torch.equal(v,candidate.layer_fusion.experts[i].state_dict()[k])for k,v in reference.layer_fusion.experts[i].state_dict().items())


@pytest.mark.parametrize('count',[2,4])
def test_fresh_one_epoch_selected_reload_export_and_recipe(tmp_path,count):
    source=bank();prototypes=unit_vectors(torch.randn(8,512));out=tmp_path/str(count)/'f1/1234'
    old_factory,old_recipe=core.factory,core.recipe
    original=core.recipe('lacf_moe')
    with runner.bindings(count):
        config=core.recipe('lacf_moe')
        for key in ['batch_size','sampling','optimizer','lr','weight_decay','scheduler','max_epochs','patience','loss','precision','train_views','dev_views']:
            assert config[key]==original[key]
        model=core.factory('lacf_moe',prototypes)
        assert isinstance(model,TwoExpertDetector if count==2 else FourExpertDetector)
        done=core.fit(source,prototypes,'lacf_moe','f1',1234,out,{'cache':'synthetic4s'},'cpu',max_epochs=1)
    assert core.factory is old_factory and core.recipe is old_recipe
    assert done['full_source_scores_bit_exact']and done['selected_checkpoint_reloaded_and_source_verified']
    assert done['target_access']is False and done['best_epoch']==1
    saved=json.loads((out/'config.json').read_text())
    assert saved['expert_count']==count and saved['model']['trainable_parameters']==runner.PARAMETERS[count]
    assert len(done['source_scores_sha256'])==3


def test_bindings_restore_even_on_failure():
    old_factory,old_recipe=core.factory,core.recipe
    with pytest.raises(RuntimeError):
        with runner.bindings(2):raise RuntimeError('test')
    assert core.factory is old_factory and core.recipe is old_recipe
    with pytest.raises(ValueError):
        with runner.bindings(3):pass
