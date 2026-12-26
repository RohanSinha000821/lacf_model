import json
import numpy as np
import pytest
import torch

from audio_deepfake_detection.experiments.clap_adapter.model import AdapterMoE, VARIANTS
from audio_deepfake_detection.experiments.clap_adapter.scoring import METHODS, compare, transform
from audio_deepfake_detection.lacf.model import unit_vectors
from audio_deepfake_detection.lacf_moe.model import LACFMoE
from audio_deepfake_detection.metrics import calibrate_source_scores, evaluate_transfer
from scripts.experiments.clap_adapter import train
from scripts.feature_cache import train_heads_4s as core
from tests.experiments.lacf_layer_average.test_ten_second import source_bank


def test_initial_clap_path_exact_and_control_has_no_clap_dependency():
    torch.set_num_threads(2)
    prototypes = unit_vectors(torch.randn(8, 512))
    torch.manual_seed(1234)
    original = LACFMoE(prototypes).eval()
    torch.manual_seed(1234)
    adapted = AdapterMoE(prototypes, 'clap_adapter').eval()
    batch = {'wavlm': torch.randn(7, 13, 768), 'clap': torch.randn(7, 512)}
    for k, v in original.state_dict().items():
        assert torch.equal(v, adapted.state_dict()[k])
    with torch.autocast('cpu', dtype=torch.bfloat16):
        a, b = original(batch), adapted(batch)
    assert all(torch.equal(a[k], b[k]) for k in ('p_c', 'p_w', 'features', 'logit'))
    torch.manual_seed(1234)
    control = AdapterMoE(prototypes, 'matched_wavlm_adapter').eval()
    altered = {**batch, 'clap': torch.randn(7, 512) * 100}
    with torch.autocast('cpu', dtype=torch.bfloat16):
        assert torch.equal(control(batch)['logit'], control(altered)['logit'])
    assert adapted.configuration()['trainable_parameters'] == control.configuration()['trainable_parameters'] == 1100074


@pytest.mark.parametrize('variant', VARIANTS)
def test_real_gradient_through_adapter_and_fresh_source_reload(tmp_path, variant):
    torch.set_num_threads(2)
    prototypes = unit_vectors(torch.randn(8, 512))
    model = AdapterMoE(prototypes, variant)
    batch = {'wavlm': torch.randn(9, 13, 768), 'clap': torch.randn(9, 512)}
    with torch.autocast('cpu', dtype=torch.bfloat16):
        out = model(batch)
    assert out['logit'].dtype == torch.bfloat16
    model.objective(out, torch.arange(9) % 2)['total'].backward()
    assert model.audio_adapter.network[-1].weight.grad.abs().sum() > 0
    original = (core.factory, core.recipe, core.batches, core.train_epoch)
    with train.bindings(variant):
        done = core.fit(source_bank(), prototypes, 'lacf_moe', 'f1', 1234,
                        tmp_path / variant, {'cache': 'synthetic10s'}, 'cpu', max_epochs=1)
    assert original == (core.factory, core.recipe, core.batches, core.train_epoch)
    assert done['full_source_scores_bit_exact'] and done['target_access'] is False
    config = json.loads((tmp_path / variant / 'config.json').read_text())
    assert config['segment_seconds'] == 10 and config['batch_size'] == 132
    assert config['trainable_parameters'] == config['model']['trainable_parameters']
    assert len(done['source_scores_sha256']) == 3


@pytest.mark.parametrize('method', METHODS)
def test_transforms_preserve_ties_ranking_and_do_not_use_labels(method):
    y = np.array([0, 1, 0, 1, 0, 1])
    s = np.array([-2., -1., -1., .2, 1., 3.])
    source = {'a': (y, s), 'b': (y, s + 4)}
    result = compare(source, y, s, method)
    flipped = compare(source, 1-y, s, method)
    assert result['thresholds'] == flipped['thresholds']
    assert result['target_stats'] == flipped['target_stats']
    raw = compare(source, y, s, 'raw')
    assert result['eer'] == raw['eer'] and result['auroc'] == raw['auroc']
    mapped, _ = transform(s, method)
    assert mapped[1] == mapped[2]
    if method != 'raw':
        assert np.allclose(mapped, transform(s * 3 + 17, method)[0])


def test_existing_metric_contract_and_reject_degenerate():
    rng = np.random.default_rng(12)
    y = np.tile([0, 1], 100)
    source = {d: (y, rng.normal(size=200) + y) for d in ('a', 'b')}
    target = rng.normal(size=200) + y
    saved = evaluate_transfer(source, y, target, bootstrap_resamples=0)
    for method, branch in [('raw', 'strict_raw_transfer'), ('zscore', 'unlabeled_zscore_transfer')]:
        assert compare(source, y, target, method)['operating_points'] == saved[branch]['target_operating_points']
    for method in ('zscore', 'median_iqr'):
        with pytest.raises(ValueError, match='Degenerate'):
            transform(np.ones(8), method)
    with pytest.raises(ValueError):
        transform([np.nan], 'raw')
