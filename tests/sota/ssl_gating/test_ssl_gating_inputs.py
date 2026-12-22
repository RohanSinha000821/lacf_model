"""CPU-only input, sampler, layout and CKA checks for last-block SSL gating."""
import numpy as np
import pytest
import soundfile as sf
import torch
from audio_deepfake_detection.sota import ssl_gating_last as ssl
from ssl_frontend import Frontend

def test_cka_matches_centered_gram_reference_and_keeps_gradients():
    torch.manual_seed(7)
    a, b = torch.randn(5, 8, requires_grad=True), torch.randn(5, 12, requires_grad=True)
    h = torch.eye(5) - 0.2
    k, l = a @ a.T, b @ b.T
    expected = torch.trace(k @ h @ l @ h) / (
        (torch.trace(k @ h @ k @ h) * torch.trace(l @ h @ l @ h)).sqrt() + 1e-6)
    observed = ssl.linear_cka(a, b)
    torch.testing.assert_close(observed, expected)
    observed.backward()
    assert a.grad.norm() > 0 and b.grad.norm() > 0



@pytest.mark.parametrize("batch", [1, 5])
def test_degenerate_cka_has_finite_zero_gradients(batch):
    a, b = torch.ones(batch, 128, requires_grad=True), torch.ones(batch, 128, requires_grad=True)
    loss = ssl.linear_cka(a, b)
    loss.backward()
    assert loss == 0
    assert torch.isfinite(a.grad).all() and torch.isfinite(b.grad).all()



def test_pairwise_cka_has_all_six_pairs_and_backpropagates():
    means = torch.randn(5, 4, 128, requires_grad=True)
    expected = sum(ssl.linear_cka(means[:, i], means[:, j]).abs()
                   for i in range(4) for j in range(i + 1, 4)) / 6
    loss = ssl.cka_loss(means)
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert all(means.grad[:, i].norm() > 0 for i in range(4))



def test_block_concatenation_keeps_time_aligned_and_labels_reordered():
    model = ssl.LastSSLFeatureGating(Frontend()).eval()
    seen, block_outputs = [], []
    hooks = [block.register_forward_hook(lambda _, args, out: block_outputs.append(out))
             for block in model.blocks]
    hooks.append(model.pooling.register_forward_pre_hook(lambda _, args: seen.append(args[0])))
    raw_logits = []
    hooks.append(model.classifier.register_forward_hook(lambda _, args, out: raw_logits.append(out)))
    with torch.inference_mode():
        actual = model(torch.randn(2, 800))
    assert len(block_outputs) == 4
    for i in range(4):
        torch.testing.assert_close(seen[0][:, :, i * 128:(i + 1) * 128], block_outputs[i], rtol=0, atol=0)
    torch.testing.assert_close(actual, raw_logits[0].flip(1), rtol=0, atol=0)
    for hook in hooks:
        hook.remove()



def test_full_audio_dataset_resamples_and_does_not_crop_or_normalize(tmp_path):
    path = tmp_path / "full.wav"
    wave = np.full((35001, 2), 0.2, dtype=np.float32)
    wave[-100:] = 0.7
    sf.write(path, wave, 8000, subtype="FLOAT")
    output, label = ssl.FullAudioDataset([(str(path), 1)])[0]
    assert len(output) == 70002 and label == 1
    assert output[100:1000].mean() == pytest.approx(0.2, abs=1e-4)
    assert output[-100:-10].mean() > 0.65



def test_dynamic_zero_padding_and_batch_one_do_not_repeat_short_audio():
    waves, labels = ssl.collate_audio([(torch.tensor([1.0, 2.0]), 0), (torch.arange(5.0), 1)])
    torch.testing.assert_close(waves[0], torch.tensor([1., 2., 0., 0., 0.]))
    assert labels.tolist() == [0, 1]
    short = [(torch.arange(3.0), 0)]
    loader = ssl.make_eval_loader(short, num_workers=0)
    assert next(iter(loader))[0].shape == (1, 3)



@pytest.mark.parametrize("length", [400, 16000, ssl.TRAIN_MAX_SAMPLES])
def test_training_cap_preserves_short_inputs_exactly(length):
    wave = torch.arange(length, dtype=torch.float32)
    assert ssl.training_audio(wave) is wave



def test_training_crop_is_contiguous_seeded_varied_and_includes_last_start(monkeypatch):
    wave = torch.arange(ssl.TRAIN_MAX_SAMPLES + 1000, dtype=torch.float32)
    torch.manual_seed(1234)
    first = ssl.training_audio(wave)
    second = ssl.training_audio(wave)
    torch.manual_seed(1234)
    torch.testing.assert_close(ssl.training_audio(wave), first, rtol=0, atol=0)
    assert first.numel() == ssl.TRAIN_MAX_SAMPLES and first.is_contiguous()
    assert first[0] != second[0]
    torch.testing.assert_close(first[1:] - first[:-1], torch.ones(len(first) - 1))
    monkeypatch.setattr(torch, "randint", lambda high, size: torch.tensor([high - 1]))
    torch.testing.assert_close(ssl.training_audio(wave), wave[-ssl.TRAIN_MAX_SAMPLES:], rtol=0, atol=0)



def test_training_cap_applies_after_resampling_and_never_to_development(tmp_path):
    path = tmp_path / "long.wav"
    original = np.linspace(-0.4, 0.4, 21 * 8000, dtype=np.float32)
    sf.write(path, original, 8000, subtype="FLOAT")
    train_wave, label = ssl.FullAudioDataset([(str(path), 1)], training=True)[0]
    dev_wave, dev_label = ssl.FullAudioDataset([(str(path), 1)])[0]
    assert train_wave.numel() == 20 * 16000 and label == dev_label == 1
    assert dev_wave.numel() == 21 * 16000



def test_equal_domain_natural_class_sampler_and_no_dropped_batch():
    sets = [[(torch.arange(10.0 + i), j % 2) for j in range(n)] for i, n in enumerate((2, 4, 6))]
    loader = ssl.make_train_loader(sets, num_workers=0, seed=1234)
    other = ssl.make_train_loader(sets, num_workers=0, seed=1234)
    assert loader.batch_size == 24 and loader.sampler.replacement
    assert loader.sampler.num_samples == 12
    assert [loader.sampler.weights[a:b].sum().item() for a, b in [(0, 2), (2, 6), (6, 12)]] == pytest.approx([1., 1., 1.])
    assert list(loader.sampler) == list(other.sampler)
    assert [len(labels) for _, labels in loader] == [12]
    assert loader.prefetch_factor is None and not loader.persistent_workers

