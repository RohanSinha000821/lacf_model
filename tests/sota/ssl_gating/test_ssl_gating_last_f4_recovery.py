"""The allocator recovery must preserve the scientific trainer and fail closed."""

from types import SimpleNamespace

import pytest

from scripts.ssl_gating import resume_last_f4 as recovery


def test_allocator_override_is_process_local_and_checked(monkeypatch):
    calls = []
    monkeypatch.setattr(recovery, "_configure_numerics", lambda: calls.append("original"))
    monkeypatch.setattr(recovery.torch.cuda, "get_device_properties", lambda _: SimpleNamespace(total_memory=35*1024**3))
    monkeypatch.setattr(recovery.torch.cuda.memory, "get_allocator_backend", lambda: "native")
    monkeypatch.setattr(recovery.torch.cuda, "set_per_process_memory_fraction", lambda value: calls.append(value))
    monkeypatch.setattr(recovery.torch.cuda.memory, "_set_allocator_settings", calls.append)
    monkeypatch.setattr(recovery.torch.cuda.memory, "_snapshot", lambda: {"allocator_settings": {"max_split_size": 64*1024**3}})
    recovery.configure_numerics()
    assert calls == ["original", 15/35, "max_split_size_mb:65536"]


@pytest.mark.parametrize("failure", ["device", "backend", "not_applied"])
def test_allocator_override_rejects_wrong_environment(monkeypatch, failure):
    monkeypatch.setattr(recovery, "_configure_numerics", lambda: None)
    monkeypatch.setattr(recovery.torch.cuda, "get_device_properties", lambda _: SimpleNamespace(total_memory=(80 if failure == "device" else 35)*1024**3))
    monkeypatch.setattr(recovery.torch.cuda.memory, "get_allocator_backend", lambda: "cudaMallocAsync" if failure == "backend" else "native")
    monkeypatch.setattr(recovery.torch.cuda, "set_per_process_memory_fraction", lambda _: None)
    monkeypatch.setattr(recovery.torch.cuda.memory, "_set_allocator_settings", lambda _: None)
    monkeypatch.setattr(recovery.torch.cuda.memory, "_snapshot", lambda: {"allocator_settings": {"max_split_size": 128*1024**2}})
    with pytest.raises(RuntimeError):
        recovery.configure_numerics()


def test_missing_proof_refused_before_cuda(tmp_path, monkeypatch):
    monkeypatch.setattr(recovery.torch.cuda, "_lazy_init", lambda: pytest.fail("CUDA reached"))
    p = tmp_path / "proof.json"
    p.write_text('{}')
    with pytest.raises(ValueError):
        recovery.verify_proof(p)


def test_reconstruction_does_not_mutate_saved_configuration(monkeypatch):
    def construct(cls, config):
        config['attn_implementation'] = None
        config['nested']['value'] = 2
        return 'same architecture'
    monkeypatch.setattr(recovery.trainer.LastSSLFeatureGating, 'from_frontend_config', classmethod(construct))
    config = {'nested': {'value': 1}}
    assert recovery.RecoveryLastSSLFeatureGating.from_frontend_config(config) == 'same architecture'
    assert config == {'nested': {'value': 1}}


def test_forward_cleanup_only_releases_inactive_cache(monkeypatch):
    calls = []
    monkeypatch.setattr(recovery.torch.cuda, 'empty_cache', lambda: calls.append('empty'))
    recovery.release_inactive_cache(None, ())
    assert calls == ['empty']
