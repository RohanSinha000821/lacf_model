"""Path-boundary regression checks preserve hash verification failures."""
from pathlib import Path
import pytest
from scripts.experiments.lacf_paper_a7_robustness import engine, recovery, reuse


def test_json_string_summary_path_and_corruption(tmp_path, monkeypatch):
    summary = tmp_path / 'summary.json'
    summary.write_text('{}')
    cases = [dict(model='A7', fold=f, seed=1234, training=str(tmp_path),
                  evaluation=str(tmp_path), training_sha256={}, evaluation_sha256={})
             for f in engine.FOLDS]
    index = dict(cases=cases, prior_summary=str(summary),
                 prior_summary_sha256=engine.checkpoint_digest(summary), other_model_bindings={})
    monkeypatch.setattr(reuse, 'e', recovery.PathInputs())
    monkeypatch.setattr(engine, 'read', lambda _: index)
    assert reuse.verify() is index
    summary.write_text('{"changed":true}')
    with pytest.raises(ValueError, match='Prior summary changed'):
        reuse.verify()


def test_path_adapter_uses_original_digest_and_missing_file_failure(tmp_path):
    path = tmp_path / 'artifact'
    path.write_bytes(b'unchanged bytes')
    adapter = recovery.PathInputs()
    assert adapter.checkpoint_digest(str(path)) == engine.checkpoint_digest(Path(path))
    with pytest.raises(FileNotFoundError):
        adapter.checkpoint_digest(str(tmp_path / 'missing'))
