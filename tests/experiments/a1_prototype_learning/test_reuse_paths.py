"""A JSON path must reach checksum validation, including corruption detection."""
import pytest
from scripts.experiments.a1_prototype_learning import engine as e, reuse


def test_summary_string_path_and_corruption(tmp_path, monkeypatch):
    summary = tmp_path / 'summary.json'
    summary.write_text('{}')
    cases = [dict(model=m, fold=f, seed=s, training=str(tmp_path),
                  evaluation=str(tmp_path), training_sha256={}, evaluation_sha256={})
             for m in reuse.BASELINES for f in e.FOLDS for s in e.SEEDS]
    index = dict(cases=cases, prior_summary=str(summary),
                 prior_summary_sha256=e.checkpoint_digest(summary))
    monkeypatch.setattr(e, 'read', lambda _: index)
    assert reuse.verify() is index
    summary.write_text('{"changed":true}')
    with pytest.raises(ValueError, match='Prior summary changed'):
        reuse.verify()
