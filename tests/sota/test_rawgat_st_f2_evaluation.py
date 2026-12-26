"""CPU-only F2 recovered-source and fresh-parity target gate regressions."""

import json
from pathlib import Path

import pytest
import torch

from test_rawgat_st_f2_recovery import failure, Tiny
from scripts.rawgat_st import evaluate_f2 as f2


@pytest.fixture
def completed(failure, monkeypatch):
    run, root, records, _, args, values = failure
    monkeypatch.setattr(f2, "ROOT", f2.recovery.ROOT)
    monkeypatch.setattr(f2, "evaluation_guards", lambda: {})
    args.bootstrap_resamples = 8
    with f2.evaluation_scope({}):
        p = f2.recovery.prepare_fit(run, root)
        recovered = run.parent / "source_recovery/1234"
        bounded = f2.ev.bounded_parity(Tiny(), p["records"], p["sources"], "cpu")
        f2.ev.recover_sources(p, recovered, Tiny(), args, "cpu", bounded)
    launch = recovered.parent / "launch"
    launch.mkdir()
    (launch / "exit.json").write_text(json.dumps({"recovery_exit": 0, "logger_exit": 0,
        "verified_complete": True, "verification_error": None, "target_access": False}))
    (launch / "complete.json").write_text(json.dumps({"target_access": False,
        "recovery_completion_sha256": f2.ev.checkpoint_digest(recovered / "recovery_complete.json")}))
    return run, root, recovered, args, values


def test_completed_f2_recovery_is_read_only_and_exact(completed):
    run, root, recovered, *_ = completed
    before = {p: p.read_bytes() for p in run.parent.rglob("*") if p.is_file()}
    with f2.evaluation_scope({}):
        p, output, sources, calibration = f2.prepare_completed(root)
        assert output == recovered and p["fit"]["fold"] == "f2"
        assert calibration == f2.ev.calibrate_source_scores(sources)
    assert before == {p: p.read_bytes() for p in run.parent.rglob("*") if p.is_file()}
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("artifact", ["exit.json", "complete.json", "source_dev_asv5.csv", "source_calibration.json"])
def test_failed_or_changed_recovery_blocks_target(completed, monkeypatch, artifact):
    _, root, recovered, *_ = completed
    if artifact == "exit.json":
        path = recovered.parent / "launch/exit.json"
        value = json.loads(path.read_text()); value["recovery_exit"] = 1
        path.write_text(json.dumps(value))
    elif artifact == "complete.json":
        path = recovered.parent / "launch/complete.json"
        value = json.loads(path.read_text()); value["recovery_completion_sha256"] = "foreign"
        path.write_text(json.dumps(value))
    else:
        path = recovered / artifact; path.write_text(path.read_text()+" ")
    monkeypatch.setattr(f2.ev, "read_dataset", lambda *a: pytest.fail("Target opened before source proof"))
    with f2.evaluation_scope({}), pytest.raises(ValueError):
        f2.prepare_completed(root)


def test_cpu_command_never_queries_cuda_or_targets(completed, monkeypatch):
    run, root, *_ = completed
    before = {p: p.read_bytes() for p in run.parent.rglob("*") if p.is_file()}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("CUDA queried"))
    monkeypatch.setattr(f2.ev, "read_dataset", lambda *a: pytest.fail("Target opened"))
    f2.main(["--verify-only", "--data-root", str(root)])
    assert before == {p: p.read_bytes() for p in run.parent.rglob("*") if p.is_file()}


@pytest.mark.parametrize("change", ["missing", "foreign_checkpoint", "missing_indices"])
def test_missing_fresh_parity_blocks_target(completed, monkeypatch, change):
    _, root, recovered, args, _ = completed
    monkeypatch.setattr(f2.ev, "read_dataset", lambda *a: pytest.fail("Target opened before fresh source parity"))
    with f2.evaluation_scope({}):
        p, _, sources, calibration = f2.prepare_completed(root)
        fresh = {"passed": True, "target_access": False, "checkpoint_sha256": p["digest"],
                 "indices": {d: [0, 2, 3] for d in sources}}
        if change == "missing": fresh = {}
        elif change == "foreign_checkpoint": fresh["checkpoint_sha256"] = "other"
        else: fresh["indices"].pop("asv5")
        out = f2.ROOT / "outputs/rawgat_st/evaluations/f2/1234"
        with pytest.raises(ValueError, match="Fresh source parity"):
            f2.evaluate_target(p, recovered, out, out.parent, Tiny(), sources, calibration,
                               args, torch.device("cpu"), fresh, {})
        assert not out.exists()


def test_f2_target_export_preserves_proofs_and_labels_fresh_scope(completed, monkeypatch):
    run, root, recovered, args, values = completed
    ev = f2.ev
    with f2.evaluation_scope({}):
        p, _, sources, calibration = f2.prepare_completed(root)
        from audio_deepfake_detection.protocol import dataset_root
        target = [(dataset_root(root, "cfad") / "test_unseen" / f"{i}.wav", y)
                  for i, y in enumerate([0, 1, 1, 0])]
        values.update({path: score for (path, _), score in zip(target, [-1., 2., .5, -2.])})
        def read_target(domain, split, data_root):
            assert (domain, split, data_root) == ("cfad", ev.FOLDS["f2"]["target_split"], root)
            return target
        monkeypatch.setattr(ev, "read_dataset", read_target)
        fresh = {"passed": True, "target_access": False, "checkpoint_sha256": p["digest"],
                 "indices": ev.bounded_parity(Tiny(), p["records"], sources, "cpu")}
        before = {path: path.read_bytes() for path in run.parent.rglob("*") if path.is_file()}
        out = f2.ROOT / "outputs/rawgat_st/evaluations/f2/1234"
        launch = out.parent / "launch"; launch.mkdir(parents=True)
        f2.evaluate_target(p, recovered, out, launch, Tiny(), sources, calibration, args, torch.device("cpu"), fresh, {})
        done = ev.read(out / "evaluation_complete.json")
        proof = ev.read(out / "source_validation.json")
        report = ev.read(out / "metrics.json")
        assert done["fold"] == "f2" and done["target_recordings"] == 4
        assert done["metrics_sha256"] == ev.checkpoint_digest(out / "metrics.json")
        assert proof["fresh_all_source_scores_bit_exact"] is False
        assert proof["completed_recovery_all_source_scores_bit_exact"] is True
        assert proof["fresh_bounded_source_scores_bit_exact"] is True
        assert report["target_domain"] == "cfad" and report["target"]["eer"] == 0
        assert report["feature_caches_saved"] is False
        assert all(path.read_bytes() == content for path, content in before.items())
        with pytest.raises(FileExistsError):
            f2.evaluate_target(p, recovered, out, launch, Tiny(), sources, calibration, args, torch.device("cpu"), fresh, {})


def test_scope_restores_and_checks_new_runtime_guard(completed):
    _, _, recovered, *_ = completed
    ev = f2.ev
    old = ev.FOLD, ev.check_runtime, ev.core.RUNTIME_FILES
    path = recovered / "new_runtime.py"; path.write_text("original")
    guards = {str(path.relative_to(f2.ROOT)): ev.checkpoint_digest(path)}
    with pytest.raises(RuntimeError), f2.evaluation_scope(guards):
        path.write_text("changed")
        ev.check_runtime({})
    assert old == (ev.FOLD, ev.check_runtime, ev.core.RUNTIME_FILES)


def test_existing_evaluation_not_overwritten(completed):
    _, root, *_ = completed
    output = f2.ROOT / "outputs/rawgat_st/evaluations/f2/1234"; output.mkdir(parents=True)
    with pytest.raises(FileExistsError):
        f2.main(["--verify-only", "--data-root", str(root)])
