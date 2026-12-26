"""CUDA-hidden regression tests of source export recovery and target gates."""

from copy import deepcopy
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from audio_deepfake_detection.metrics import calibrate_source_scores, read_score_csv, write_score_csv
from audio_deepfake_detection.protocol import FOLDS, dataset_root, utterance_id, checkpoint_digest
from scripts.rawgat_st import evaluate_f1 as ev
from scripts.rawgat_st.train_f2 import make_config


class Tiny(nn.Module):
    def forward(self, wave):
        return torch.stack((torch.zeros_like(wave[:, 0]), wave[:, 0]), dim=1)
    spoof_score = staticmethod(lambda logits: logits[:, 1]-logits[:, 0])


@pytest.fixture
def failed_fit(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "ROOT", tmp_path)
    monkeypatch.setattr(ev, "CODE_FILES", ())
    monkeypatch.setattr(ev.core, "check_guards", lambda c: None)
    root = tmp_path / "data"
    records = {d: {split: [(dataset_root(root, d) / split / name, y)
        for name, y in [("z.wav", 0), ("a.wav", 1), ("m.wav", 1), ("b.wav", 0)]]
        for split in ["train", "dev"]} for d in FOLDS["f1"]["sources"]}
    args = SimpleNamespace(fold="f1", seed=1234, data_root=root, num_workers=0,
        eval_workers=0, prefetch_factor=2, cpu_threads=2, gpu_memory_budget_gib=28., bootstrap_resamples=8)
    config = make_config(args, records, "synthetic_CPU")
    config["source_sha256"] = {}
    scores = {d: (np.array([0, 1, 1, 0]), np.array([-1., 2., .5, -2.], dtype=np.float32)) for d in records}
    metrics = ev.core.source_metrics(scores)
    cp = {"config": deepcopy(config), "format": ev.core.FORMAT, "fold": "f1", "seed": 1234,
        "epoch": 1, "model_state_dict": {}, "source_dev": metrics,
        "source_dev_scores": {d: torch.from_numpy(s.copy()) for d, (_, s) in scores.items()},
        "bad_epochs": 0, "optimizer_updates": 2}
    last = {**cp, "epoch": 6, "bad_epochs": 5, "optimizer_updates": 12}
    history = [{"epoch": i, "source_dev": metrics, "best_epoch": 1, "bad_epochs": i-1,
                "train_loss": .1, "train_seconds": 1., "dev_seconds": 1.} for i in range(1, 7)]
    run = tmp_path / "outputs/rawgat_st/f1/1234"
    launch = run.parent / "launch"
    run.mkdir(parents=True); launch.mkdir()
    torch.save(cp, run / "best.pt"); torch.save(last, run / "last.pt")
    (run / "config.json").write_text(json.dumps(config))
    (run / "history.jsonl").write_text("\n".join(json.dumps(row) for row in history)+"\n")
    (run / "training.log").write_text("Traceback\nRuntimeError: Source CSV round trip differs\n")
    (run / "source_preflight.json").write_text(json.dumps({"config_sha256": checkpoint_digest(run / "config.json"),
        "first_middle_tail_source_reload_bit_exact": True, "full_training_batch_size": 10}))
    (launch / "exit.json").write_text(json.dumps({"trainer_exit": 1, "logger_exit": 0,
        "verified_complete": False, "target_access": False}))
    (launch / "started.json").write_text(json.dumps({"pid": 999999999, "proc_start_ticks": "0"}))
    (launch / "source_guards.json").write_text("{}")
    d = "asv2019"
    write_score_csv(run / f"source_dev_{d}.csv", ((utterance_id(p, d, root), d, y, float(s))
        for (p, y), s in zip(records[d]["dev"], scores[d][1])))
    monkeypatch.setattr(ev.core, "source_records", lambda fold, data: records)
    values = {p: float(s) for d, parts in records.items() for split, rows in parts.items()
              for (p, _), s in zip(rows, scores[d][1])}
    def dataset(rows):
        return [(torch.tensor([values[p]]), y) for p, y in rows]
    monkeypatch.setattr(ev, "RawGATDataset", dataset)
    return run, root, records, scores, args, values


def prepared(fixture):
    run, root, *_ = fixture
    return ev.prepare_fit(run, root)


def recovered(fixture):
    run, root, records, scores, args, _ = fixture
    p = prepared(fixture)
    recovery = run.parent / "source_recovery/1234"
    actual, cal = ev.recover_sources(p, recovery, Tiny(), args, torch.device("cpu"), {})
    return p, recovery, actual, cal


def test_real_failure_regression_nonlexicographic_ids(failed_fit):
    run, root, records, scores, *_ = failed_fit
    path = run / "source_dev_asv2019.csv"
    expected = {utterance_id(p, "asv2019", root): y for p, y in records["asv2019"]["dev"]}
    _, sorted_scores = read_score_csv(path, "asv2019", expected_labels=expected)
    assert not np.array_equal(sorted_scores, scores["asv2019"][1])
    _, correct = ev.verified_csv(path, "asv2019", records["asv2019"]["dev"], root, scores["asv2019"][1])
    assert np.array_equal(correct, scores["asv2019"][1])
    assert prepared(failed_fit)["fit"]["early_stopped"]


def test_original_id_order_required_even_for_equal_scores(failed_fit):
    run, root, records, *_ = failed_fit
    rows = records["asv2019"]["dev"][:2]
    rows = [(p, 0) for p, _ in rows]
    path = run / "reordered.csv"
    write_score_csv(path, ((utterance_id(p, "asv2019", root), "asv2019", y, 1.) for p, y in reversed(rows)))
    with pytest.raises(ValueError, match="ID order"):
        ev.verified_csv(path, "asv2019", rows, root, np.array([1., 1.]))


@pytest.mark.parametrize("key,value", [("precision", "bfloat16"), ("fold", "f2"),
    ("class_weights", [.1, .9]), ("input_policy", "20s"), ("sources", ["speechfake"])])
def test_recipe_changes_rejected(failed_fit, key, value):
    run, *_ = failed_fit
    config = json.loads((run / "config.json").read_text()); config[key] = value
    with pytest.raises(ValueError, match="recipe mismatch"):
        ev.verify_recipe(config)


def test_unfinished_fitting_cannot_be_recovered(failed_fit):
    run, *_ = failed_fit
    lines = (run / "history.jsonl").read_text().splitlines()[:-1]
    (run / "history.jsonl").write_text("\n".join(lines)+"\n")
    with pytest.raises(ValueError, match="did not verifiably finish"):
        prepared(failed_fit)


def test_wrong_failure_reason_refused(failed_fit):
    run, *_ = failed_fit
    (run / "training.log").write_text("CUDA out of memory")
    with pytest.raises(ValueError, match="not the diagnosed"):
        prepared(failed_fit)


def test_changed_canonical_sources_refused(failed_fit):
    run, root, records, *_ = failed_fit
    records["cfad"]["dev"].reverse()
    with pytest.raises(ValueError, match="membership differs"):
        prepared(failed_fit)


def test_source_recovery_preserves_failed_originals(failed_fit):
    run, *_ = failed_fit
    original = {str(p): p.read_bytes() for p in run.iterdir()}
    original_exit = (run.parent / "launch/exit.json").read_bytes()
    p, recovery, sources, cal = recovered(failed_fit)
    ev.verify_recovery(p, recovery, sources, cal, failed_fit[1])
    assert original == {str(path): path.read_bytes() for path in run.iterdir()}
    assert original_exit == (run.parent / "launch/exit.json").read_bytes()
    assert not (run / "training_complete.json").exists()
    assert not (recovery / "training_complete.json").exists()
    assert cal == calibrate_source_scores(p["sources"])
    with pytest.raises(FileExistsError):
        ev.recover_sources(p, recovery, Tiny(), failed_fit[4], torch.device("cpu"), {})


def test_fresh_source_difference_blocks_recovery(failed_fit):
    run, _, _, _, args, values = failed_fit
    p = prepared(failed_fit)
    values[next(iter(values))] = 999.  # train rows are not read by source verification
    dev = p["records"]["asv2019"][0][0]
    values[dev] += .25
    recovery = run.parent / "source_recovery/1234"
    with pytest.raises(ValueError, match="ALL selected-source"):
        ev.recover_sources(p, recovery, Tiny(), args, torch.device("cpu"), {})
    assert not recovery.exists()


@pytest.mark.parametrize("filename", ["source_dev_asv2019.csv", "source_calibration.json", "source_validation.json"])
def test_changed_recovery_artifact_blocks_target(failed_fit, monkeypatch, filename):
    p, recovery, sources, cal = recovered(failed_fit)
    path = recovery / filename
    path.write_text(path.read_text()+" ")
    monkeypatch.setattr(ev, "read_dataset", lambda *args: pytest.fail("Target opened before source proof"))
    output = recovery.parent.parent / "evaluations/1234"
    with pytest.raises(ValueError, match="changed"):
        ev.evaluate_target(p, recovery, output, recovery, Tiny(), sources, cal, failed_fit[4], torch.device("cpu"))
    assert not output.exists()


def test_target_end_to_end_after_recovery(failed_fit, monkeypatch):
    run, root, records, _, args, values = failed_fit
    p, recovery, sources, cal = recovered(failed_fit)
    target = [(dataset_root(root, "speechfake") / "test" / f"{i}.wav", y)
              for i, y in enumerate([0, 1, 1, 0])]
    values.update({path: score for (path, _), score in zip(target, [-1., 2., .5, -2.])})
    def target_only(domain, split, data):
        assert (domain, split, data) == ("speechfake", FOLDS["f1"]["target_split"], root)
        assert (recovery / "recovery_complete.json").exists()
        return target
    monkeypatch.setattr(ev, "read_dataset", target_only)
    launch = run.parent / "evaluation_launch"; launch.mkdir()
    output = run.parent / "evaluation/1234"
    ev.evaluate_target(p, recovery, output, launch, Tiny(), sources, cal, args, torch.device("cpu"))
    done = json.loads((output / "evaluation_complete.json").read_text())
    assert done["target_recordings"] == 4
    assert done["metrics_sha256"] == checkpoint_digest(output / "metrics.json")
    report = json.loads((output / "metrics.json").read_text())
    assert report["target"]["eer"] == 0
    assert report["feature_caches_saved"] is False
    assert report["checkpoint_epoch"] == 1  # the synthetic selected epoch


def test_bounded_source_mismatch_refused(failed_fit):
    _, _, records, scores, *_ = failed_fit
    dev = {d: parts["dev"] for d, parts in records.items()}
    bad = deepcopy(scores); bad["asv2019"][1][0] += .1
    with pytest.raises(ValueError, match="parity differs"):
        ev.bounded_parity(Tiny(), dev, bad, "cpu")
