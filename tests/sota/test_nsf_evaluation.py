"""CPU-only tests of source gates, native inputs, isolation and completion."""
import copy
from dataclasses import asdict
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from audio_deepfake_detection.metrics import calibrate_source_scores, write_score_csv
from audio_deepfake_detection.protocol import FOLDS, checkpoint_digest, dataset_root, utterance_id
from scripts.nsf_pinn import evaluate as ev


@pytest.fixture
def completed(tmp_path, monkeypatch):
    root = tmp_path / "data"
    run = tmp_path / "run"
    run.mkdir()
    records = {d: [(dataset_root(root, d) / "b.wav", 0), (dataset_root(root, d) / "s.wav", 1)]
               for d in FOLDS["f1"]["sources"]}
    scores = {d: (np.array([0, 1]), np.array([-2., 2.], dtype=np.float32)) for d in records}
    config = {**ev.RECIPES["nsf_pinn"], "method": "nsf_pinn", "run_name": ev.FAMILY,
              "fold": "f1", "seed": 1234, "sources": list(records), "target": "speechfake",
              "target_access": False, "detector_config": asdict(ev.NSFPINNConfig()),
              "precision": "float32", "encoder_frozen": True,
              "encoder_execution": "eval_no_grad_FP32_no_waveform_normalization",
              "encoder_attention": "eager", "trainable_parameters": 1379714,
              "eval_batch_size": 1, "cuda_matmul_tf32": False, "cudnn_tf32": True,
              "sampler": "equal_domain_natural_classes_replacement_N_draws",
              "selection": "strict_equal_domain_macro_source_dev_eer_ties_earlier",
              "rawboost": False, "specaugment": False, "mixup": False,
              "source_identity": ev.source_identity({d: {"dev": r} for d, r in records.items()}, root),
              "pretrained": {"fixed": "identity"}, "source_sha256": {},
              "adaptation": "paper-informed frozen-detector adaptation"}
    checkpoint = {"config": copy.deepcopy(config), "fold": "f1", "seed": 1234, "epoch": 13,
                  "format": "frozen_encoder_detector_only_v1", "detector_state_dict": {},
                  "source_dev": ev.source_metrics(scores),
                  "source_dev_scores": {d: torch.from_numpy(s) for d, (_, s) in scores.items()}}
    torch.save(checkpoint, run / "best.pt")
    (run / "config.json").write_text(json.dumps(config))
    hashes = {}
    for d, rows in records.items():
        path = run / f"source_dev_{d}.csv"
        write_score_csv(path, ((utterance_id(p, d, root), d, y, float(s)) for (p, y), s in zip(rows, scores[d][1])))
        hashes[path.name] = checkpoint_digest(path)
    digest = checkpoint_digest(run / "best.pt")
    validation = {"selected_checkpoint_sha256": digest, "all_source_scores_reloaded_bit_exact": True,
                  "exact_exported_calibration": True, "canonical_source_identity": config["source_identity"],
                  "source_csv_sha256": hashes, "target_access": False}
    (run / "source_validation.json").write_text(json.dumps(validation))
    manifest = {"model": ev.FAMILY, "fold": "f1", "seed": 1234, "checkpoint_sha256": digest,
                "source_validation_sha256": checkpoint_digest(run / "source_validation.json"),
                "score_sha256": hashes, "target_access": False}
    (run / "score_manifest.json").write_text(json.dumps(manifest))
    (run / "source_calibration.json").write_text(json.dumps(calibrate_source_scores(scores)))
    completion = {"fold": "f1", "seed": 1234, "best_epoch": 13, "final_epoch": 20,
                  "best_macro_source_dev_eer": 0., "target_access": False,
                  "selected_checkpoint_reloaded_and_source_verified": True,
                  "best_checkpoint_sha256": digest, "source_scores_sha256": hashes}
    for name, key in [("config.json", "config_sha256"), ("source_validation.json", "source_validation_sha256"),
                      ("score_manifest.json", "score_manifest_sha256"), ("source_calibration.json", "source_calibration_sha256")]:
        completion[key] = checkpoint_digest(run / name)
    (run / "training_complete.json").write_text(json.dumps(completion))
    args = SimpleNamespace(fold="f1", seed=1234, data_root=root, num_workers=0, prefetch_factor=2,
                           cpu_threads=2, bootstrap_resamples=8)
    monkeypatch.setattr(ev, "check_guards", lambda c: None)
    def source_only(d, split, data):
        assert split == "dev" and d in records, "Target must remain unopened"
        return records[d]
    monkeypatch.setattr(ev, "read_dataset", source_only)
    return run, config, checkpoint, completion, records, scores, args


@pytest.mark.parametrize("key,value", [
    ("precision", "bfloat16"), ("dev_input", "first64000"), ("samples", 160000),
    ("encoder_frozen", False), ("batch_size", 16), ("rho", .1), ("learning_rate", .001),
    ("detector_config", {}), ("sources", ["asv2019", "asv5", "speechfake"]),
])
def test_recipe_change_rejected(completed, key, value):
    _, config, cp, done, *_ = completed
    config[key] = value
    cp["config"] = copy.deepcopy(config)
    with pytest.raises(ValueError, match="configuration mismatch"):
        ev.verify_checkpoint(cp, done, config, "f1", 1234)


def test_selected_source_gate_and_calibration(completed):
    run, config, cp, done, _, scores, args = completed
    ev.verify_checkpoint(cp, done, config, "f1", 1234)
    actual, _ = ev.verified_sources(run, config, cp, done, args.data_root)
    assert np.array_equal(actual["asv2019"][1], scores["asv2019"][1])
    with pytest.raises(ValueError, match="completed full source"):
        ev.verify_checkpoint(cp, {**done, "best_epoch": 12}, config, "f1", 1234)


@pytest.mark.parametrize("name", ["source_calibration.json", "source_validation.json", "score_manifest.json", "source_dev_asv5.csv"])
def test_modified_source_artifacts_rejected(completed, name):
    run, config, cp, done, *_, args = completed
    (run / name).write_text((run / name).read_text() + " ")
    with pytest.raises(ValueError, match="changed"):
        ev.verified_sources(run, config, cp, done, args.data_root)


def test_exact_calibration_required(completed):
    run, config, cp, done, *_, args = completed
    path = run / "source_calibration.json"
    cal = json.loads(path.read_text());cal["source_stats"]["asv2019"]["mean"] += 1e-14
    path.write_text(json.dumps(cal));done["source_calibration_sha256"] = checkpoint_digest(path)
    with pytest.raises(ValueError, match="exactly"):
        ev.verified_sources(run, config, cp, done, args.data_root)


class TinyEncoder(nn.Module):
    def forward(self, waves):
        return waves[:, :1, None]


class TinyHead(nn.Module):
    def __init__(self, *a):
        super().__init__()

    def forward(self, features):
        x = features[:, 0, 0]
        return torch.stack((x * 0, x), dim=1)


def views(rows, method, *, training):
    assert method == "nsf_pinn" and not training
    return [(torch.full((64000,), 2. if y else -2.), y) for _, y in rows]


def test_fresh_parity_rejects_wrong_scores(completed, monkeypatch):
    *_, records, scores, args = completed
    monkeypatch.setattr(ev, "DetectorAudioDataset", views)
    model = ev.Scorer(TinyEncoder(), TinyHead()).eval()
    ev.source_parity(model, records, scores, "cpu")
    scores["asv5"][1][0] = -1
    with pytest.raises(ValueError, match="Fresh source score differs"):
        ev.source_parity(model, records, scores, "cpu")


def test_complete_flow_preserves_training_and_uses_native_input(completed, monkeypatch, tmp_path):
    run, config, cp, done, records, scores, args = completed
    monkeypatch.setattr(ev, "ROOT", tmp_path)
    monkeypatch.setattr(ev, "runtime_guards", lambda *a: {})
    monkeypatch.setattr(ev, "pretrained_identity", lambda m: config["pretrained"])
    monkeypatch.setattr(ev, "FrozenSpeechEncoder", lambda m: TinyEncoder())
    monkeypatch.setattr(ev, "NSFPINNDetector", TinyHead)
    # TinyHead needs the same public scoring method as the real detector.
    monkeypatch.setattr(TinyHead, "spoof_score", staticmethod(lambda x: x[:, 1] - x[:, 0]), raising=False)
    monkeypatch.setattr(ev, "DetectorAudioDataset", views)
    monkeypatch.setattr(ev, "read_dataset", lambda d, s, root: [(dataset_root(root, d)/"b.wav", 0), (dataset_root(root,d)/"s.wav",1)])
    before = {p.name: p.read_bytes() for p in run.iterdir()}
    output, launch = tmp_path / "evaluation", tmp_path / "launch"
    launch.mkdir()
    prepared = run, done, done["best_checkpoint_sha256"], config, cp, scores, records
    ev.evaluate(args, prepared, output, launch, torch.device("cpu"))
    marker = json.loads((output / "evaluation_complete.json").read_text())
    report = json.loads((output / "metrics.json").read_text())
    assert marker["metrics_sha256"] == checkpoint_digest(output / "metrics.json")
    assert marker["target_recordings"] == 2
    assert report["precision"] == "float32" and "center64000" in report["input_policy"]
    assert report["confidence_intervals"]["seed"] == 2026
    assert report["target"]["eer"] == 0
    assert all((run / name).read_bytes() == value for name, value in before.items())
    with pytest.raises(FileExistsError, match="Preserving"):
        ev.evaluate(args, prepared, output, launch, torch.device("cpu"))


def test_f3_checkpoint_requires_f3_sources_and_target(completed):
    _, config, cp, done, *_ = completed
    config.update(fold="f3", sources=list(FOLDS["f3"]["sources"]),
                  target=FOLDS["f3"]["target"])
    cp.update(fold="f3", config=copy.deepcopy(config))
    ev.verify_checkpoint(cp, done, config, "f3", 1234)
    config["target"] = FOLDS["f1"]["target"]
    cp["config"] = copy.deepcopy(config)
    with pytest.raises(ValueError, match="configuration mismatch: target"):
        ev.verify_checkpoint(cp, done, config, "f3", 1234)
