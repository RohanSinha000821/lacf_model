"""F2 source isolation and reuse of the guarded RawGAT completion path."""
import json

import pytest
import soundfile as sf
import torch
from torch import nn

from audio_deepfake_detection.protocol import FOLDS, dataset_root
from scripts.rawgat_st import train as core, train_f2 as f2


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Linear(1, 2)

    def forward(self, wave):
        return self.head(wave.mean(1, keepdim=True))

    spoof_score = staticmethod(lambda logits: logits[:, 1]-logits[:, 0])


@pytest.fixture
def sources(tmp_path, monkeypatch):
    records = {d: {s: [] for s in ["train", "dev"]} for d in FOLDS["f2"]["sources"]}
    for domain, splits in records.items():
        for split, rows in splits.items():
            for i in range(4):
                path = dataset_root(tmp_path, domain)/split/f"{i}.wav"
                path.parent.mkdir(parents=True, exist_ok=True)
                sf.write(path, torch.full((1000,), .1 if i % 2 else -.1).numpy(), 16000, subtype="FLOAT")
                rows.append((path, i % 2))
    calls = []

    def read(fold, root):
        calls.append((fold, root))
        return records

    monkeypatch.setattr(core, "source_records", read)
    args = f2.parse_args(["--fold", "f2", "--data-root", str(tmp_path), "--num-workers", "0", "--eval-workers", "0"])
    return records, args, calls


def test_source_readiness_opens_only_canonical_f2_sources(sources):
    records, args, calls = sources
    assert f2.source_ready(args) is records
    assert calls == [("f2", args.data_root)]
    assert "cfad" not in records


def test_f2_config_and_complete_source_export(sources, tmp_path):
    records, args, calls = sources
    original = core.RUNTIME_FILES
    with f2.runtime_scope():
        config = f2.make_config(args, records, "synthetic CPU")
        assert config["fold"] == "f2" and config["target"] == "cfad"
        assert config["batch_size"] == 10 and config["precision"] == "float32"
        assert config["class_weights"] == [.9, .1] and config["patience"] == 5
        assert config["maximum_epochs"] == 300 and config["learning_rate"] == 1e-4
        assert config["gpu_memory_budget_gib"] == 15
        assert config["source_sha256"] == core.source_guards()
        assert "scripts/rawgat_st/train_f2.py" in config["source_sha256"]
        loader, dev = core.loaders(records, args)
        run = tmp_path/"output"
        run.mkdir()
        (run/"config.json").write_text(json.dumps(config))
        proof = core.preflight(Tiny(), loader, dev, "cpu", factory=Tiny)
        assert proof["full_training_batch_size"] == 10
        done = core.fit(Tiny(), loader, dev, "cpu", run, config, max_epochs=1)
        core.finalize(Tiny(), dev, "cpu", run, config, records, done)
        marker = json.loads((run/"training_complete.json").read_text())
        assert marker["fold"] == "f2" and marker["target_access"] is False
        assert marker["selected_checkpoint_reloaded_and_source_verified"]
        assert (run/"source_dev_speechfake.csv").exists()
        assert not (run/"source_dev_cfad.csv").exists()
    assert core.RUNTIME_FILES is original


def test_runtime_scope_restored_after_failure():
    original = core.RUNTIME_FILES
    with pytest.raises(RuntimeError), f2.runtime_scope():
        assert core.RUNTIME_FILES is f2.RUNTIME_FILES
        raise RuntimeError("synthetic failure")
    assert core.RUNTIME_FILES is original


def test_target_source_contamination_is_rejected(sources):
    records, args, _ = sources
    records["cfad"] = records.pop("speechfake")
    with pytest.raises(ValueError, match="source-only"):
        f2.source_ready(args)


def test_existing_attempt_refused_before_gpu_or_source_access(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "ROOT", tmp_path)
    (tmp_path/"outputs/rawgat_st/f2/1234").mkdir(parents=True)
    monkeypatch.setattr(f2, "source_ready", lambda args: pytest.fail("Must refuse before source reads"))
    with pytest.raises(FileExistsError):
        f2.main(["--fold", "f2"])


def test_no_other_fold_or_seed_is_scheduled():
    with pytest.raises(SystemExit):
        f2.parse_args(["--fold", "f3"])
    with pytest.raises(SystemExit):
        f2.parse_args(["--fold", "f2", "--seed", "1235"])
