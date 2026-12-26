"""F3 source isolation and actual nonlexicographic-ID export regression."""
import json

import numpy as np
import pytest
import soundfile as sf
import torch
from torch import nn

from audio_deepfake_detection.metrics import write_score_csv
from audio_deepfake_detection.protocol import FOLDS, dataset_root, utterance_id
from scripts.rawgat_st import train as core, train_f2, train_f3 as f3


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Linear(1, 2)

    def forward(self, waves):
        return self.head(waves.mean(1, keepdim=True))

    spoof_score = staticmethod(lambda logits: logits[:, 1]-logits[:, 0])


@pytest.fixture
def sources(tmp_path, monkeypatch):
    records = {d: {s: [] for s in ["train", "dev"]} for d in FOLDS["f3"]["sources"]}
    for domain, splits in records.items():
        for split, rows in splits.items():
            for name, label in [("z.wav", 0), ("a.wav", 1), ("m.wav", 1), ("b.wav", 0)]:
                path = dataset_root(tmp_path, domain)/split/name
                path.parent.mkdir(parents=True, exist_ok=True)
                sf.write(path, np.full(1000, .1 if label else -.1, dtype=np.float32), 16000, subtype="FLOAT")
                rows.append((path, label))
    calls = []
    def read(fold, root):
        calls.append(fold)
        return records
    monkeypatch.setattr(core, "source_records", read)
    args = f3.parse_args(["--fold", "f3", "--data-root", str(tmp_path), "--num-workers", "0", "--eval-workers", "0"])
    return records, args, calls


def test_f3_only_source_readiness(sources):
    records, args, calls = sources
    assert f3.source_ready(args) is records
    assert calls == ["f3"] and "asv5" not in records


def test_unsorted_ids_complete_f3_export_and_original_calibration(sources, tmp_path):
    records, args, _ = sources
    original_runtime, original_reader = core.RUNTIME_FILES, core.read_score_csv
    with f3.runtime_scope():
        config = f3.make_config(args, records, "synthetic CPU")
        assert config["fold"] == "f3" and config["target"] == "asv5"
        assert config["sources"] == list(FOLDS["f3"]["sources"])
        assert config["batch_size"] == 10 and config["precision"] == "float32"
        assert config["learning_rate"] == 1e-4 and config["maximum_epochs"] == 300
        assert config["patience"] == 5 and config["gpu_memory_budget_gib"] == 15
        assert config["source_sha256"] == core.source_guards()
        train, dev = core.loaders(records, args)
        run = tmp_path/"output"
        run.mkdir()
        (run/"config.json").write_text(json.dumps(config))
        proof = core.preflight(Tiny(), train, dev, "cpu", factory=Tiny)
        assert proof["first_middle_tail_source_reload_bit_exact"]
        done = core.fit(Tiny(), train, dev, "cpu", run, config, max_epochs=1)
        core.finalize(Tiny(), dev, "cpu", run, config, records, done)
        marker = json.loads((run/"training_complete.json").read_text())
        assert marker["fold"] == "f3" and not marker["target_access"]
        assert marker["selected_checkpoint_reloaded_and_source_verified"]
        cp = torch.load(run/"best.pt", weights_only=True)
        original = {d: (np.array([y for _, y in rows["dev"]]), cp["source_dev_scores"][d].numpy())
                    for d, rows in records.items()}
        assert json.loads((run/"source_calibration.json").read_text()) == core.calibrate_source_scores(original)
        assert not (run/"source_dev_asv5.csv").exists()
    assert core.RUNTIME_FILES is original_runtime and core.read_score_csv is original_reader


def test_wrong_order_rejected_when_labels_and_scores_identical(sources, tmp_path):
    records, args, _ = sources
    domain = "asv2019"
    rows = records[domain]["dev"][:2]
    expected = {utterance_id(p, domain, args.data_root): 0 for p, _ in rows}
    path = tmp_path/"reordered.csv"
    write_score_csv(path, ((key, domain, 0, 1.) for key in reversed(expected)))
    with pytest.raises(ValueError, match="ID order"):
        f3.read_original_order(path, domain, expected_labels=expected)


def test_source_contamination_rejected(sources):
    records, args, _ = sources
    records["asv5"] = records.pop("cfad")
    with pytest.raises(ValueError, match="source-only"):
        f3.source_ready(args)


def test_scope_restored_after_error_without_changing_f2():
    original = core.RUNTIME_FILES, core.read_score_csv, train_f2.RUNTIME_FILES, train_f2.parse_args
    with pytest.raises(RuntimeError), f3.runtime_scope():
        raise RuntimeError("synthetic failure")
    assert original == (core.RUNTIME_FILES, core.read_score_csv, train_f2.RUNTIME_FILES, train_f2.parse_args)


def test_existing_attempt_refused_before_source_or_gpu(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "ROOT", tmp_path)
    (tmp_path/"outputs/rawgat_st/f3/1234").mkdir(parents=True)
    monkeypatch.setattr(f3, "source_ready", lambda a: pytest.fail("Must refuse before source access"))
    with pytest.raises(FileExistsError):
        f3.main(["--fold", "f3"])


@pytest.mark.parametrize("options", [["--fold", "f2"], ["--fold", "f3", "--seed", "1235"]])
def test_no_other_fold_or_seed(options):
    with pytest.raises(SystemExit):
        f3.parse_args(options)
