"""CUDA-hidden F2 source recovery, ordering and immutable-producer regressions."""
import csv
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from audio_deepfake_detection.metrics import calibrate_source_scores, write_score_csv
from audio_deepfake_detection.protocol import FOLDS, checkpoint_digest, dataset_root, utterance_id
from scripts.rawgat_st import recover_f2 as rec


class Tiny(nn.Module):
    def forward(self, wave):
        return torch.stack((torch.zeros_like(wave[:, 0]), wave[:, 0]), 1)
    spoof_score = staticmethod(lambda z: z[:, 1]-z[:, 0])


@pytest.fixture
def failure(tmp_path, monkeypatch):
    ev = rec.recovery
    monkeypatch.setattr(rec, "ROOT", tmp_path)
    monkeypatch.setattr(rec, "CODE_FILES", ())
    monkeypatch.setattr(ev.core, "check_guards", lambda config: None)
    root = tmp_path/"data"
    records = {d: {split: [(dataset_root(root, d)/split/name, y)
        for name, y in [("z.wav", 0), ("a.wav", 1), ("m.wav", 1), ("b.wav", 0)]]
        for split in ["train", "dev"]} for d in FOLDS["f2"]["sources"]}
    args = SimpleNamespace(fold="f2", seed=1234, data_root=root, num_workers=0,
        eval_workers=0, prefetch_factor=2, cpu_threads=2, gpu_memory_budget_gib=15.)
    config = rec.train_f2.make_config(args, records, "synthetic CPU")
    config["source_sha256"] = {}
    scores = {d: (np.array([0, 1, 1, 0]), np.array([-1., 2., .5, -2.], dtype=np.float32)) for d in records}
    metrics = ev.core.source_metrics(scores)
    cp = {"config": config, "format": ev.core.FORMAT, "fold": "f2", "seed": 1234,
        "epoch": 1, "model_state_dict": {}, "source_dev": metrics,
        "source_dev_scores": {d: torch.from_numpy(s.copy()) for d, (_, s) in scores.items()},
        "bad_epochs": 0, "optimizer_updates": 2}
    history = [{"epoch": i, "source_dev": metrics, "best_epoch": 1, "bad_epochs": i-1,
                "train_loss": .1, "train_seconds": 1., "dev_seconds": 1.} for i in range(1, 7)]
    run = tmp_path/"outputs/rawgat_st/f2/1234";run.mkdir(parents=True)
    launch = run.parent/"launch";launch.mkdir()
    torch.save(cp, run/"best.pt")
    torch.save(dict(cp, epoch=6, bad_epochs=5, optimizer_updates=12), run/"last.pt")
    (run/"config.json").write_text(json.dumps(config))
    (run/"history.jsonl").write_text("\n".join(json.dumps(r) for r in history)+"\n")
    (run/"training.log").write_text("Traceback\nRuntimeError: Source CSV round trip differs\n")
    (run/"source_preflight.json").write_text(json.dumps({"config_sha256": checkpoint_digest(run/"config.json"),
        "first_middle_tail_source_reload_bit_exact": True, "full_training_batch_size": 10}))
    (launch/"exit.json").write_text(json.dumps({"trainer_exit": 1, "logger_exit": 0,
        "verified_complete": False, "target_access": False}))
    (launch/"started.json").write_text(json.dumps({"pid": 999999999, "proc_start_ticks": "0"}))
    (launch/"source_guards.json").write_text("{}")
    for d in ["asv2019"]:
        write_score_csv(run/f"source_dev_{d}.csv", ((utterance_id(p, d, root), d, y, float(s))
            for (p, y), s in zip(records[d]["dev"], scores[d][1])))
    monkeypatch.setattr(ev.core, "source_records", lambda fold, data: records)
    values = {p: float(s) for d, splits in records.items() for rows in splits.values()
              for (p, _), s in zip(rows, scores[d][1])}
    monkeypatch.setattr(ev, "RawGATDataset", lambda rows: [(torch.tensor([values[p]]), y) for p, y in rows])
    monkeypatch.setattr(ev, "read_dataset", lambda *a: pytest.fail("No target access permitted"))
    return run, root, records, scores, args, values


def test_f2_unsorted_recovery_preserves_every_original_and_exact_calibration(failure):
    run, root, _, _, args, _ = failure
    before = {str(p): p.read_bytes() for p in run.parent.rglob('*') if p.is_file()}
    ev = rec.recovery
    previous = ev.FOLD, ev.ROOT, ev.CODE_FILES, ev.core.RUNTIME_FILES
    with rec.runtime_scope():
        prepared = rec.prepare_fit(run, root)
        assert prepared['fit']['best_epoch'] == 1 and prepared['fit']['early_stopped']
        assert prepared['fit']['summary_provenance'].startswith('reconstructed')
        output = run.parent/'source_recovery/1234'
        bounded = ev.bounded_parity(Tiny(), prepared['records'], prepared['sources'], 'cpu')
        actual, cal = ev.recover_sources(prepared, output, Tiny(), args, 'cpu', bounded)
        ev.verify_recovery(prepared, output, actual, cal, root)
        done = json.loads((output/'recovery_complete.json').read_text())
        assert done['fold'] == 'f2' and done['target_access'] is False
        assert cal == calibrate_source_scores(prepared['sources'])
        assert not (output/'training_complete.json').exists()
        with pytest.raises(FileExistsError):ev.recover_sources(prepared, output, Tiny(), args, 'cpu', bounded)
    assert previous == (ev.FOLD, ev.ROOT, ev.CODE_FILES, ev.core.RUNTIME_FILES)
    assert all(Path(p).read_bytes() == content for p, content in before.items())


@pytest.mark.parametrize('change', ['unfinished', 'other_failure', 'updates', 'completed', 'active'])
def test_f2_recovery_rejects_invalid_producer_or_history(failure, change):
    run, root, *_ = failure
    if change == 'unfinished':
        p = run/'history.jsonl';p.write_text('\n'.join(p.read_text().splitlines()[:-1])+'\n')
    elif change == 'other_failure':(run/'training.log').write_text('CUDA out of memory')
    elif change == 'updates':
        cp = torch.load(run/'last.pt', weights_only=True);cp['optimizer_updates'] += 1;torch.save(cp, run/'last.pt')
    elif change == 'completed':(run/'training_complete.json').write_text('{}')
    else:
        (run.parent/'launch/started.json').write_text(json.dumps({'pid': os.getpid(),
            'proc_start_ticks': Path(f'/proc/{os.getpid()}/stat').read_text().split()[21]}))
    with rec.runtime_scope(), pytest.raises(ValueError):rec.prepare_fit(run, root)


@pytest.mark.parametrize('change', ['swap_equal', 'duplicate', 'missing', 'foreign', 'wrong_label', 'wrong_dataset', 'ulp'])
def test_f2_partial_csv_tamper_rejected(failure, change):
    run, root, records, scores, *_ = failure
    path = run/'source_dev_asv2019.csv'
    with path.open() as f:table = list(csv.DictReader(f))
    if change == 'swap_equal':
        # indices1/2 share a label; assign equal scores to isolate explicit ID order.
        scores['asv2019'][1][1:3] = 1.
        for i in [1, 2]:table[i]['raw_score'] = '1.0'
        table[1], table[2] = table[2], table[1]
    elif change == 'duplicate':table[1]['utterance_id'] = table[0]['utterance_id']
    elif change == 'missing':table.pop()
    elif change == 'foreign':table[0]['utterance_id'] = 'foreign'
    elif change == 'wrong_label':table[0]['label'] = '1'
    elif change == 'wrong_dataset':table[0]['dataset'] = 'cfad'
    else:table[0]['raw_score'] = repr(float(np.nextafter(float(table[0]['raw_score']), np.inf)))
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=table[0].keys());writer.writeheader();writer.writerows(table)
    with pytest.raises(ValueError):
        rec.recovery.verified_csv(path, 'asv2019', records['asv2019']['dev'], root, scores['asv2019'][1])


def test_f2_full_fresh_score_difference_prevents_completion(failure):
    run, root, _, _, args, values = failure
    with rec.runtime_scope():
        prepared = rec.prepare_fit(run, root)
        values[prepared['records']['asv2019'][0][0]] += .25
        output = run.parent/'source_recovery/1234'
        with pytest.raises(ValueError, match='ALL selected-source'):
            rec.recovery.recover_sources(prepared, output, Tiny(), args, 'cpu', {})
        assert not output.exists()


def test_f2_wait_mode_rejects_unfinished_fit_without_cuda(failure, tmp_path):
    run, *_ = failure
    (run.parent/'launch/exit.json').unlink()
    with rec.runtime_scope(), pytest.raises(RuntimeError, match='not exited'):
        rec.wait_for_fit(run, tmp_path, {}, wait=False)
    assert not torch.cuda.is_initialized()


def test_scope_restores_after_error():
    ev = rec.recovery
    old = ev.FOLD, ev.ROOT, ev.CODE_FILES, ev.core.RUNTIME_FILES
    with pytest.raises(RuntimeError), rec.runtime_scope():raise RuntimeError('synthetic')
    assert old == (ev.FOLD, ev.ROOT, ev.CODE_FILES, ev.core.RUNTIME_FILES)


def test_order_sensitive_calibration_preserves_original_float_reduction(failure):
    run, root, records, *_ = failure
    domain = 'asv2019';rows = records[domain]['dev']
    scores = np.array([1e16, 1., -1e16, 1.], dtype=np.float32)
    path = run/'order_sensitive.csv'
    write_score_csv(path, ((utterance_id(p, domain, root), domain, y, float(s)) for (p, y), s in zip(rows, scores)))
    pair = rec.recovery.verified_csv(path, domain, rows, root, scores)
    original = (np.array([y for _, y in rows]), scores)
    expected = {utterance_id(p, domain, root): y for p, y in rows}
    sorted_pair = rec.recovery.read_score_csv(path, domain, expected_labels=expected)
    assert calibrate_source_scores({domain: pair}) == calibrate_source_scores({domain: original})
    assert calibrate_source_scores({domain: pair}) != calibrate_source_scores({domain: sorted_pair})


def test_cpu_resource_gate_reserves_unused_f3_peak(failure, tmp_path, monkeypatch):
    run, *_ = failure
    peer = rec.ROOT/'outputs/rawgat_st/f3/launch';peer.mkdir(parents=True)
    (peer/'started.json').write_text(json.dumps({'pid': 42, 'proc_start_ticks': '100'}))
    monkeypatch.setattr(rec, 'producer_alive', lambda s: True)
    def query(args, **kwargs):
        return '42, 10240\n' if 'pid,used_memory' in args[1] else '20480\n'
    monkeypatch.setattr(rec.subprocess, 'check_output', query)
    launch = tmp_path/'resource';launch.mkdir()
    with rec.runtime_scope():rec.wait_resources(launch, {})
    proof = json.loads((launch/'resource_release.json').read_text())
    assert proof['unused_f3_peak_gib'] == 5.5
    assert proof['required_free_gpu_gib'] == 15.5
    assert not torch.cuda.is_initialized()


def test_unknown_gpu_job_blocks_cpu_gate(failure, tmp_path, monkeypatch):
    def query(args, **kwargs):
        return '42, 1024\n' if 'pid,used_memory' in args[1] else '30720\n'
    monkeypatch.setattr(rec.subprocess, 'check_output', query)
    def stop_wait(seconds):raise InterruptedError('end synthetic resource wait')
    monkeypatch.setattr(rec.time, 'sleep', stop_wait)
    launch = tmp_path/'resource';launch.mkdir()
    with rec.runtime_scope(), pytest.raises(InterruptedError):rec.wait_resources(launch, {})
    assert not (launch/'resource_release.json').exists()
    assert not torch.cuda.is_initialized()


def test_check_command_is_read_only_and_never_initializes_cuda(failure, monkeypatch):
    run, *_ = failure
    before = {str(p): p.read_bytes() for p in run.parent.rglob('*') if p.is_file()}
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: pytest.fail('CPU check queried CUDA'))
    rec.main(['--check'])
    assert before == {str(p): p.read_bytes() for p in run.parent.rglob('*') if p.is_file()}
    assert not torch.cuda.is_initialized()


def test_queued_main_stops_before_cuda_while_fitting(failure, monkeypatch):
    run, *_ = failure
    def wait(run, launch, guards, *, wait):
        assert wait is True and (launch/'queued.json').exists()
        assert not torch.cuda.is_initialized()
        raise InterruptedError('end synthetic producer wait')
    monkeypatch.setattr(rec, 'wait_for_fit', wait)
    # Run the real command setup through its CPU-only waiting boundary.
    with pytest.raises(InterruptedError):rec.main(['--wait-for-fit'])
    assert not (run.parent/'source_recovery/1234').exists()
