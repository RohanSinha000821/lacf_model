"""Evaluate completed RawGAT-ST F3 on ASV5; preserve original source artifacts."""

import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

from scripts.rawgat_st import evaluate_f1 as ev, train_f3

ROOT = ev.ROOT
CODE_FILES = (*ev.CODE_FILES, "scripts/rawgat_st/evaluate_f3.py", "scripts/rawgat_st/EVALUATION_F3.md")


@contextmanager
def evaluation_scope():
    previous = ev.FOLD, ev.ROOT
    ev.FOLD, ev.ROOT = "f3", ROOT
    try:
        with train_f3.runtime_scope():
            yield
    finally:
        ev.FOLD, ev.ROOT = previous


def verify_completion(prepared, sources, calibration, data_root):
    """Bind successful producer, ALL-source reload proof, CSVs and calibration."""
    run, digest = prepared["run"], prepared["digest"]
    done = ev.read(run / "training_complete.json")
    producer = run.parent / "launch"
    status, marker = ev.read(producer / "exit.json"), ev.read(producer / "complete.json")
    if (status.get("trainer_exit") != 0 or status.get("logger_exit") != 0
            or status.get("verified_complete") is not True or status.get("target_access") is not False
            or marker.get("completion_sha256") != ev.checkpoint_digest(run / "training_complete.json")
            or marker.get("source_guards_verified") is not True or marker.get("target_access") is not False):
        raise ValueError("F3 training producer did not verifiably complete")
    if (any(done.get(k) != v for k, v in prepared["fit"].items())
            or done.get("best_checkpoint_sha256") != digest
            or done.get("selected_checkpoint_reloaded_and_source_verified") is not True):
        raise ValueError("F3 source completion/selection differs")
    for name in ("config", "source_validation", "source_calibration", "score_manifest"):
        if ev.checkpoint_digest(run / (name + ".json")) != done.get(name + "_sha256"):
            raise ValueError("Completed source artifact changed: " + name)
    validation, manifest = ev.read(run / "source_validation.json"), ev.read(run / "score_manifest.json")
    hashes = done["source_scores_sha256"]
    if (validation.get("selected_checkpoint_sha256") != digest
            or validation.get("all_source_scores_reloaded_bit_exact") is not True
            or validation.get("exact_exported_calibration") is not True
            or validation.get("canonical_source_identity") != prepared["config"]["source_identity"]
            or validation.get("source_csv_sha256") != hashes or validation.get("target_access") is not False
            or manifest.get("checkpoint_sha256") != digest or manifest.get("model") != ev.core.FAMILY
            or manifest.get("fold") != "f3" or manifest.get("seed") != 1234
            or manifest.get("source_validation_sha256") != done["source_validation_sha256"]
            or manifest.get("score_sha256") != hashes or manifest.get("target_access") is not False
            or set(hashes) != {f"source_dev_{d}.csv" for d in sources}):
        raise ValueError("Completed ALL-source proof/manifest differs")
    for domain, rows in prepared["records"].items():
        path = run / f"source_dev_{domain}.csv"
        if ev.checkpoint_digest(path) != hashes[path.name]:
            raise ValueError("Completed source CSV changed: " + domain)
        y, s = ev.verified_csv(path, domain, rows, data_root, prepared["sources"][domain][1])
        if not np.array_equal(y, sources[domain][0]) or not np.array_equal(s, sources[domain][1]):
            raise ValueError("Completed source arrays differ")
    if (ev.read(run / "source_calibration.json") != calibration
            or ev.calibrate_source_scores(sources) != calibration
            or ev.calibrate_source_scores(prepared["sources"]) != calibration):
        raise ValueError("Completed source calibration differs")
    ev.check_runtime(prepared["guards"])
    return done


def prepare_completed(data_root):
    """CPU-only proof. Never open a target or initialize CUDA."""
    run = ROOT / "outputs/rawgat_st/f3/1234"
    config = ev.read(run / "config.json")
    if str(data_root) != config["data_root"]:
        raise ValueError("Source root differs from completed fitting")
    started = ev.read(run.parent / "launch/started.json")
    proc = Path(f"/proc/{started['pid']}/stat")
    if proc.exists():
        raise ValueError("Original training PID is live or reused; inspect before evaluation")
    guards = ev.read(run.parent / "launch/source_guards.json")
    ev.check_runtime(guards)
    ev.core.check_guards(config)
    cp = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
    last = torch.load(run / "last.pt", map_location="cpu", weights_only=True)
    history = [json.loads(line) for line in (run / "history.jsonl").read_text().splitlines()]
    fit = ev.verify_fit_history(config, cp, last, history)
    steps = (sum(v["train"]["count"] for v in config["source_identity"].values())+9)//10
    if (cp["optimizer_updates"] != steps*cp["epoch"] or last["optimizer_updates"] != steps*last["epoch"]
            or cp["bad_epochs"] != 0):
        raise ValueError("Completed F3 optimizer update counts differ")
    preflight = ev.read(run / "source_preflight.json")
    if (preflight.get("config_sha256") != ev.checkpoint_digest(run / "config.json")
            or preflight.get("first_middle_tail_source_reload_bit_exact") is not True
            or preflight.get("full_training_batch_size") != 10):
        raise ValueError("Original source GPU preflight proof differs")
    all_records = ev.core.source_records("f3", data_root)
    if ev.core.source_identity(all_records, data_root) != config["source_identity"]:
        raise ValueError("Canonical source train/dev identity differs")
    records = {d: parts["dev"] for d, parts in all_records.items()}
    if set(cp["source_dev_scores"]) != set(records):
        raise ValueError("Checkpoint source score membership differs")
    sources = {}
    for d, rows in records.items():
        scores = cp["source_dev_scores"][d].numpy()
        if scores.shape != (len(rows),) or not np.isfinite(scores).all():
            raise ValueError("Invalid selected source scores: " + d)
        sources[d] = np.array([y for _, y in rows]), scores
    if ev.core.source_metrics(sources) != cp["source_dev"]:
        raise ValueError("Selected checkpoint source metrics differ")
    files = [run / n for n in ("best.pt", "last.pt", "history.jsonl", "config.json", "source_preflight.json",
        "training_complete.json", "source_validation.json", "source_calibration.json", "score_manifest.json")]
    files += list(run.glob("source_dev_*.csv"))
    files += [run.parent / "launch" / n for n in ("exit.json", "started.json", "source_guards.json", "complete.json")]
    guards = {**guards, **{str(p.relative_to(ROOT)): ev.checkpoint_digest(p) for p in files},
              **{name: ev.checkpoint_digest(ROOT / name) for name in CODE_FILES}}
    prepared = dict(run=run, config=config, checkpoint=cp, fit=fit, sources=sources, records=records,
                    guards=guards, digest=ev.checkpoint_digest(run / "best.pt"))
    calibration = ev.calibrate_source_scores(sources)
    verify_completion(prepared, sources, calibration, data_root)
    return prepared, sources, calibration


def evaluate_target(prepared, output, launch, model, sources, calibration, args, device, fresh, guards):
    """Export only F3 ASV5 scores after historical and fresh gates."""
    if output.exists():
        raise FileExistsError("Prior target attempt preserved; no retry/overwrite")
    expected_indices = {d: sorted({0, len(rows)//2, len(rows)-1}) for d, rows in prepared["records"].items()}
    if (fresh.get("passed") is not True or fresh.get("target_access") is not False
            or fresh.get("checkpoint_sha256") != prepared["digest"] or fresh.get("indices") != expected_indices):
        raise ValueError("Fresh source parity must pass before target export")
    done = verify_completion(prepared, sources, calibration, args.data_root)
    run = prepared["run"]
    guards = {**guards, **prepared["guards"]}
    ev.check_runtime(guards)
    output.mkdir(parents=True, exist_ok=False)
    proof = {"checkpoint_sha256": prepared["digest"],
        "training_completion_sha256": ev.checkpoint_digest(run / "training_complete.json"),
        "completed_training_all_source_scores_bit_exact": True,
        "fresh_bounded_source_scores_bit_exact": True, "fresh_source_bit_exact_indices": fresh["indices"],
        "fresh_all_source_scores_bit_exact": False, "exact_source_calibration": True,
        "source_sha256": guards, "target_access": False}
    ev.save_new(output / "source_validation.json", proof)
    fold = ev.FOLDS["f3"]
    manifest = {"model": ev.core.FAMILY, "fold": "f3", "seed": 1234,
        "checkpoint_sha256": prepared["digest"], "checkpoint_epoch": prepared["fit"]["best_epoch"],
        "source_run": str(prepared["run"].relative_to(ROOT)),
        "source_score_sha256": done["source_scores_sha256"],
        "training_completion_sha256": proof["training_completion_sha256"],
        "source_validation_sha256": ev.checkpoint_digest(output / "source_validation.json"),
        "splits": {"target_scores.csv": {"dataset": fold["target"], "split": fold["target_split"]}},
        "score_sha256": {}}
    ev.save_score_manifest(output, manifest)
    print("SOURCE GATES PASSED; opening fixed F3 ASV5 test", flush=True)
    rows = ev.read_dataset(fold["target"], fold["target_split"], args.data_root)
    expected = ev.canonical_score_labels(fold["target"], fold["target_split"], args.data_root, records=rows)
    loader = ev.make_eval_loader(ev.RawGATDataset(rows), num_workers=args.num_workers, prefetch_factor=args.prefetch_factor)
    ev.core.write_json(launch / "progress.json", {"phase": "target scoring", "total": len(rows),
                                                "target_access": True, "at_unix": time.time()})

    def checked_rows():
        tick = time.monotonic()
        for n, row in enumerate(ev.score_rows(model, loader, rows, fold["target"], args.data_root, device), 1):
            if time.monotonic()-tick >= 30:
                ev.check_runtime(guards)
                ev.core.write_json(launch / "progress.json", {"phase": "target scoring", "scored": n,
                    "total": len(rows), "target_access": True, "at_unix": time.time()})
                tick = time.monotonic()
            yield row

    path = output / "target_scores.csv"
    ev.write_score_csv(path, checked_rows())
    labels, scores = ev.read_score_csv(path, fold["target"], expected_labels=expected)
    manifest["score_sha256"][path.name] = ev.checkpoint_digest(path)
    ev.save_score_manifest(output, manifest)
    ev.check_runtime(guards)
    ev.core.write_json(launch / "progress.json", {"phase": "metrics/1000 conditional bootstrap intervals",
                                                "target_access": True, "at_unix": time.time()})
    report = ev.evaluate_transfer(sources, labels, scores, bootstrap_resamples=args.bootstrap_resamples, bootstrap_seed=2026)
    ev.check_runtime(guards)
    report.update(model=ev.core.FAMILY, fold="f3", seed=1234, sources=list(sources),
        target_domain=fold["target"], target_split=fold["target_split"],
        checkpoint_sha256=prepared["digest"], checkpoint_epoch=prepared["fit"]["best_epoch"],
        source_run=manifest["source_run"], training_completion_sha256=manifest["training_completion_sha256"],
        source_score_sha256=done["source_scores_sha256"], score_sha256=manifest["score_sha256"],
        source_sha256=guards, source_validation_sha256=manifest["source_validation_sha256"],
        source_verification="completed_ALL_source_training_reload_plus_fresh_first_middle_tail",
        precision="float32", eval_batch_size=1, input_policy="16kHz_first64600_repeat_short_no_normalization",
        score="spoof_logit_minus_bonafide_logit", num_workers=args.num_workers, prefetch_factor=args.prefetch_factor,
        pin_memory=True, cpu_threads=args.cpu_threads, feature_caches_saved=False, training_resumed=False,
        cuda_matmul_tf32=False, cudnn_tf32=True, cudnn_deterministic=True, cudnn_benchmark=False,
        peak_cuda_memory_allocated_bytes=torch.cuda.max_memory_allocated() if device.type == "cuda" else None,
        peak_cuda_memory_reserved_bytes=torch.cuda.max_memory_reserved() if device.type == "cuda" else None)
    ev.save_new(output / "metrics.json", report)
    ev.save_new(output / "evaluation_complete.json", {"model": ev.core.FAMILY, "fold": "f3", "seed": 1234,
        "checkpoint_sha256": prepared["digest"], "metrics_sha256": ev.checkpoint_digest(output / "metrics.json"),
        "score_manifest_sha256": ev.checkpoint_digest(output / "score_manifest.json"),
        "source_validation_sha256": manifest["source_validation_sha256"],
        "training_completion_sha256": manifest["training_completion_sha256"],
        "target_scores_sha256": manifest["score_sha256"][path.name], "target_recordings": len(labels)})
    print(f"COMPLETE RawGAT-ST F3 EER={report['target']['eer']*100:.5f}%", flush=True)


def wait_resources(launch, guards):
    while True:
        ev.check_runtime(guards)
        processes = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid",
            "--format=csv,noheader,nounits"], text=True).strip()
        free = float(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free",
            "--format=csv,noheader,nounits"], text=True).splitlines()[0])/1024
        ram = next(int(r.split()[1])/1024**2 for r in Path("/proc/meminfo").read_text().splitlines()
                   if r.startswith("MemAvailable:"))
        state = dict(phase="CPU-only evaluation resource gate", free_gpu_gib=free,
            required_free_gpu_gib=10, available_ram_gib=ram, allocator_cap_gib=4,
            unregistered_gpu_pids=processes.splitlines(), target_access=False, at_unix=time.time())
        ev.core.write_json(launch / "progress.json", state)
        if free >= 10 and ram >= 12 and not processes:
            ev.save_new(launch / "resource_release.json", state)
            return
        print("WAIT " + json.dumps(state), flush=True)
        time.sleep(30)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", choices=["f3"], default="f3")
    parser.add_argument("--seed", type=int, choices=[1234], default=1234)
    parser.add_argument("--data-root", type=Path, default=Path("/mnt/drive/audio-deepfake-cache"))
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--bootstrap-resamples", type=int, choices=[1000], default=1000)
    parser.add_argument("--verify-only", action="store_true", help="Read-only CPU source proof; no target/CUDA")
    args = parser.parse_args(argv)
    if args.num_workers < 0 or min(args.prefetch_factor, args.cpu_threads) < 1:
        parser.error("Invalid workers/prefetch/threads")
    torch.set_num_threads(args.cpu_threads)
    output = ROOT / "outputs/rawgat_st/evaluations/f3/1234"
    launch = output.parent / "launch"
    if output.exists() or (launch / "started.json").exists() or (launch / "exit.json").exists():
        raise FileExistsError("Prior F3 evaluation preserved; no retry/overwrite")
    with evaluation_scope():
        prepared, sources, calibration = prepare_completed(args.data_root)
        guards = dict(prepared["guards"])
        guards.update({str(p.relative_to(ROOT)): ev.checkpoint_digest(p)
            for p in [launch / "run.sh", launch / "authorization.json"] if p.exists()})
        prepared["guards"] = guards
        if args.verify_only:
            print("F3 completed ALL-source training CPU proof passed; target unopened; fresh GPU parity pending", flush=True)
            return
        launch.mkdir(parents=True, exist_ok=True)
        with (launch / "evaluation.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            ev.save_new(launch / "started.json", dict(pid=os.getpid(),
                proc_start_ticks=Path(f"/proc/{os.getpid()}/stat").read_text().split()[21],
                fold="f3", seed=1234, at_unix=time.time(), target_access=False))
            ev.save_new(launch / "source_guards.json", guards)
            wait_resources(launch, guards)
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA required; no fallback")
            device = torch.device("cuda")
            torch.cuda.set_per_process_memory_fraction(4*1024**3/torch.cuda.get_device_properties(0).total_memory)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = True
            ev.core.set_seed(1234)
            model = ev.RawGATST().to(device).eval()
            model.load_state_dict(prepared["checkpoint"]["model_state_dict"], strict=True)
            torch.cuda.reset_peak_memory_stats()
            indices = ev.bounded_parity(model, prepared["records"], sources, device)
            fresh = dict(indices=indices, passed=True, target_access=False,
                checkpoint_sha256=prepared["digest"], peak_reserved_gib=torch.cuda.max_memory_reserved()/1024**3)
            ev.save_new(launch / "bounded_source_parity.json", fresh)
            print("F3 fresh first/middle/tail source GPU parity passed", flush=True)
            evaluate_target(prepared, output, launch, model, sources, calibration, args, device, fresh, guards)


if __name__ == "__main__":
    main()
