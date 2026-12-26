"""Native F2 evaluation using completed source recovery, without refitting."""

import argparse
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import time

import torch

from scripts.rawgat_st import recover_f2 as recovery

ev = recovery.recovery
ROOT = recovery.ROOT
CODE_FILES = ("scripts/rawgat_st/evaluate_f2.py", "scripts/rawgat_st/EVALUATION_F2.md")


def prepare_completed(data_root):
    """Validate the original fit and immutable, separately completed recovery."""
    run = ROOT / "outputs/rawgat_st/f2/1234"
    recovered = run.parent / "source_recovery/1234"
    prepared = recovery.prepare_fit(run, data_root)
    done = ev.read(recovered / "recovery_complete.json")
    recorded = done["source_sha256"]
    if any(recorded.get(name) != digest for name, digest in prepared["guards"].items()):
        raise ValueError("Recovery and original fitting/runtime identities differ")
    # The recovery producer also guarded its own launcher/queued provenance.
    # Retain that exact set; verify_recovery requires equality, not a subset.
    prepared["guards"] = recorded
    ev.check_runtime(recorded)
    launch = recovered.parent / "launch"
    status = ev.read(launch / "exit.json")
    complete = ev.read(launch / "complete.json")
    if (status.get("recovery_exit") != 0 or status.get("logger_exit") != 0
            or status.get("verified_complete") is not True
            or status.get("verification_error") is not None
            or status.get("target_access") is not False
            or complete.get("target_access") is not False
            or complete.get("recovery_completion_sha256") != ev.checkpoint_digest(recovered / "recovery_complete.json")):
        raise ValueError("F2 source recovery producer did not verifiably complete")
    sources = prepared["sources"]
    calibration = ev.calibrate_source_scores(sources)
    ev.verify_recovery(prepared, recovered, sources, calibration, data_root)
    return prepared, recovered, sources, calibration


@contextmanager
def evaluation_scope(guards):
    """Bind F2 locally, retaining new evaluator and active-peer source guards.

    Original F1 evaluation and F2 recovery bytes are themselves immutable proof
    artifacts. Reuse their verification with restored process-local bindings.
    """
    original_check = ev.check_runtime

    def check(current):
        original_check(guards)
        original_check(current)

    with recovery.runtime_scope():
        ev.check_runtime = check
        try:
            yield
        finally:
            ev.check_runtime = original_check


def evaluate_target(prepared, recovered, output, launch, model, sources, calibration, args, device, fresh, guards):
    """Export only F2 CFAD clean unseen scores after historical and fresh gates."""
    if output.exists():
        raise FileExistsError("Prior target attempt preserved; no retry/overwrite")
    expected_indices = {d: sorted({0, len(rows)//2, len(rows)-1}) for d, rows in prepared["records"].items()}
    if (fresh.get("passed") is not True or fresh.get("target_access") is not False
            or fresh.get("checkpoint_sha256") != prepared["digest"] or fresh.get("indices") != expected_indices):
        raise ValueError("Fresh source parity must pass before target export")
    done = ev.verify_recovery(prepared, recovered, sources, calibration, args.data_root)
    guards = {**prepared["guards"], **guards,
              **{str(p.relative_to(ROOT)): ev.checkpoint_digest(p) for p in recovered.iterdir() if p.is_file()}}
    ev.check_runtime(guards)
    output.mkdir(parents=True, exist_ok=False)
    proof = {"checkpoint_sha256": prepared["digest"],
        "recovery_completion_sha256": ev.checkpoint_digest(recovered / "recovery_complete.json"),
        "completed_recovery_all_source_scores_bit_exact": True,
        "fresh_bounded_source_scores_bit_exact": True, "fresh_source_bit_exact_indices": fresh["indices"],
        "fresh_all_source_scores_bit_exact": False, "exact_source_calibration": True,
        "source_sha256": guards, "target_access": False}
    ev.save_new(output / "source_validation.json", proof)
    fold = ev.FOLDS["f2"]
    manifest = {"model": ev.core.FAMILY, "fold": "f2", "seed": 1234,
        "checkpoint_sha256": prepared["digest"], "checkpoint_epoch": prepared["fit"]["best_epoch"],
        "source_run": str(prepared["run"].relative_to(ROOT)), "source_recovery": str(recovered.relative_to(ROOT)),
        "source_score_sha256": done["source_scores_sha256"],
        "recovery_completion_sha256": proof["recovery_completion_sha256"],
        "source_validation_sha256": ev.checkpoint_digest(output / "source_validation.json"),
        "splits": {"target_scores.csv": {"dataset": fold["target"], "split": fold["target_split"]}},
        "score_sha256": {}}
    ev.save_score_manifest(output, manifest)
    print("SOURCE GATES PASSED; opening fixed F2 CFAD clean unseen test", flush=True)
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
    report.update(model=ev.core.FAMILY, fold="f2", seed=1234, sources=list(sources),
        target_domain=fold["target"], target_split=fold["target_split"],
        checkpoint_sha256=prepared["digest"], checkpoint_epoch=prepared["fit"]["best_epoch"],
        source_recovery=manifest["source_recovery"], recovery_completion_sha256=manifest["recovery_completion_sha256"],
        source_score_sha256=done["source_scores_sha256"], score_sha256=manifest["score_sha256"],
        source_sha256=guards, source_validation_sha256=manifest["source_validation_sha256"],
        source_verification="completed_ALL_source_recovery_plus_fresh_first_middle_tail",
        precision="float32", eval_batch_size=1, input_policy="16kHz_first64600_repeat_short_no_normalization",
        score="spoof_logit_minus_bonafide_logit", num_workers=args.num_workers, prefetch_factor=args.prefetch_factor,
        pin_memory=True, cpu_threads=args.cpu_threads, feature_caches_saved=False, training_resumed=False,
        cuda_matmul_tf32=False, cudnn_tf32=True, cudnn_deterministic=True, cudnn_benchmark=False,
        peak_cuda_memory_allocated_bytes=torch.cuda.max_memory_allocated() if device.type == "cuda" else None,
        peak_cuda_memory_reserved_bytes=torch.cuda.max_memory_reserved() if device.type == "cuda" else None)
    ev.save_new(output / "metrics.json", report)
    ev.save_new(output / "evaluation_complete.json", {"model": ev.core.FAMILY, "fold": "f2", "seed": 1234,
        "checkpoint_sha256": prepared["digest"], "metrics_sha256": ev.checkpoint_digest(output / "metrics.json"),
        "score_manifest_sha256": ev.checkpoint_digest(output / "score_manifest.json"),
        "source_validation_sha256": manifest["source_validation_sha256"],
        "recovery_completion_sha256": manifest["recovery_completion_sha256"],
        "target_scores_sha256": manifest["score_sha256"][path.name], "target_recordings": len(labels)})
    print(f"COMPLETE RawGAT-ST F2 EER={report['target']['eer']*100:.5f}%", flush=True)


def evaluation_guards():
    paths = [ROOT / name for name in CODE_FILES]
    launch = ROOT / "outputs/rawgat_st/evaluations/f2/launch"
    paths += [launch / name for name in ("run.sh", "authorization.json") if (launch / name).exists()]
    guards = {str(p.relative_to(ROOT)): ev.checkpoint_digest(p) for p in paths}
    peer = ROOT / "outputs/rawgat_st/f3/launch/source_guards.json"
    if peer.exists():
        guards.update(ev.read(peer))
        guards[str(peer.relative_to(ROOT))] = ev.checkpoint_digest(peer)
    return guards


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", choices=["f2"], default="f2")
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
    output = ROOT / "outputs/rawgat_st/evaluations/f2/1234"
    launch = output.parent / "launch"
    if output.exists() or (launch / "started.json").exists() or (launch / "exit.json").exists():
        raise FileExistsError("Prior F2 evaluation preserved; no retry/overwrite")
    guards = evaluation_guards()
    fresh = {}
    with evaluation_scope(guards):
        prepared, recovered, sources, calibration = prepare_completed(args.data_root)
        if args.verify_only:
            print("F2 completed source-recovery CPU proof passed; target unopened; fresh GPU parity pending", flush=True)
            return
        launch.mkdir(parents=True, exist_ok=True)
        with (launch / "evaluation.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            ev.save_new(launch / "started.json", {"pid": os.getpid(),
                "proc_start_ticks": Path(f"/proc/{os.getpid()}/stat").read_text().split()[21],
                "fold": "f2", "seed": 1234, "at_unix": time.time(), "target_access": False})
            ev.save_new(launch / "source_guards.json", {**prepared["guards"], **guards})
            # This existing CPU gate reserves F3's unused 15.5GiB process peak,
            # 4GiB evaluation tensors + 2GiB overhead + 4GiB shared, and 12GiB RAM.
            recovery.wait_resources(launch, prepared["guards"])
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
            fresh.update(indices=indices, passed=True, target_access=False,
                         checkpoint_sha256=prepared["digest"],
                         peak_reserved_gib=torch.cuda.max_memory_reserved()/1024**3)
            ev.save_new(launch / "bounded_source_parity.json", fresh)
            print("F2 fresh source parity passed; opening fixed CFAD clean unseen test", flush=True)
            evaluate_target(prepared, recovered, output, launch, model, sources, calibration, args, device, fresh, guards)


if __name__ == "__main__":
    main()
