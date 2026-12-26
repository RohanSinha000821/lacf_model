"""Recover F1 source exports, then evaluate the unchanged selected RawGAT-ST.

The failed training producer remains immutable. Recovery is a separate,
explicitly authorized producer; it does not resume fitting or replace history.
"""

import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

from audio_deepfake_detection.metrics import calibrate_source_scores, evaluate_transfer, read_score_csv, write_score_csv
from audio_deepfake_detection.protocol import FOLDS, canonical_score_labels, checkpoint_digest, read_dataset, save_score_manifest, utterance_id
from audio_deepfake_detection.sota.aasist import make_eval_loader
from audio_deepfake_detection.sota.rawgat_st import RawGATST, RawGATDataset
from scripts.aasist.evaluate import score_rows
from scripts.rawgat_st import train as core

ROOT = core.ROOT
FOLD, SEED = "f1", 1234
CODE_FILES = ("scripts/rawgat_st/evaluate_f1.py", "scripts/rawgat_st/EVALUATION.md", "scripts/aasist/evaluate.py")


def read(path):
    return json.loads(Path(path).read_text())


def save_new(path, value):
    path = Path(path)
    if path.exists():
        raise FileExistsError("Prior artifact preserved: " + str(path))
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("x") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
    temporary.replace(path)


def check_runtime(guards):
    for relative, digest in guards.items():
        if checkpoint_digest(ROOT / relative) != digest:
            raise RuntimeError("Protected runtime/artifact changed: " + relative)


def verify_recipe(config):
    expected = {"fold": FOLD, "seed": SEED, "run_name": core.FAMILY,
        "sources": list(FOLDS[FOLD]["sources"]), "target": FOLDS[FOLD]["target"], "target_access": False,
        "model_config": core.MODEL_CONFIG, "upstream_commit": core.UPSTREAM_COMMIT,
        "parameter_count": 440810, "precision": "float32", "batch_size": 10,
        "gradient_accumulation_steps": 1, "eval_batch_size": 1, "optimizer": "Adam",
        "learning_rate": 1e-4, "weight_decay": 1e-4, "amsgrad": False, "scheduler": "constant",
        "maximum_epochs": 300, "patience": 5, "class_weights": [.9, .1], "frequency_masking": True,
        "input_policy": "16kHz_first64600_repeat_short_no_normalization_both_train_dev",
        "selection": "strict_equal_domain_macro_source_dev_eer_ties_earlier",
        "sampler": "equal_domain_natural_classes_replacement_N_draws", "training_resume": False,
        "cuda_matmul_tf32": False, "cudnn_tf32": True, "cudnn_deterministic": True, "cudnn_benchmark": False}
    for name, value in expected.items():
        if config.get(name) != value:
            raise ValueError("RawGAT F1 recipe mismatch: " + name)


def verify_fit_history(config, checkpoint, last, history):
    verify_recipe(config)
    for cp in (checkpoint, last):
        if (cp.get("config") != config or cp.get("format") != core.FORMAT
                or cp.get("fold") != FOLD or cp.get("seed") != SEED):
            raise ValueError("Foreign RawGAT fit checkpoint")
    best, best_epoch, stale = math.inf, 0, 0
    for epoch, row in enumerate(history, 1):
        eer = row["source_dev"]["macro_eer"]
        if row["epoch"] != epoch or not math.isfinite(eer) or not 0 <= eer <= 1:
            raise ValueError("Incomplete or invalid source history")
        if eer < best:
            best, best_epoch, stale = eer, epoch, 0
        else:
            stale += 1
        if row["best_epoch"] != best_epoch or row["bad_epochs"] != stale:
            raise ValueError("Source-only selection history differs")
        if stale >= config["patience"] and epoch != len(history):
            raise ValueError("History continued after early stopping")
    if (not history or last["epoch"] != len(history) or checkpoint["epoch"] != best_epoch
            or checkpoint["source_dev"] != history[best_epoch-1]["source_dev"]
            or last["source_dev"] != history[-1]["source_dev"] or last["bad_epochs"] != stale
            or not (stale >= config["patience"] or len(history) == config["maximum_epochs"])):
        raise ValueError("Fitting did not verifiably finish with the selected source checkpoint")
    return {"fold": FOLD, "seed": SEED, "best_epoch": best_epoch, "final_epoch": len(history),
            "best_macro_source_dev_eer": best, "early_stopped": stale >= config["patience"],
            "optimizer_updates": last["optimizer_updates"], "target_access": False}


def verified_csv(path, domain, rows, data_root, expected_scores):
    # Canonical membership validation sorts IDs. Do not compare that permutation
    # with original-order checkpoint arrays or use it for calibration reductions.
    read_score_csv(path, domain, expected_labels=canonical_score_labels(domain, "dev", data_root, records=rows))
    labels, scores = read_score_csv(path, domain)
    if (not np.array_equal(labels, [label for _, label in rows])
            or not np.array_equal(scores, expected_scores)):
        raise ValueError("Original-order source CSV scores differ: " + domain)
    # Labels/scores alone cannot prove order when two records share both values.
    import csv
    with Path(path).open(newline="") as handle:
        ids = [row["utterance_id"] for row in csv.DictReader(handle)]
    if ids != [utterance_id(path, domain, data_root) for path, _ in rows]:
        raise ValueError("Source CSV ID order differs: " + domain)
    return labels, scores


def prepare_fit(run, data_root):
    """CPU-only verification of completed fitting, failed exporter and all sources."""
    run, data_root = Path(run), Path(data_root)
    producer = run.parent / "launch"
    if (run / "training_complete.json").exists():
        raise ValueError("This recovery applies only to the preserved failed F1 export")
    config = read(run / "config.json")
    if str(data_root) != config["data_root"]:
        raise ValueError("Source root differs from original fitting")
    original_exit = read(producer / "exit.json")
    if (original_exit.get("trainer_exit") != 1 or original_exit.get("logger_exit") != 0
            or original_exit.get("verified_complete") is not False or original_exit.get("target_access") is not False
            or not (run / "training.log").read_text().rstrip().endswith("RuntimeError: Source CSV round trip differs")):
        raise ValueError("Original failure is not the diagnosed CSV-order export failure")
    started = read(producer / "started.json")
    proc = Path(f"/proc/{started['pid']}/stat")
    if proc.exists() and proc.read_text().split()[21] == started["proc_start_ticks"]:
        raise ValueError("Original F1 producer still active")
    original_guards = read(producer / "source_guards.json")
    check_runtime(original_guards)
    core.check_guards(config)
    checkpoint = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
    last = torch.load(run / "last.pt", map_location="cpu", weights_only=True)
    history = [json.loads(row) for row in (run / "history.jsonl").read_text().splitlines()]
    fit = verify_fit_history(config, checkpoint, last, history)
    preflight = read(run / "source_preflight.json")
    if (preflight.get("config_sha256") != checkpoint_digest(run / "config.json")
            or preflight.get("first_middle_tail_source_reload_bit_exact") is not True
            or preflight.get("full_training_batch_size") != 10):
        raise ValueError("Original source GPU preflight proof differs")
    all_records = core.source_records(FOLD, data_root)
    if core.source_identity(all_records, data_root) != config["source_identity"]:
        raise ValueError("Current canonical train/dev membership differs")
    records = {domain: parts["dev"] for domain, parts in all_records.items()}
    sources = {}
    if set(checkpoint["source_dev_scores"]) != set(records):
        raise ValueError("Checkpoint source score membership differs")
    for domain, rows in records.items():
        scores = checkpoint["source_dev_scores"][domain].numpy()
        if scores.shape != (len(rows),) or not np.isfinite(scores).all():
            raise ValueError("Invalid selected source scores: " + domain)
        sources[domain] = (np.array([y for _, y in rows]), scores)
        old_csv = run / f"source_dev_{domain}.csv"
        if old_csv.exists():
            verified_csv(old_csv, domain, rows, data_root, scores)
    if core.source_metrics(sources) != checkpoint["source_dev"]:
        raise ValueError("Selected checkpoint source metrics differ")
    files = [run / name for name in ("best.pt", "last.pt", "config.json", "history.jsonl", "source_preflight.json", "training.log")]
    files += list(run.glob("source_dev_*.csv"))
    files += [producer / name for name in ("exit.json", "started.json", "source_guards.json")]
    guards = {**original_guards, **{name: checkpoint_digest(ROOT / name) for name in CODE_FILES}}
    guards.update({str(path.relative_to(ROOT)): checkpoint_digest(path) for path in files})
    return {"run": run, "config": config, "checkpoint": checkpoint, "fit": fit,
            "sources": sources, "records": records, "guards": guards,
            "digest": checkpoint_digest(run / "best.pt"), "original_exit": original_exit}


@torch.inference_mode()
def bounded_parity(model, records, sources, device):
    model.eval()
    proof = {}
    for domain, rows in records.items():
        indices = sorted({0, len(rows)//2, len(rows)-1})
        for i in indices:
            wave, label = RawGATDataset([rows[i]])[0]
            score = model.spoof_score(model(wave.unsqueeze(0).to(device))).float().cpu().item()
            if label != sources[domain][0][i] or score != sources[domain][1][i]:
                raise ValueError(f"Fresh selected-source parity differs: {domain}/{i}")
        proof[domain] = indices
    return proof


def recover_sources(prepared, recovery, model, args, device, bounded):
    if recovery.exists():
        raise FileExistsError("Previous recovery preserved; no retry/overwrite")
    guards = prepared["guards"]
    check_runtime(guards)
    loaders = {d: make_eval_loader(RawGATDataset(rows), num_workers=args.num_workers,
               prefetch_factor=args.prefetch_factor) for d, rows in prepared["records"].items()}
    print("Fresh ALL-source reload verification; targets remain unopened", flush=True)
    actual = core.score_sources(model, loaders, device)
    if (core.source_metrics(actual) != prepared["checkpoint"]["source_dev"]
            or any(not np.array_equal(actual[d][0], y) or not np.array_equal(actual[d][1], s)
                   for d, (y, s) in prepared["sources"].items())):
        raise ValueError("ALL selected-source scores differ; target remains closed")
    check_runtime(guards)
    recovery.mkdir(parents=True, exist_ok=False)
    hashes, exported = {}, {}
    for domain, rows in prepared["records"].items():
        path = recovery / f"source_dev_{domain}.csv"
        write_score_csv(path, ((utterance_id(p, domain, args.data_root), domain, y, float(s))
            for (p, y), s in zip(rows, actual[domain][1])))
        exported[domain] = verified_csv(path, domain, rows, args.data_root, actual[domain][1])
        hashes[path.name] = checkpoint_digest(path)
    calibration = calibrate_source_scores(prepared["sources"])
    if calibrate_source_scores(actual) != calibration or calibrate_source_scores(exported) != calibration:
        raise ValueError("Source calibration changed during recovery")
    validation = {"checkpoint_sha256": prepared["digest"], "all_source_scores_reloaded_bit_exact": True,
        "canonical_source_identity": prepared["config"]["source_identity"], "exact_exported_calibration": True,
        "fresh_source_bit_exact_indices": bounded, "source_csv_sha256": hashes,
        "source_sha256": guards, "target_access": False, "original_training_producer_exit": prepared["original_exit"],
        "recovery_reason": "CSV reader sorted IDs; original-order comparison was invalid",
        "training_resumed": False, "checkpoint_changed": False, "original_files_preserved": True}
    save_new(recovery / "source_validation.json", validation)
    save_new(recovery / "source_calibration.json", calibration)
    save_new(recovery / "score_manifest.json", {"model": core.FAMILY, "fold": FOLD, "seed": SEED,
        "checkpoint_sha256": prepared["digest"], "source_validation_sha256": checkpoint_digest(recovery / "source_validation.json"),
        "score_sha256": hashes, "target_access": False})
    complete = {**prepared["fit"], "model": core.FAMILY, "checkpoint_sha256": prepared["digest"],
        "original_training_run": str(prepared["run"].relative_to(ROOT)), "source_scores_sha256": hashes,
        "source_sha256": guards, "fit_finished_verified": True,
        "selected_checkpoint_reloaded_and_source_verified": True, "original_training_exit_preserved": True,
        "at_unix": time.time()}
    for name in ("source_validation", "source_calibration", "score_manifest"):
        complete[name + "_sha256"] = checkpoint_digest(recovery / (name + ".json"))
    check_runtime(guards)
    save_new(recovery / "recovery_complete.json", complete)
    print("RECOVERY COMPLETE: all source scores/ID-aligned CSVs/exact calibration verified", flush=True)
    return exported, calibration


def evaluate_target(prepared, recovery, output, launch, model, sources, calibration, args, device):
    if output.exists():
        raise FileExistsError("Prior target attempt preserved; no retry/overwrite")
    done = verify_recovery(prepared, recovery, sources, calibration, args.data_root)
    guards = dict(prepared["guards"])
    guards.update({str(p.relative_to(ROOT)): checkpoint_digest(p) for p in recovery.iterdir() if p.is_file()})
    check_runtime(guards)
    if calibrate_source_scores(sources) != calibration:
        raise ValueError("Calibration differs before target")
    output.mkdir(parents=True, exist_ok=False)
    save_new(output / "source_validation.json", {"checkpoint_sha256": prepared["digest"],
        "recovery_completion_sha256": checkpoint_digest(recovery / "recovery_complete.json"),
        "fresh_all_source_scores_bit_exact": True, "exact_source_calibration": True,
        "source_sha256": guards, "target_access": False})
    manifest = {"model": core.FAMILY, "fold": FOLD, "seed": SEED, "checkpoint_sha256": prepared["digest"],
        "checkpoint_epoch": prepared["fit"]["best_epoch"], "source_run": str(prepared["run"].relative_to(ROOT)),
        "source_recovery": str(recovery.relative_to(ROOT)), "source_score_sha256": done["source_scores_sha256"],
        "recovery_completion_sha256": checkpoint_digest(recovery / "recovery_complete.json"),
        "source_validation_sha256": checkpoint_digest(output / "source_validation.json"),
        "splits": {"target_scores.csv": {"dataset": FOLDS[FOLD]["target"], "split": FOLDS[FOLD]["target_split"]}},
        "score_sha256": {}}
    save_score_manifest(output, manifest)
    print("SOURCE GATES PASSED; opening fixed F1 SpeechFake test", flush=True)
    fold = FOLDS[FOLD]
    rows = read_dataset(fold["target"], fold["target_split"], args.data_root)
    expected = canonical_score_labels(fold["target"], fold["target_split"], args.data_root, records=rows)
    loader = make_eval_loader(RawGATDataset(rows), num_workers=args.num_workers, prefetch_factor=args.prefetch_factor)
    core.write_json(launch / "progress.json", {"phase": "target scoring", "total": len(rows),
                                             "target_access": True, "at_unix": time.time()})
    def checked_rows():
        tick = time.monotonic()
        for n, row in enumerate(score_rows(model, loader, rows, fold["target"], args.data_root, device), 1):
            if time.monotonic()-tick >= 30:
                check_runtime(guards)
                core.write_json(launch / "progress.json", {"phase": "target scoring", "scored": n,
                    "total": len(rows), "target_access": True, "at_unix": time.time()})
                tick = time.monotonic()
            yield row
    path = output / "target_scores.csv"
    write_score_csv(path, checked_rows())
    labels, scores = read_score_csv(path, fold["target"], expected_labels=expected)
    manifest["score_sha256"][path.name] = checkpoint_digest(path)
    save_score_manifest(output, manifest)
    check_runtime(guards)
    core.write_json(launch / "progress.json", {"phase": "metrics/1000 conditional bootstrap intervals",
                                             "target_access": True, "at_unix": time.time()})
    report = evaluate_transfer(sources, labels, scores, bootstrap_resamples=args.bootstrap_resamples, bootstrap_seed=2026)
    check_runtime(guards)
    report.update(model=core.FAMILY, fold=FOLD, seed=SEED, sources=list(sources), target_domain=fold["target"],
        target_split=fold["target_split"], checkpoint_sha256=prepared["digest"], checkpoint_epoch=prepared["fit"]["best_epoch"],
        source_recovery=manifest["source_recovery"], recovery_completion_sha256=manifest["recovery_completion_sha256"],
        source_score_sha256=done["source_scores_sha256"], score_sha256=manifest["score_sha256"], source_sha256=guards,
        source_validation_sha256=manifest["source_validation_sha256"], precision="float32", eval_batch_size=1,
        input_policy="16kHz_first64600_repeat_short_no_normalization", score="spoof_logit_minus_bonafide_logit",
        num_workers=args.num_workers, prefetch_factor=args.prefetch_factor, pin_memory=True,
        cpu_threads=args.cpu_threads, feature_caches_saved=False, training_resumed=False,
        cuda_matmul_tf32=False, cudnn_tf32=True, cudnn_deterministic=True, cudnn_benchmark=False,
        comparison_wide_freeze_confirmed_by_operator=False,
        peak_cuda_memory_allocated_bytes=torch.cuda.max_memory_allocated() if device.type == "cuda" else None,
        peak_cuda_memory_reserved_bytes=torch.cuda.max_memory_reserved() if device.type == "cuda" else None)
    save_new(output / "metrics.json", report)
    save_new(output / "evaluation_complete.json", {"model": core.FAMILY, "fold": FOLD, "seed": SEED,
        "checkpoint_sha256": prepared["digest"], "metrics_sha256": checkpoint_digest(output / "metrics.json"),
        "score_manifest_sha256": checkpoint_digest(output / "score_manifest.json"),
        "source_validation_sha256": manifest["source_validation_sha256"],
        "recovery_completion_sha256": manifest["recovery_completion_sha256"],
        "target_scores_sha256": manifest["score_sha256"][path.name], "target_recordings": len(labels)})
    print(f"COMPLETE RawGAT-ST F1 EER={report['target']['eer']*100:.5f}%", flush=True)


def verify_recovery(prepared, recovery, sources, calibration, data_root):
    done = read(recovery / "recovery_complete.json")
    if (done.get("selected_checkpoint_reloaded_and_source_verified") is not True
            or done.get("fit_finished_verified") is not True or done.get("original_training_exit_preserved") is not True
            or done.get("checkpoint_sha256") != prepared["digest"] or done.get("target_access") is not False
            or done.get("source_sha256") != prepared["guards"]
            or any(done.get(k) != v for k, v in prepared["fit"].items())):
        raise ValueError("Source recovery gate did not verify")
    check_runtime(prepared["guards"])
    for name in ("source_validation", "source_calibration", "score_manifest"):
        if checkpoint_digest(recovery / (name + ".json")) != done[name + "_sha256"]:
            raise ValueError("Recovered artifact changed: " + name)
    validation = read(recovery / "source_validation.json")
    manifest = read(recovery / "score_manifest.json")
    if (validation.get("checkpoint_sha256") != prepared["digest"]
            or validation.get("all_source_scores_reloaded_bit_exact") is not True
            or validation.get("exact_exported_calibration") is not True
            or validation.get("canonical_source_identity") != prepared["config"]["source_identity"]
            or validation.get("original_training_producer_exit") != prepared["original_exit"]
            or manifest.get("checkpoint_sha256") != prepared["digest"]
            or manifest.get("source_validation_sha256") != done["source_validation_sha256"]
            or manifest.get("model") != core.FAMILY or manifest.get("fold") != FOLD or manifest.get("seed") != SEED
            or validation.get("target_access") is not False or manifest.get("target_access") is not False):
        raise ValueError("Recovered source proof identity differs")
    hashes = done["source_scores_sha256"]
    if (set(hashes) != {f"source_dev_{d}.csv" for d in sources}
            or validation.get("source_csv_sha256") != hashes or manifest.get("score_sha256") != hashes):
        raise ValueError("Recovered source score membership differs")
    for domain, rows in prepared["records"].items():
        path = recovery / f"source_dev_{domain}.csv"
        if checkpoint_digest(path) != hashes[path.name]:
            raise ValueError("Recovered CSV changed: " + domain)
        labels, scores = verified_csv(path, domain, rows, data_root, prepared["sources"][domain][1])
        if not np.array_equal(labels, sources[domain][0]) or not np.array_equal(scores, sources[domain][1]):
            raise ValueError("Recovered source arrays differ")
    if (read(recovery / "source_calibration.json") != calibration
            or calibrate_source_scores(sources) != calibration
            or calibrate_source_scores(prepared["sources"]) != calibration):
        raise ValueError("Recovered source calibration differs")
    return done


def wait_resources(launch, guards):
    peer_file = ROOT / "outputs/rawgat_st/f2/launch/started.json"
    while True:
        check_runtime(guards)
        used = {}
        for line in subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                                            "--format=csv,noheader,nounits"], text=True).splitlines():
            pid, memory = line.split(",")
            used[int(pid)] = float(memory)/1024
        unused = 0.
        if peer_file.exists():
            peer = read(peer_file)
            proc = Path(f"/proc/{peer['pid']}/stat")
            if proc.exists() and proc.read_text().split()[21] == peer["proc_start_ticks"]:
                unused = max(0., 15.5-used.get(peer["pid"], 0.))
        free = float(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True).splitlines()[0])/1024
        ram = next(int(row.split()[1])/1024**2 for row in Path("/proc/meminfo").read_text().splitlines() if row.startswith("MemAvailable:"))
        status = {"phase": "CPU-only resource gate", "free_gpu_gib": free, "required_free_gpu_gib": 10+unused,
                  "unused_rawgat_f2_peak_gib": unused, "available_ram_gib": ram,
                  "allocator_cap_gib": 4, "shared_margin_gib": 4, "target_access": False, "at_unix": time.time()}
        core.write_json(launch / "progress.json", status)
        if free >= 10+unused and ram >= 12:
            save_new(launch / "resource_release.json", status)
            return
        print("WAIT " + json.dumps(status), flush=True)
        time.sleep(30)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", choices=[FOLD], required=True)
    parser.add_argument("--seed", type=int, choices=[SEED], default=SEED)
    parser.add_argument("--data-root", type=Path, default=Path("/mnt/drive/audio-deepfake-cache"))
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--bootstrap-resamples", type=int, choices=[1000], default=1000)
    parser.add_argument("--verify-only", action="store_true", help="CPU fitting/failed-export diagnosis only; no target or CUDA")
    args = parser.parse_args(argv)
    if args.num_workers < 0 or min(args.prefetch_factor, args.cpu_threads) < 1:
        parser.error("Invalid workers/prefetch/threads")
    torch.set_num_threads(args.cpu_threads)
    run = ROOT / "outputs/rawgat_st/f1/1234"
    recovery = run.parent / "source_recovery/1234"
    output = ROOT / "outputs/rawgat_st/evaluations/f1/1234"
    launch = output.parent / "launch"
    if recovery.exists() or output.exists():
        raise FileExistsError("Previous recovery/evaluation preserved; no automatic retry")
    prepared = prepare_fit(run, args.data_root)
    if args.verify_only:
        print("CPU fit/CSV-order diagnosis passed; full GPU source verification pending; target unopened", flush=True)
        return
    launch.mkdir(parents=True, exist_ok=True)
    with (launch / "evaluation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        save_new(launch / "started.json", {"pid": os.getpid(),
            "proc_start_ticks": Path(f"/proc/{os.getpid()}/stat").read_text().split()[21],
            "fold": FOLD, "seed": SEED, "at_unix": time.time(), "target_access": False})
        save_new(launch / "source_guards.json", prepared["guards"])
        wait_resources(launch, prepared["guards"])
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA required; no fallback")
        torch.cuda.set_per_process_memory_fraction(4*1024**3/torch.cuda.get_device_properties(0).total_memory)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = True
        core.set_seed(SEED)
        model = RawGATST().cuda().eval()
        model.load_state_dict(prepared["checkpoint"]["model_state_dict"], strict=True)
        torch.cuda.reset_peak_memory_stats()
        bounded = bounded_parity(model, prepared["records"], prepared["sources"], "cuda")
        save_new(launch / "bounded_source_parity.json", {"indices": bounded, "checkpoint_sha256": prepared["digest"],
            "passed": True, "target_access": False, "peak_reserved_gib": torch.cuda.max_memory_reserved()/1024**3})
        core.write_json(launch / "progress.json", {"phase": "fresh ALL-source reload verification",
            "total": sum(map(len, prepared["records"].values())), "target_access": False, "at_unix": time.time()})
        sources, calibration = recover_sources(prepared, recovery, model, args, torch.device("cuda"), bounded)
        evaluate_target(prepared, recovery, output, launch, model, sources, calibration, args, torch.device("cuda"))


if __name__ == "__main__":
    main()
