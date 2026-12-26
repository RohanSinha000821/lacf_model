"""Fresh source-only RawGAT-ST F4; preserve all active trainers' guarded files."""

import argparse
from contextlib import contextmanager
import csv
import fcntl
import gc
import json
from pathlib import Path
import subprocess
import time

import torch

from audio_deepfake_detection.protocol import FOLDS, checkpoint_digest
from audio_deepfake_detection.metrics import read_score_csv
from scripts.rawgat_st import train as core, train_f2 as fitter

RUNTIME_FILES = (*fitter.RUNTIME_FILES, "scripts/rawgat_st/train_f4.py", "scripts/rawgat_st/F4.md")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", choices=["f4"], required=True)
    parser.add_argument("--seed", type=int, choices=[1234], default=1234)
    parser.add_argument("--data-root", type=Path, default=Path("/mnt/drive/audio-deepfake-cache"))
    parser.add_argument("--num-workers", type=int, default=16)
    parser.add_argument("--eval-workers", type=int, default=8)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--gpu-memory-budget-gib", type=float, choices=[15.], default=15.)
    args = parser.parse_args(argv)
    if min(args.num_workers, args.eval_workers) < 0 or min(args.prefetch_factor, args.cpu_threads) < 1:
        parser.error("Invalid workers/prefetch/CPU threads")
    return args


def source_ready(args):
    records = core.source_records(args.fold, args.data_root)
    if set(records) != set(FOLDS["f4"]["sources"]) or "asv2019" in records:
        raise ValueError("F4 source-only membership required")
    for parts in records.values():
        for rows in parts.values():
            if not rows or not all(Path(path).is_file() for path, _ in rows):
                raise FileNotFoundError("Missing canonical F4 source audio")
            for i in sorted({0, len(rows)//2, len(rows)-1}):
                wave, _ = core.RawGATDataset([rows[i]])[0]
                if wave.shape != (64600,) or not torch.isfinite(wave).all():
                    raise RuntimeError("Native source decode failed")
    return records


def read_original_order(path, domain, *, expected_labels=None):
    """Validate canonical membership, then retain the checkpoint's row order.

    The shared canonical reader sorts IDs when expected_labels is supplied.
    Comparing those arrays to original-order scores caused F1's export failure.
    Explicit ID-order checking also rejects swapped equal-label/equal-score rows.
    """
    read_score_csv(path, domain, expected_labels=expected_labels)
    if expected_labels is not None:
        with Path(path).open(newline="", encoding="utf-8") as handle:
            identifiers = [row["utterance_id"] for row in csv.DictReader(handle)]
        if identifiers != list(expected_labels):
            raise ValueError("Source CSV ID order differs: " + domain)
    return read_score_csv(path, domain)


@contextmanager
def runtime_scope():
    """Change bindings in this F4 process only; restore even after failure."""
    original = core.RUNTIME_FILES, core.read_score_csv
    core.RUNTIME_FILES = RUNTIME_FILES
    core.read_score_csv = read_original_order
    try:
        yield
    finally:
        core.RUNTIME_FILES, core.read_score_csv = original


def make_config(args, records, gpu):
    config = fitter.make_config(args, records, gpu)
    config["source_csv_order_validation"] = "canonical_membership_then_explicit_original_ID_order"
    return config


def main(argv=None):
    args = parse_args(argv)
    run = core.ROOT/"outputs"/core.FAMILY/args.fold/str(args.seed)
    if run.exists():
        raise FileExistsError("Existing attempt preserved; no retry/resume/overwrite")
    torch.set_num_threads(args.cpu_threads)
    records = source_ready(args)
    free = float(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free",
        "--format=csv,noheader,nounits"], text=True).splitlines()[0])/1024
    if free < args.gpu_memory_budget_gib+2:
        raise RuntimeError("Insufficient live GPU headroom; stop without retry")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required; no fallback")
    torch.cuda.set_per_process_memory_fraction(
        args.gpu_memory_budget_gib*1024**3/torch.cuda.get_device_properties(0).total_memory)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    core.set_seed(args.seed)
    run.parent.mkdir(parents=True, exist_ok=True)
    with (run.parent/".training.lock").open("a") as lock, runtime_scope():
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run.mkdir(exist_ok=False)
        config = make_config(args, records, torch.cuda.get_device_name())
        core.write_json(run/"config.json", config)
        model = core.RawGATST().cuda()
        train, dev = core.loaders(records, args)
        torch.cuda.reset_peak_memory_stats()
        try:
            start = time.monotonic()
            proof = core.preflight(model, train, dev, "cuda")
            torch.cuda.synchronize()
            proof.update(wall_seconds=time.monotonic()-start,
                peak_reserved_gib=torch.cuda.max_memory_reserved()/1024**3,
                peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3,
                config_sha256=checkpoint_digest(run/"config.json"))
            core.write_json(run/"source_preflight.json", proof)
            print("SOURCE GPU PREFLIGHT PASSED: "+json.dumps(proof), flush=True)
        except Exception as exc:
            core.write_json(run/"source_preflight_failed.json", {"error_type": type(exc).__name__,
                "error": str(exc), "automatic_retry": False})
            raise
        del model, train, dev
        gc.collect()
        torch.cuda.empty_cache()
        core.check_guards(config)
        core.set_seed(args.seed)
        model = core.RawGATST().cuda()
        train, dev = core.loaders(records, args)
        torch.cuda.reset_peak_memory_stats()
        completion = core.fit(model, train, dev, "cuda", run, config)
        completion.update(peak_cuda_memory_allocated_bytes=torch.cuda.max_memory_allocated(),
                          peak_cuda_memory_reserved_bytes=torch.cuda.max_memory_reserved())
        del model
        gc.collect()
        torch.cuda.empty_cache()
        core.finalize(core.RawGATST().cuda(), dev, "cuda", run, config, records, completion)
        print("COMPLETE: ALL source reload/calibration verified; ASV2019 target unopened", flush=True)


if __name__ == "__main__":
    main()
