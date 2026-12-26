"""Fresh RawGAT-ST F2 using the unchanged guarded F1 fitting implementation."""

import argparse
from contextlib import contextmanager
import fcntl
import gc
import json
from pathlib import Path
import subprocess
import time

import torch

from audio_deepfake_detection.protocol import FOLDS, checkpoint_digest
from scripts.rawgat_st import train as core

RUNTIME_FILES = (*core.RUNTIME_FILES, "scripts/rawgat_st/train_f2.py", "scripts/rawgat_st/F2.md")


@contextmanager
def runtime_scope():
    """Extend this process's guards without editing the running F1 source."""
    original = core.RUNTIME_FILES
    core.RUNTIME_FILES = RUNTIME_FILES
    try:
        yield
    finally:
        core.RUNTIME_FILES = original


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", choices=["f2"], required=True)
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
    if set(records) != set(FOLDS["f2"]["sources"]) or "cfad" in records:
        raise ValueError("F2 source-only membership required")
    for parts in records.values():
        for rows in parts.values():
            if not rows or not all(Path(p).is_file() for p, _ in rows):
                raise FileNotFoundError("Missing canonical F2 source audio")
            for i in sorted({0, len(rows)//2, len(rows)-1}):
                wave, _ = core.RawGATDataset([rows[i]])[0]
                if wave.shape != (64600,) or not torch.isfinite(wave).all():
                    raise RuntimeError("Native source decode failed")
    return records


def make_config(args, records, gpu):
    config = {**vars(args), "data_root": str(args.data_root), "run_name": core.FAMILY,
        "model_config": core.MODEL_CONFIG, "upstream_commit": core.UPSTREAM_COMMIT,
        "parameter_count": core.PARAMETER_COUNT, "precision": "float32", "sources": list(records),
        "source_identity": core.source_identity(records, args.data_root), "source_sha256": core.source_guards(),
        "target": FOLDS[args.fold]["target"], "target_access": False,
        "batch_size": core.BATCH_SIZE, "gradient_accumulation_steps": 1, "eval_batch_size": 1,
        "pin_memory": True, "persistent_workers": True, "learning_rate": core.LEARNING_RATE,
        "weight_decay": core.WEIGHT_DECAY, "optimizer": "Adam", "amsgrad": False,
        "scheduler": "constant", "maximum_epochs": core.MAX_EPOCHS, "patience": core.PATIENCE,
        "class_weights": [.9, .1], "frequency_masking": True,
        "input_policy": "16kHz_first64600_repeat_short_no_normalization_both_train_dev",
        "selection": "strict_equal_domain_macro_source_dev_eer_ties_earlier",
        "sampler": "equal_domain_natural_classes_replacement_N_draws", "training_resume": False,
        "initialization": "fresh random complete released two-encoder model; no task checkpoint",
        "torch": str(torch.__version__), "gpu": gpu, "cuda": torch.version.cuda,
        "cuda_matmul_tf32": False, "cudnn_tf32": True, "cudnn_deterministic": True,
        "cudnn_benchmark": False}
    return json.loads(json.dumps(config))


def main(argv=None):
    args = parse_args(argv)
    run = core.ROOT/"outputs"/core.FAMILY/args.fold/str(args.seed)
    if run.exists():
        raise FileExistsError("Existing attempt preserved; no retry/resume/overwrite")
    torch.set_num_threads(args.cpu_threads)
    records = source_ready(args)  # CPU source readiness before CUDA allocation.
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
        print("COMPLETE: ALL source reload/calibration verified; CFAD target unopened", flush=True)


if __name__ == "__main__":
    main()
