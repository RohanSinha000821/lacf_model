"""Recover F2 source exports after its diagnosed failure; never access targets."""

import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

import torch

from audio_deepfake_detection.protocol import checkpoint_digest
from scripts.rawgat_st import evaluate_f1 as recovery, train_f2

ROOT = recovery.ROOT
CODE_FILES = (*recovery.CODE_FILES, "scripts/rawgat_st/recover_f2.py",
              "scripts/rawgat_st/RECOVERY_F2.md")


@contextmanager
def runtime_scope():
    """Reuse the verified F1 routines with F2 bindings in this process only."""
    previous = recovery.FOLD, recovery.ROOT, recovery.CODE_FILES, recovery.core.RUNTIME_FILES
    recovery.FOLD, recovery.ROOT, recovery.CODE_FILES = "f2", ROOT, CODE_FILES
    recovery.core.RUNTIME_FILES = train_f2.RUNTIME_FILES
    try:
        yield
    finally:
        recovery.FOLD, recovery.ROOT, recovery.CODE_FILES, recovery.core.RUNTIME_FILES = previous


def producer_alive(started):
    proc = Path(f"/proc/{started['pid']}/stat")
    if not proc.exists():
        return False
    if proc.read_text().split()[21] != started["proc_start_ticks"]:
        raise RuntimeError("Producer PID reused; stop without signalling any process")
    return True


def wait_for_fit(run, launch, guards, *, wait):
    started = recovery.read(run.parent/"launch/started.json")
    while True:
        recovery.check_runtime(guards)
        if (run/"training_complete.json").exists():
            raise ValueError("Original F2 completed successfully; recovery is unnecessary")
        alive = producer_alive(started)
        exit_path = run.parent/"launch/exit.json"
        if exit_path.exists():
            if alive:
                raise RuntimeError("Exit record exists while original producer is alive")
            return
        if not wait:
            raise RuntimeError("Original fitting has not exited; recovery cannot run")
        # A dead producer can briefly precede its pipeline's atomic exit record.
        logger_live = subprocess.run(["tmux", "has-session", "-t", "rawgat-st-f2"],
                                     capture_output=True).returncode == 0
        if not alive and not logger_live:
            raise RuntimeError("Producer disappeared without its exit record")
        recovery.core.write_json(launch/"progress.json", {"phase": "CPU-only wait for F2 producer exit",
            "original_pid": started["pid"], "original_alive": alive,
            "target_access": False, "at_unix": time.time()})
        time.sleep(30)


def prepare_fit(run, data_root):
    """Original failure, source-only selection, immutable artifacts and update counts."""
    prepared = recovery.prepare_fit(run, data_root)
    config, checkpoint = prepared["config"], prepared["checkpoint"]
    counts = config["source_identity"]
    steps = (sum(v["train"]["count"] for v in counts.values())+config["batch_size"]-1)//config["batch_size"]
    last = torch.load(Path(run)/"last.pt", map_location="cpu", weights_only=True)
    if (checkpoint["optimizer_updates"] != steps*checkpoint["epoch"]
            or last["optimizer_updates"] != steps*last["epoch"] or checkpoint["bad_epochs"] != 0):
        raise ValueError("Completed F2 optimizer history differs")
    # Do not invent wall time or peak memory lost at the original exporter failure.
    prepared["fit"]["summary_provenance"] = "reconstructed_from_verified_history_and_checkpoints"
    return prepared


def wait_resources(launch, guards):
    peer_path = ROOT/"outputs/rawgat_st/f3/launch/started.json"
    peer = recovery.read(peer_path) if peer_path.exists() else None
    while True:
        recovery.check_runtime(guards)
        used = {}
        for row in subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                                           "--format=csv,noheader,nounits"], text=True).splitlines():
            if row.strip():
                pid, memory = row.split(",")
                used[int(pid)] = float(memory)/1024
        live_peer = peer is not None and producer_alive(peer)
        unused = max(0., 15.5-used.get(peer["pid"], 0.)) if live_peer else 0.
        unknown = set(used)-({peer["pid"]} if live_peer else set())
        free = float(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free",
                    "--format=csv,noheader,nounits"], text=True).splitlines()[0])/1024
        ram = next(int(r.split()[1])/1024**2 for r in Path("/proc/meminfo").read_text().splitlines()
                   if r.startswith("MemAvailable:"))
        state = {"phase": "CPU-only source recovery resource gate", "free_gpu_gib": free,
            "required_free_gpu_gib": 10+unused, "unused_f3_peak_gib": unused,
            "unregistered_gpu_pids": sorted(unknown), "available_ram_gib": ram,
            "allocator_cap_gib": 4, "target_access": False, "at_unix": time.time()}
        recovery.core.write_json(launch/"progress.json", state)
        if free >= 10+unused and ram >= 12 and not unknown:
            recovery.save_new(launch/"resource_release.json", state)
            return
        print("WAIT " + json.dumps(state), flush=True)
        time.sleep(30)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-for-fit", action="store_true")
    parser.add_argument("--check", action="store_true", help="CPU proof only, after original fit exits")
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    args = parser.parse_args(argv)
    if args.num_workers < 0 or args.prefetch_factor < 1 or (args.check and args.wait_for_fit):
        parser.error("Invalid workers/prefetch or conflicting check/wait modes")
    run = ROOT/"outputs/rawgat_st/f2/1234"
    output = run.parent/"source_recovery/1234"
    launch = run.parent/"source_recovery/launch"
    if output.exists() or (launch/"queued.json").exists():
        raise FileExistsError("Prior source recovery attempt preserved; no retry/overwrite")
    torch.set_num_threads(2)
    with runtime_scope():
        original = run.parent/"launch"
        guards = recovery.read(original/"source_guards.json")
        guards.update({str((original/name).relative_to(ROOT)): checkpoint_digest(original/name)
                       for name in ("source_guards.json", "started.json")})
        guards[str((run/"config.json").relative_to(ROOT))] = checkpoint_digest(run/"config.json")
        guards.update({name: checkpoint_digest(ROOT/name) for name in CODE_FILES})
        if (launch/"run.sh").exists():
            guards[str((launch/"run.sh").relative_to(ROOT))] = checkpoint_digest(launch/"run.sh")
        recovery.check_runtime(guards)
        if args.check:
            wait_for_fit(run, launch, guards, wait=False)
            prepared = prepare_fit(run, recovery.read(run/"config.json")["data_root"])
            print("CPU fitting/export evidence verified; fresh ALL-source GPU proof still required")
            return
        launch.mkdir(parents=True, exist_ok=True)
        with (launch/"recovery.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            identity = {"pid": os.getpid(), "proc_start_ticks": Path(f"/proc/{os.getpid()}/stat").read_text().split()[21],
                        "fold": "f2", "seed": 1234, "target_access": False, "at_unix": time.time()}
            recovery.save_new(launch/"queued.json", identity)
            recovery.save_new(launch/"source_guards.json", guards)
            wait_for_fit(run, launch, guards, wait=args.wait_for_fit)
            prepared = prepare_fit(run, recovery.read(run/"config.json")["data_root"])
            guards.update(prepared["guards"])
            prepared["guards"] = guards
            recovery.save_new(launch/"fit_finished.json", prepared["fit"])
            recovery.save_new(launch/"artifact_guards.json", guards)
            wait_resources(launch, guards)
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA required; no fallback")
            torch.cuda.set_per_process_memory_fraction(4*1024**3/torch.cuda.get_device_properties(0).total_memory)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = True
            recovery.core.set_seed(1234)
            recovery.save_new(launch/"started.json", dict(identity, at_unix=time.time()))
            model = recovery.RawGATST().cuda().eval()
            model.load_state_dict(prepared["checkpoint"]["model_state_dict"], strict=True)
            args.data_root = Path(prepared["config"]["data_root"])
            bounded = recovery.bounded_parity(model, prepared["records"], prepared["sources"], "cuda")
            recovery.save_new(launch/"bounded_source_parity.json", {"indices": bounded,
                "checkpoint_sha256": prepared["digest"], "target_access": False})
            recovery.core.write_json(launch/"progress.json", {"phase": "fresh ALL-source reload and export verification",
                "total": sum(map(len, prepared["records"].values())), "target_access": False, "at_unix": time.time()})
            actual, calibration = recovery.recover_sources(prepared, output, model, args, "cuda", bounded)
            recovery.verify_recovery(prepared, output, actual, calibration, args.data_root)
            recovery.check_runtime(guards)
            recovery.save_new(launch/"complete.json", {"recovery_completion_sha256": checkpoint_digest(output/"recovery_complete.json"),
                              "target_access": False, "at_unix": time.time()})
            recovery.core.write_json(launch/"progress.json", {"phase": "verified source recovery complete",
                                     "target_access": False, "at_unix": time.time()})
            print("F2 SOURCE RECOVERY VERIFIED; no training or target evaluation launched", flush=True)


if __name__ == "__main__":
    main()
