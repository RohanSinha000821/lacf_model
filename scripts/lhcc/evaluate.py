"""Native first-64600/repeat-short LHCC evaluation with immutable, completed-source verification.

Training exports remain unchanged; evaluation artifacts live in a separate
evaluations/<fold>/<seed> directory. No feature cache or automatic recovery.
"""

import argparse
from dataclasses import asdict
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch
from torch import nn

from audio_deepfake_detection.metrics import (
    calibrate_source_scores, evaluate_transfer, read_score_csv, write_score_csv,
)
from audio_deepfake_detection.protocol import (
    FOLDS, canonical_score_labels, checkpoint_digest, read_dataset,
    save_score_manifest, verify_completed_run,
)
from audio_deepfake_detection.sota.aasist import make_eval_loader
from audio_deepfake_detection.sota.frozen_frontend import FrozenSpeechEncoder, pretrained_identity
from audio_deepfake_detection.sota.frozen_training import (
    ROOT, RECIPES, DetectorAudioDataset, check_guards,
)
from audio_deepfake_detection.sota.lhcc import LHCCConfig, LHCCDetector
from scripts.aasist.evaluate import score_rows
from scripts.aasist.train import write_json
from scripts.sam_aasist.train import source_identity, source_metrics

FAMILY = "lhcc_frozen_v1"


def read(path):
    return json.loads(Path(path).read_text())


def verify_checkpoint(checkpoint, completion, config, fold, seed):
    expected = {
        **RECIPES["lhcc"], "method": "lhcc", "run_name": FAMILY,
        "fold": fold, "seed": seed, "sources": list(FOLDS[fold]["sources"]),
        "target": FOLDS[fold]["target"], "target_access": False,
        "detector_config": asdict(LHCCConfig()), "precision": "float32",
        "encoder_frozen": True, "encoder_execution": "eval_no_grad_FP32_no_waveform_normalization",
        "encoder_attention": "sdpa", "trainable_parameters": 40631827,
        "eval_batch_size": 1, "cuda_matmul_tf32": False, "cudnn_tf32": True,
        "sampler": "equal_domain_natural_classes_replacement_N_draws",
        "selection": "strict_equal_domain_macro_source_dev_eer_ties_earlier",
        "rawboost": False, "specaugment": False, "mixup": False,
    }
    if checkpoint.get("config") != config:
        raise ValueError("Selected checkpoint and saved configuration differ")
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError("LHCC configuration mismatch: " + key)
    if (checkpoint.get("format") != "frozen_encoder_detector_only_v1"
            or checkpoint.get("fold") != fold or checkpoint.get("seed") != seed
            or checkpoint.get("epoch") != completion["best_epoch"]
            or checkpoint["source_dev"]["macro_eer"] != completion["best_macro_source_dev_eer"]
            or completion.get("selected_checkpoint_reloaded_and_source_verified") is not True
            or completion.get("target_access") is not False):
        raise ValueError("Invalid selected epoch or completed full source verification")
    check_guards(config)


def verified_sources(run, config, checkpoint, completion, data_root):
    """Canonical full-source exports are reused only after exact identity checks."""
    expected_files = {
        "config.json": "config_sha256", "source_calibration.json": "source_calibration_sha256",
        "source_validation.json": "source_validation_sha256", "score_manifest.json": "score_manifest_sha256",
    }
    for filename, key in expected_files.items():
        if checkpoint_digest(run / filename) != completion[key]:
            raise ValueError("Completed artifact changed: " + filename)
    validation, manifest = read(run / "source_validation.json"), read(run / "score_manifest.json")
    digest = completion["best_checkpoint_sha256"]
    if (validation.get("selected_checkpoint_sha256") != digest
            or validation.get("all_source_scores_reloaded_bit_exact") is not True
            or validation.get("exact_exported_calibration") is not True
            or validation.get("canonical_source_identity") != config["source_identity"]
            or validation.get("target_access") is not False
            or manifest.get("checkpoint_sha256") != digest
            or manifest.get("fold") != config["fold"] or manifest.get("seed") != config["seed"]
            or manifest.get("model") != FAMILY or manifest.get("target_access") is not False
            or manifest.get("source_validation_sha256") != completion["source_validation_sha256"]):
        raise ValueError("Completed source verification or manifest identity differs")
    hashes = completion["source_scores_sha256"]
    if (set(hashes) != {f"source_dev_{d}.csv" for d in config["sources"]}
            or validation["source_csv_sha256"] != hashes or manifest["score_sha256"] != hashes):
        raise ValueError("Completed source export membership differs")
    sources, records = {}, {}
    for domain in config["sources"]:
        path = run / f"source_dev_{domain}.csv"
        if checkpoint_digest(path) != hashes[path.name]:
            raise ValueError("Completed source CSV changed: " + domain)
        rows = read_dataset(domain, "dev", data_root)
        identity = source_identity({domain: {"dev": rows}}, data_root)[domain]["dev"]
        if identity != config["source_identity"][domain]["dev"]:
            raise ValueError("Canonical source identity changed: " + domain)
        read_score_csv(path, domain, expected_labels=canonical_score_labels(domain, "dev", data_root, records=rows))
        # Keep original record order: reduction order is part of calibration.
        labels, scores = read_score_csv(path, domain)
        if (not np.array_equal(labels, [y for _, y in rows])
                or not np.array_equal(scores, checkpoint["source_dev_scores"][domain].numpy())):
            raise ValueError("Export differs from selected checkpoint source scores: " + domain)
        sources[domain], records[domain] = (labels, scores), rows
    calibration = calibrate_source_scores(sources)
    if (calibration != read(run / "source_calibration.json")
            or source_metrics(sources) != checkpoint["source_dev"]
            or calibration["source_dev"]["macro_eer"] != completion["best_macro_source_dev_eer"]):
        raise ValueError("Source calibration does not reproduce exactly")
    return sources, records


def prepare_sources(args):
    run = ROOT / "outputs" / FAMILY / args.fold / str(args.seed)
    completion, digest = verify_completed_run(run, args.fold, args.seed)
    producer = run.parent / "launch"
    if (not read(producer / "exit.json").get("verified_complete")
            or read(producer / "exit.json").get("trainer_exit") != 0
            or read(producer / "exit.json").get("logger_exit") != 0
            or read(producer / "complete.json").get("completion_sha256") != checkpoint_digest(run / "training_complete.json")
            or digest != completion["best_checkpoint_sha256"]):
        raise ValueError("Training producer or selected checkpoint did not verify")
    for path, expected in read(producer / "source_guards.json").items():
        if checkpoint_digest(ROOT / path) != expected:
            raise ValueError("Training producer source changed: " + path)
    config = read(run / "config.json")
    checkpoint = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
    verify_checkpoint(checkpoint, completion, config, args.fold, args.seed)
    if pretrained_identity("lhcc") != config["pretrained"]:
        raise ValueError("Official frozen pretrained files differ")
    sources, records = verified_sources(run, config, checkpoint, completion, args.data_root)
    return run, completion, digest, config, checkpoint, sources, records


class Scorer(nn.Module):
    def __init__(self, encoder, detector):
        super().__init__()
        self.encoder, self.detector = encoder, detector

    def forward(self, waves):
        return self.detector(self.encoder(waves).float())

    @staticmethod
    def spoof_score(logits):
        return LHCCDetector.spoof_score(logits)


@torch.no_grad()
def source_parity(model, records, sources, device):
    model.eval()
    proof = {}
    for domain, rows in records.items():
        indices = sorted({0, len(rows) // 2, len(rows) - 1})
        for i in indices:
            waveform, label = DetectorAudioDataset([rows[i]], "lhcc", training=False)[0]
            batch = waveform.unsqueeze(0).to(device)
            score = model.spoof_score(model(batch)).float().cpu().item()
            # The shared target iterator uses inference_mode; verify that mode
            # too, against the original no_grad training-source export.
            with torch.inference_mode():
                inference_score = model.spoof_score(model(batch)).float().cpu().item()
            if (score != sources[domain][1][i] or inference_score != score
                    or label != sources[domain][0][i]):
                raise ValueError(f"Fresh source score differs: {domain}/{i}")
        proof[domain] = indices
    if any(p.requires_grad or p.grad is not None for p in model.encoder.parameters()) or model.encoder.training:
        raise ValueError("Frozen encoder invariant differs")
    return proof


def runtime_guards(run, config):
    paths = [*config["source_sha256"], "scripts/lhcc/evaluate.py", "scripts/aasist/evaluate.py"]
    paths += [str(p.relative_to(ROOT)) for p in run.iterdir() if p.is_file() and
              p.name in {"best.pt", "config.json", "training_complete.json", "score_manifest.json",
                         "source_validation.json", "source_calibration.json", *[f"source_dev_{d}.csv" for d in config["sources"]]}]
    return {name: checkpoint_digest(ROOT / name) for name in paths}


def check_runtime(guards):
    for name, expected in guards.items():
        if checkpoint_digest(ROOT / name) != expected:
            raise RuntimeError("Evaluation runtime/artifact changed: " + name)


def wait_resources(launch):
    """CPU-only gate reserving the parallel F2 trainer's unused 16GiB allowance."""
    peer_path = ROOT / "outputs/lhcc_frozen_v1/f2/launch/queued.json"
    while True:
        actual = {}
        for line in subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                                             "--format=csv,noheader,nounits"], text=True).splitlines():
            pid, used = line.split(",")
            actual[int(pid)] = float(used) / 1024
        unused = 16.
        if peer_path.exists():
            peer = read(peer_path)
            proc = Path(f"/proc/{peer['pid']}/stat")
            alive = proc.exists() and proc.read_text().split()[21] == peer["proc_start_ticks"]
            unused = max(0., 16. - actual.get(peer["pid"], 0.)) if alive else 0.
        free = float(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free",
            "--format=csv,noheader,nounits"], text=True).splitlines()[0]) / 1024
        ram = next(int(l.split()[1]) for l in Path("/proc/meminfo").read_text().splitlines()
                   if l.startswith("MemAvailable:")) / 1024**2
        record = {"phase": "waiting for resources", "free_gpu_gib": free,
                  "required_free_gpu_gib": 6 + unused + 4, "available_ram_gib": ram,
                  "unused_lhcc_training_reserve_gib": unused, "shared_reserve_gib": 4,
                  "allocator_cap_gib": 4, "target_access": False, "at_unix": time.time()}
        write_json(launch / "progress.json", record)
        if free >= record["required_free_gpu_gib"] and ram >= 12:
            write_json(launch / "resource_release.json", record)
            return
        print("WAIT " + json.dumps(record), flush=True)
        time.sleep(30)


def evaluate(args, prepared, output, launch, device):
    if output.exists():
        raise FileExistsError("Preserving prior evaluation attempt: " + str(output))
    run, completion, digest, config, checkpoint, sources, records = prepared
    guards = runtime_guards(run, config)
    encoder = FrozenSpeechEncoder("lhcc").to(device).eval()
    detector = LHCCDetector(LHCCConfig(**config["detector_config"])).to(device).eval()
    detector.load_state_dict(checkpoint["detector_state_dict"], strict=True)
    model = Scorer(encoder, detector).eval()
    parity = source_parity(model, records, sources, device)
    check_runtime(guards)
    if pretrained_identity("lhcc") != config["pretrained"]:
        raise ValueError("Official pretrained files changed before target")
    output.mkdir(parents=True, exist_ok=False)
    validation = {"status": "passed", "checkpoint_sha256": digest,
                  "training_source_validation_sha256": completion["source_validation_sha256"],
                  "full_source_reload_exports_reused": True, "canonical_source_membership_verified": True,
                  "exact_source_calibration_reproduced": True, "fresh_source_bit_exact_indices": parity,
                  "source_sha256": guards, "target_access": False}
    write_json(output / "source_validation.json", validation)
    fold = FOLDS[args.fold]
    manifest = {"model": FAMILY, "fold": args.fold, "seed": args.seed, "checkpoint_sha256": digest,
                "training_completion_sha256": checkpoint_digest(run / "training_complete.json"),
                "configuration_sha256": completion["config_sha256"],
                "source_run": str(run.relative_to(ROOT)), "source_score_sha256": completion["source_scores_sha256"],
                "source_validation_sha256": checkpoint_digest(output / "source_validation.json"),
                "splits": {"target_scores.csv": {"dataset": fold["target"], "split": fold["target_split"]}},
                "score_sha256": {}}
    save_score_manifest(output, manifest)
    print("LHCC exact source calibration and fresh source parity PASSED; opening target", flush=True)
    rows = read_dataset(fold["target"], fold["target_split"], args.data_root)
    expected = canonical_score_labels(fold["target"], fold["target_split"], args.data_root, records=rows)
    loader = make_eval_loader(DetectorAudioDataset(rows, "lhcc", training=False),
                              num_workers=args.num_workers, prefetch_factor=args.prefetch_factor)
    write_json(launch / "progress.json", {"phase": "target scoring", "target_access": True,
                                          "fold": args.fold, "target_recordings": len(rows), "at_unix": time.time()})

    def checked_rows():
        last = time.monotonic()
        for n, row in enumerate(score_rows(model, loader, rows, fold["target"], args.data_root, device), 1):
            if time.monotonic() - last >= 30:
                check_runtime(guards)
                write_json(launch / "progress.json", {"phase": "target scoring", "scored": n,
                    "total": len(rows), "target_access": True, "at_unix": time.time()})
                last = time.monotonic()
            yield row

    path = output / "target_scores.csv"
    write_score_csv(path, checked_rows())
    labels, scores = read_score_csv(path, fold["target"], expected_labels=expected)
    manifest["score_sha256"][path.name] = checkpoint_digest(path)
    save_score_manifest(output, manifest)
    check_runtime(guards)
    write_json(launch / "progress.json", {"phase": "metrics and 1000 conditional bootstrap intervals",
                                          "target_access": True, "at_unix": time.time()})
    report = evaluate_transfer(sources, labels, scores, bootstrap_resamples=args.bootstrap_resamples, bootstrap_seed=2026)
    if pretrained_identity("lhcc") != config["pretrained"]:
        raise ValueError("Official pretrained files changed")
    check_runtime(guards)
    report.update(model=FAMILY, fold=args.fold, seed=args.seed, sources=config["sources"],
                  target_domain=fold["target"], target_split=fold["target_split"],
                  checkpoint_sha256=digest, checkpoint_epoch=completion["best_epoch"],
                  score_sha256=manifest["score_sha256"], source_score_sha256=completion["source_scores_sha256"],
                  source_run=manifest["source_run"], source_sha256=guards,
                  source_validation_sha256=checkpoint_digest(output / "source_validation.json"),
                  training_completion_sha256=manifest["training_completion_sha256"],
                  precision="float32", input_policy="16kHz_first64600_repeat_short_no_normalization",
                  pretrained=config["pretrained"], adaptation=config["adaptation"],
                  eval_batch_size=1, num_workers=args.num_workers, prefetch_factor=args.prefetch_factor,
                  pin_memory=True, cpu_threads=args.cpu_threads, feature_caches_saved=False,
                  cuda_matmul_tf32=False, cudnn_tf32=True, cudnn_deterministic=True, cudnn_benchmark=False,
                  comparison_wide_freeze_confirmed_by_operator=False,
                  peak_cuda_memory_allocated_bytes=torch.cuda.max_memory_allocated() if device.type == "cuda" else None,
                  peak_cuda_memory_reserved_bytes=torch.cuda.max_memory_reserved() if device.type == "cuda" else None)
    write_json(output / "metrics.json", report)
    write_json(output / "evaluation_complete.json", {"model": FAMILY, "fold": args.fold, "seed": args.seed,
        "checkpoint_sha256": digest, "metrics_sha256": checkpoint_digest(output / "metrics.json"),
        "score_manifest_sha256": checkpoint_digest(output / "score_manifest.json"),
        "source_validation_sha256": report["source_validation_sha256"],
        "training_completion_sha256": manifest["training_completion_sha256"],
        "target_scores_sha256": manifest["score_sha256"][path.name], "target_recordings": len(labels)})
    print(f"COMPLETE LHCC {args.fold}: EER={report['target']['eer']*100:.4f}%", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", choices=["f1"], required=True)
    parser.add_argument("--seed", type=int, choices=[1234], default=1234)
    parser.add_argument("--data-root", type=Path, default=Path("/mnt/drive/audio-deepfake-cache"))
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--bootstrap-resamples", type=int, default=1000)
    parser.add_argument("--verify-only", action="store_true", help="CPU source verification only; no target or CUDA")
    args = parser.parse_args(argv)
    if args.num_workers < 0 or min(args.prefetch_factor, args.cpu_threads, args.bootstrap_resamples) < 1:
        parser.error("Invalid workers, prefetch, threads or bootstrap count")
    torch.set_num_threads(args.cpu_threads)
    family = ROOT / "outputs" / FAMILY / "evaluations"
    output, launch = family / args.fold / str(args.seed), family / args.fold / "launch"
    if output.exists():
        raise FileExistsError("Preserving prior evaluation attempt: " + str(output))
    prepared = prepare_sources(args)
    if args.verify_only:
        print("CPU COMPLETED SOURCE CHECKS PASSED; real GPU parity pending; target unopened", flush=True)
        return
    preparation_guards = runtime_guards(prepared[0], prepared[3])
    launch.mkdir(parents=True, exist_ok=True)
    with (launch / "evaluation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (launch / "started.json").exists():
            raise FileExistsError("Preserving prior evaluation launch; no automatic retry")
        write_json(launch / "started.json", {"pid": os.getpid(), "at_unix": time.time(),
                   "fold": args.fold, "seed": args.seed, "target_access": False})
        wait_resources(launch)
        check_runtime(preparation_guards)
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA required; no fallback")
        torch.cuda.set_per_process_memory_fraction(4 * 1024**3 / torch.cuda.get_device_properties(0).total_memory)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.cuda.manual_seed_all(args.seed)
        evaluate(args, prepared, output, launch, torch.device("cuda"))


if __name__ == "__main__":
    main()
