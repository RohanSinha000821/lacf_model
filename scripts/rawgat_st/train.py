"""Fresh RawGAT-ST-mul F1; source-only selection and full source reload gates."""

import argparse
import fcntl
import gc
import io
import json
import math
from pathlib import Path
import subprocess
import time

import numpy as np
import torch
from torch.utils.data import Subset

from audio_deepfake_detection.metrics import calibrate_source_scores, read_score_csv, write_score_csv
from audio_deepfake_detection.protocol import canonical_score_labels, checkpoint_digest, utterance_id
from audio_deepfake_detection.sota.aasist import make_train_loader, make_eval_loader
from audio_deepfake_detection.sota.rawgat_st import MODEL_CONFIG, PARAMETER_COUNT, UPSTREAM_COMMIT, RawGATST, RawGATDataset
from scripts.sam_aasist.train import save_checkpoint, score_sources, source_identity, source_metrics, source_records
from scripts.ssl_gating.training import set_seed, write_json

ROOT = Path(__file__).resolve().parents[2]
FAMILY = "rawgat_st"
BATCH_SIZE, MAX_EPOCHS, PATIENCE = 10, 300, 5
LEARNING_RATE, WEIGHT_DECAY = 1e-4, 1e-4
FORMAT = "rawgat_st_source_v1"
RUNTIME_FILES = (
    "scripts/rawgat_st/train.py", "scripts/rawgat_st/README.md",
    "src/audio_deepfake_detection/sota/rawgat_st.py", "src/audio_deepfake_detection/sota/rawgat_st_arch.py",
    "src/audio_deepfake_detection/sota/RAWGAT_ST_LICENSE",
    "src/audio_deepfake_detection/sota/frozen_training.py", "src/audio_deepfake_detection/sota/frozen_frontend.py",
    "src/audio_deepfake_detection/sota/aasist.py", "src/audio_deepfake_detection/sota/aasist_arch.py",
    "scripts/sam_aasist/train.py", "scripts/aasist/train.py", "scripts/ssl_gating/training.py",
    "src/audio_deepfake_detection/data.py", "src/audio_deepfake_detection/protocol.py",
    "src/audio_deepfake_detection/metrics.py",
)


def source_guards():
    return {p: checkpoint_digest(ROOT/p) for p in RUNTIME_FILES}


def check_guards(config):
    if source_guards() != config["source_sha256"]:
        raise RuntimeError("Guarded runtime changed; stop without retry")


def make_optimizer(model):
    return torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)


def update(model, waves, labels, optimizer):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    logits = model(waves)
    loss = torch.nn.functional.cross_entropy(logits, labels, weight=logits.new_tensor([.9, .1]))
    if not torch.isfinite(loss):
        raise RuntimeError("Nonfinite source loss; update refused")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
    optimizer.step()
    return loss.detach()


def loaders(records, args):
    train = make_train_loader([RawGATDataset(parts["train"]) for parts in records.values()],
        batch_size=BATCH_SIZE, seed=args.seed, num_workers=args.num_workers, prefetch_factor=args.prefetch_factor)
    dev = {d: make_eval_loader(RawGATDataset(parts["dev"]), num_workers=args.eval_workers,
        prefetch_factor=args.prefetch_factor) for d, parts in records.items()}
    return train, dev


def preflight(model, train, dev, device, *, factory=RawGATST):
    waves, y = next(iter(train))
    if len(y) != BATCH_SIZE or waves.shape[1] != 64600:
        raise ValueError("Actual batch10/native64600 source update required")
    loss = update(model, waves.to(device), y.to(device), make_optimizer(model))
    unused = [n for n, p in model.named_parameters() if p.grad is None]
    bounded = {d: make_eval_loader(Subset(loader.dataset, sorted({0, len(loader.dataset)//2,
               len(loader.dataset)-1})), num_workers=0) for d, loader in dev.items()}
    expected = score_sources(model, bounded, device)
    buffer = io.BytesIO()
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, buffer)
    buffer.seek(0)
    fresh = factory().to(device)
    fresh.load_state_dict(torch.load(buffer, weights_only=True, map_location="cpu"), strict=True)
    actual = score_sources(fresh, bounded, device)
    if any(not np.array_equal(actual[d][1], expected[d][1]) for d in actual):
        raise RuntimeError("Discarded actual-source serialized reload differs")
    return {"finite_update_loss": loss.item(), "full_training_batch_size": len(y),
            "first_middle_tail_source_reload_bit_exact": True, "probe_weights_discarded": True,
            "parameters_receiving_gradient": sum(p.numel() for p in model.parameters() if p.grad is not None),
            "registered_parameters_without_gradient": unused, "target_access": False}


def fit(model, train, dev, device, run, config, *, max_epochs=MAX_EPOCHS, patience=PATIENCE):
    optimizer = make_optimizer(model)
    best, best_epoch, stale, updates = math.inf, 0, 0, 0
    started = last_snapshot = time.monotonic()
    for epoch in range(1, max_epochs+1):
        check_guards(config)
        summed, seen = torch.zeros((), device=device, dtype=torch.float64), 0
        tick = last_log = time.monotonic()
        for step, (waves, y) in enumerate(train, 1):
            loss = update(model, waves.to(device, non_blocking=True), y.to(device, non_blocking=True), optimizer)
            summed += loss.double()*len(y)
            seen += len(y)
            updates += 1
            now = time.monotonic()
            if now-last_log >= 30 or step == len(train):
                check_guards(config)
                print(f"epoch={epoch} step={step}/{len(train)} loss={(summed/seen).item():.6f} "
                      f"audio/s={seen/(now-tick):.2f} ETAmin={(len(train)-step)*(now-tick)/step/60:.1f}", flush=True)
                last_log = now
            if now-last_snapshot >= 900:
                save_checkpoint(run/"snapshot.pt", {"format": FORMAT, "config": config, "epoch": epoch,
                    "step": step, "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                    "kind": "intermediate_snapshot_not_completion", "training_resume_supported": False})
                last_snapshot = now
        if not seen:
            raise ValueError("Empty source training epoch")
        train_seconds = time.monotonic()-tick
        tick = time.monotonic()
        scored = score_sources(model, dev, device)
        metrics = source_metrics(scored)
        if not math.isfinite(metrics["macro_eer"]):
            raise RuntimeError("Nonfinite source macro EER")
        improved = metrics["macro_eer"] < best
        if improved:
            best, best_epoch, stale = metrics["macro_eer"], epoch, 0
        else:
            stale += 1
        payload = {"format": FORMAT, "config": config, "fold": config["fold"], "seed": config["seed"],
            "epoch": epoch, "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
            "source_dev": metrics, "source_dev_scores": {d: torch.from_numpy(s.copy()) for d, (_,s) in scored.items()},
            "optimizer_updates": updates, "bad_epochs": stale}
        for n in (("best.pt", "last.pt") if improved else ("last.pt",)):
            save_checkpoint(run/n, payload)
        with (run/"history.jsonl").open("a") as f:
            f.write(json.dumps({"epoch": epoch, "source_dev": metrics, "best_epoch": best_epoch,
                "bad_epochs": stale, "train_loss": (summed/seen).item(), "train_seconds": train_seconds,
                "dev_seconds": time.monotonic()-tick})+"\n")
        print(f"EPOCH {epoch} source_macro_EER={metrics['macro_eer']:.8f} best={best_epoch} "
              f"patience={stale}/{patience}", flush=True)
        if stale >= patience:
            break
    return {"fold": config["fold"], "seed": config["seed"], "best_epoch": best_epoch, "final_epoch": epoch,
            "best_macro_source_dev_eer": best, "early_stopped": stale >= patience,
            "optimizer_updates": updates, "wall_seconds": time.monotonic()-started, "target_access": False}


def finalize(model, dev, device, run, config, records, completion):
    check_guards(config)
    if json.loads((run/"config.json").read_text()) != config:
        raise RuntimeError("Saved configuration changed")
    cp = torch.load(run/"best.pt", weights_only=True, map_location="cpu")
    if (cp["format"] != FORMAT or cp["config"] != config or cp["fold"] != config["fold"]
            or cp["seed"] != config["seed"] or cp["epoch"] != completion["best_epoch"]
            or cp["source_dev"]["macro_eer"] != completion["best_macro_source_dev_eer"]):
        raise ValueError("Foreign selected source checkpoint")
    current = source_records(config["fold"], Path(config["data_root"]))
    if source_identity(current, config["data_root"]) != config["source_identity"]:
        raise ValueError("Canonical source identity changed")
    model.load_state_dict(cp["model_state_dict"], strict=True)
    scored = score_sources(model, dev, device)
    if source_metrics(scored) != cp["source_dev"] or any(
            not np.array_equal(s, cp["source_dev_scores"][d].numpy()) for d, (_,s) in scored.items()):
        raise RuntimeError("ALL selected-source reload scores differ; no completion")
    hashes, exported = {}, {}
    for d, (labels, scores) in scored.items():
        rows = records[d]["dev"]
        if not np.array_equal(labels, [y for _,y in rows]):
            raise ValueError("Canonical source labels/order differ")
        path = run/f"source_dev_{d}.csv"
        write_score_csv(path, ((utterance_id(p,d,config["data_root"]),d,y,float(s)) for (p,y),s in zip(rows,scores)))
        exported[d] = read_score_csv(path,d,expected_labels=canonical_score_labels(d,"dev",config["data_root"],records=rows))
        if not np.array_equal(exported[d][0], labels) or not np.array_equal(exported[d][1], scores):
            raise RuntimeError("Source CSV round trip differs")
        hashes[path.name] = checkpoint_digest(path)
    calibration = calibrate_source_scores(scored)
    if calibrate_source_scores(exported) != calibration:
        raise RuntimeError("Exported source calibration differs")
    digest = checkpoint_digest(run/"best.pt")
    write_json(run/"source_calibration.json", calibration)
    write_json(run/"source_validation.json", {"selected_checkpoint_sha256": digest,
        "all_source_scores_reloaded_bit_exact": True, "exact_exported_calibration": True,
        "canonical_source_identity": config["source_identity"], "source_csv_sha256": hashes, "target_access": False})
    write_json(run/"score_manifest.json", {"model": FAMILY, "fold": config["fold"], "seed": config["seed"],
        "checkpoint_sha256": digest, "score_sha256": hashes,
        "source_validation_sha256": checkpoint_digest(run/"source_validation.json"), "target_access": False})
    check_guards(config)
    completion.update(best_checkpoint_sha256=digest, source_scores_sha256=hashes,
                      selected_checkpoint_reloaded_and_source_verified=True)
    for n in ("config", "source_validation", "source_calibration", "score_manifest"):
        completion[n+"_sha256"] = checkpoint_digest(run/(n+".json"))
    write_json(run/"training_complete.json", completion)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", choices=["f1"], required=True)
    parser.add_argument("--seed", type=int, choices=[1234], default=1234)
    parser.add_argument("--data-root", type=Path, default=Path("/mnt/drive/audio-deepfake-cache"))
    parser.add_argument("--num-workers", type=int, default=16)
    parser.add_argument("--eval-workers", type=int, default=8)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--gpu-memory-budget-gib", type=float, default=28)
    args = parser.parse_args(argv)
    if (min(args.num_workers,args.eval_workers) < 0 or min(args.prefetch_factor,args.cpu_threads) < 1
            or not math.isfinite(args.gpu_memory_budget_gib) or args.gpu_memory_budget_gib <= 0):
        parser.error("Invalid workers, prefetch, threads or memory budget")
    run = ROOT/"outputs"/FAMILY/args.fold/str(args.seed)
    if run.exists():
        raise FileExistsError("Existing attempt preserved; no resume/overwrite")
    torch.set_num_threads(args.cpu_threads)
    # CPU source membership/readiness precedes all CUDA allocation.
    records = source_records(args.fold,args.data_root)
    for parts in records.values():
        for rows in parts.values():
            if not all(Path(p).is_file() for p,_ in rows):
                raise FileNotFoundError("Missing canonical source audio")
            for i in sorted({0,len(rows)//2,len(rows)-1}):
                wave,_ = RawGATDataset([rows[i]])[0]
                if wave.shape != (64600,) or not torch.isfinite(wave).all():
                    raise RuntimeError("Native source decode failed")
    free = float(subprocess.check_output(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True).splitlines()[0])/1024
    if free < args.gpu_memory_budget_gib+2:
        raise RuntimeError("Insufficient live GPU headroom; stop without retry")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required; no fallback")
    torch.cuda.set_per_process_memory_fraction(args.gpu_memory_budget_gib*1024**3/torch.cuda.get_device_properties(0).total_memory)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=True
    set_seed(args.seed)
    run.parent.mkdir(parents=True,exist_ok=True)
    with (run.parent/".training.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run.mkdir(exist_ok=False)
        config={**vars(args),"data_root":str(args.data_root),"run_name":FAMILY,"model_config":MODEL_CONFIG,
            "upstream_commit":UPSTREAM_COMMIT,"parameter_count":PARAMETER_COUNT,"precision":"float32",
            "sources":list(records),"source_identity":source_identity(records,args.data_root),"source_sha256":source_guards(),
            "target":"speechfake","target_access":False,"batch_size":BATCH_SIZE,"gradient_accumulation_steps":1,
            "eval_batch_size":1,"pin_memory":True,"persistent_workers":True,"learning_rate":LEARNING_RATE,
            "weight_decay":WEIGHT_DECAY,"optimizer":"Adam","amsgrad":False,"scheduler":"constant",
            "maximum_epochs":MAX_EPOCHS,"patience":PATIENCE,"class_weights":[.9,.1],"frequency_masking":True,
            "input_policy":"16kHz_first64600_repeat_short_no_normalization_both_train_dev",
            "selection":"strict_equal_domain_macro_source_dev_eer_ties_earlier",
            "sampler":"equal_domain_natural_classes_replacement_N_draws","training_resume":False,
            "initialization":"fresh random complete released two-encoder model; no task checkpoint",
            "torch":str(torch.__version__),"gpu":torch.cuda.get_device_name(),"cuda":torch.version.cuda,
            "cuda_matmul_tf32":False,"cudnn_tf32":True,"cudnn_deterministic":True,"cudnn_benchmark":False}
        config=json.loads(json.dumps(config));write_json(run/"config.json",config)
        model=RawGATST().cuda();train,dev=loaders(records,args)
        torch.cuda.reset_peak_memory_stats()
        try:
            start=time.monotonic();proof=preflight(model,train,dev,"cuda");torch.cuda.synchronize()
            proof.update(wall_seconds=time.monotonic()-start,peak_reserved_gib=torch.cuda.max_memory_reserved()/1024**3,
                         peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3,
                         config_sha256=checkpoint_digest(run/"config.json"))
            write_json(run/"source_preflight.json",proof)
            print("SOURCE GPU PREFLIGHT PASSED: "+json.dumps(proof),flush=True)
        except Exception as exc:
            write_json(run/"source_preflight_failed.json",{"error_type":type(exc).__name__,"error":str(exc),"automatic_retry":False})
            raise
        del model,train,dev;gc.collect();torch.cuda.empty_cache()
        check_guards(config);set_seed(args.seed)
        model=RawGATST().cuda();train,dev=loaders(records,args)
        torch.cuda.reset_peak_memory_stats()
        completion=fit(model,train,dev,"cuda",run,config)
        completion.update(peak_cuda_memory_allocated_bytes=torch.cuda.max_memory_allocated(),
                          peak_cuda_memory_reserved_bytes=torch.cuda.max_memory_reserved())
        del model;gc.collect();torch.cuda.empty_cache()
        finalize(RawGATST().cuda(),dev,"cuda",run,config,records,completion)
        print("COMPLETE: ALL source reload/calibration verified; target unopened",flush=True)


if __name__ == "__main__":
    main()
