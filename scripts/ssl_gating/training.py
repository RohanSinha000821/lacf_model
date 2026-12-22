"""Shared source-only training helpers for last-block SSL feature gating."""
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
from audio_deepfake_detection.metrics import compute_eer,compute_auroc
from audio_deepfake_detection.sota.ssl_gating_last import detection_losses,spoof_scores

LEARNING_RATE=3e-6
WEIGHT_DECAY=1e-4
MAX_EPOCHS=10
PATIENCE=3

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False



def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def save_checkpoint(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    if temporary.exists():
        raise FileExistsError(f"Preserving interrupted checkpoint: {temporary}")
    torch.save(value, temporary)
    temporary.replace(path)



@torch.inference_mode()
def score_sources(model, loaders):
    model.eval()
    result = {}
    for domain, loader in loaders.items():
        scores = torch.empty(len(loader.dataset), device="cuda", dtype=torch.float32)
        labels = torch.empty(len(loader.dataset), dtype=torch.long)
        tick = time.monotonic()
        for i, (waves, y) in enumerate(loader):
            scores[i] = spoof_scores(model, waves.cuda(non_blocking=True))[0]
            labels[i] = y[0]
            if (i + 1) % 5000 == 0:
                print(f"dev {domain}: {i+1}/{len(scores)}; {(i+1)/(time.monotonic()-tick):.2f} audio/s", flush=True)
        scores = scores.cpu()
        if i+1 != len(loader.dataset) or not torch.isfinite(scores).all():
            raise RuntimeError("Incomplete/nonfinite full-recording source scores")
        result[domain] = (labels.numpy(), scores.numpy())
    return result



def source_metrics(scored):
    by_domain = {d: {"eer": compute_eer(y, s), "auroc": compute_auroc(y, s)} for d, (y, s) in scored.items()}
    return {"by_domain": by_domain,
            "macro_eer": sum(v["eer"] for v in by_domain.values()) / len(by_domain),
            "macro_auroc": sum(v["auroc"] for v in by_domain.values()) / len(by_domain)}



def train_epoch(model, loader, optimizer, epoch, snapshot, checkpoint_seconds):
    model.train()
    total = torch.zeros(3, device="cuda", dtype=torch.float64)
    seen = 0
    started = last_log = last_snapshot = time.monotonic()
    for step, (waves, labels) in enumerate(loader, 1):
        optimizer.zero_grad(set_to_none=True)
        loss, ce, cka = detection_losses(model, waves.cuda(non_blocking=True), labels.cuda(non_blocking=True))
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite BF16/FP32 loss; no fallback or retry")
        loss.backward()
        optimizer.step()
        seen += len(labels)
        total += torch.stack((loss.detach(), ce.detach(), cka.detach())).double() * len(labels)
        now = time.monotonic()
        if now-last_log >= 30 or step == len(loader):
            values = (total/seen).tolist()
            print(f"epoch={epoch} step={step}/{len(loader)} recordings={seen}/{len(loader.dataset)} "
                  f"loss={values[0]:.6f} ce={values[1]:.6f} cka={values[2]:.6f} "
                  f"audio/s={seen/(now-started):.2f} ETAmin={(len(loader.dataset)-seen)/max(seen,1)*(now-started)/60:.1f}", flush=True)
            last_log = now
        if now-last_snapshot >= checkpoint_seconds or step == len(loader):
            snapshot(epoch, step, seen)
            last_snapshot = time.monotonic()
    return dict(zip(("total", "ce", "cka"), (total/seen).tolist()))

