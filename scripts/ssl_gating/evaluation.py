"""Native full-recording scoring and source gates for last-block SSL gating."""
import csv
import json
import math
import torch
from audio_deepfake_detection.metrics import calibrate_source_scores,read_score_csv
from audio_deepfake_detection.protocol import canonical_score_labels,checkpoint_digest,read_dataset,utterance_id,verify_source_macro
from audio_deepfake_detection.sota.ssl_gating_last import FullAudioDataset,spoof_scores

def verify_run_config(config, stored_config, current_guards):
    # HF frontend dictionaries contain integer id2label keys; JSON stores them
    # as strings. Compare the serialized representation without weakening hashes.
    if json.loads(json.dumps(config)) != stored_config or config["source_sha256"] != current_guards:
        raise ValueError("Training configuration or guarded runtime changed")



def verified_sources(run, completion, config, data_root):
    """Reuse only training's hash-bound, fully reloaded canonical source exports."""
    calibration_path = run / "source_calibration.json"
    if checkpoint_digest(calibration_path) != completion["source_calibration_sha256"]:
        raise ValueError("Recorded source calibration changed")
    expected_names = {f"source_dev_{d}.csv" for d in config["sources"]}
    if set(completion["source_scores_sha256"]) != expected_names:
        raise ValueError("Completion lacks the exact source score set")
    sources, records = {}, {}
    for domain in config["sources"]:
        path = run / f"source_dev_{domain}.csv"
        if checkpoint_digest(path) != completion["source_scores_sha256"][path.name]:
            raise ValueError(f"Recorded source scores changed: {domain}")
        records[domain] = read_dataset(domain, "dev", data_root)
        if len(records[domain]) != config["dataset_counts"][domain]["dev"]:
            raise ValueError(f"Source development count changed: {domain}")
        expected = canonical_score_labels(domain, "dev", data_root, records=records[domain])
        read_score_csv(path, domain, expected_labels=expected)
        # Canonical membership is mandatory, but retain training's CSV order so
        # floating-point source statistics reproduce the frozen values exactly.
        sources[domain] = read_score_csv(path, domain)
    calibration = calibrate_source_scores(sources)
    verify_source_macro(calibration["source_dev"]["macro_eer"], completion["best_macro_source_dev_eer"])
    if calibration != json.loads(calibration_path.read_text()):
        raise ValueError("Canonical source scores do not reproduce frozen calibration")
    return sources, records



@torch.inference_mode()
def verify_source_parity(model, records, run, data_root, device):
    """First/last full source recordings must reproduce their preserved BF16 scores."""
    evidence = []
    model.eval()
    for domain, rows in records.items():
        with (run / f"source_dev_{domain}.csv").open(newline="") as handle:
            saved = {r["utterance_id"]: float(r["raw_score"]) for r in csv.DictReader(handle)}
        chosen = [rows[0], rows[-1]] if len(rows) > 1 else [rows[0]]
        dataset = FullAudioDataset(chosen)
        for i, (path, _) in enumerate(chosen):
            waveform, _ = dataset[i]
            score = float(spoof_scores(model, waveform[None].to(device))[0])
            identifier = utterance_id(path, domain, data_root)
            if not math.isfinite(score) or score != saved[identifier]:
                raise ValueError(f"Fresh BF16 source score differs: {domain}/{identifier}; target unopened")
            evidence.append({"domain": domain, "id": identifier, "samples": waveform.numel(),
                             "score": score, "exact_match": True})
    return evidence



@torch.inference_mode()
def score_rows(model, loader, records, domain, data_root, device):
    model.eval()
    offset = 0
    for waves, labels in loader:
        scores = spoof_scores(model, waves.to(device, non_blocking=True)).cpu().tolist()
        if len(scores) != 1 or len(labels) != 1 or offset >= len(records):
            raise RuntimeError("Native last-block SSL evaluation requires complete batch-one scoring")
        path, label = records[offset]
        if labels[0].item() != label:
            raise RuntimeError("Evaluation record-label order changed")
        yield utterance_id(path, domain, data_root), domain, label, scores[0]
        offset += 1
        if offset % 5000 == 0:
            print(f"{domain}: {offset:,}/{len(records):,} full recordings scored", flush=True)
    if offset != len(records):
        raise RuntimeError("Incomplete target scores")

