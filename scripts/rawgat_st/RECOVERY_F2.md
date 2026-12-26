# RawGAT-ST F2 source export recovery

Owner requests necessary corrective preparation on9December2026. The active
F2/F3 trainers and their shared guarded files remain unchanged. F3 already has
its own ordering fix. F2's original finalizer will stop after its verified
selected-source reload when the shared CSV reader sorts nonlexicographic IDs.
This is an export defect, not an instruction to retrain or alter a checkpoint.

`recover_f2.py` reuses `evaluate_f1.py` source-only recovery functions with
restored process-local F2/runtime bindings. It never calls the target exporter.
No new shared helper or duplicated model/training implementation is needed.

The queued mode waits onCPU for the original producer's exit record. It stops
on disappearance/PIDreuse, successful original completion, unexpected failure,
changed hashes, incomplete fitting, inconsistent checkpoints/history/update
counts, or changed canonical source membership. Partial CSVs must exactly
match checkpoint scores AND original IDs/order; they are preserved in place.
It reconstructs only verifiable fit-summary fields; lost timing/peak memory
is not invented. Original failed exit/logs/exports remain immutable and hashed.

After successful CPU verification, require10GiB live free plus unused15.5GiB
F3 process peak and12GiB availableRAM; unknown GPU compute jobs block allocation.
Use4GiB allocatorcap/FP32/native64600/batch1/8workers/prefetch2/pinned/CPU2.
Fresh first/middle/tail and ALL source scores must match exactly. New canonical
CSVs in original record order, exact calibration, manifests and a distinct
`recovery_complete.json` live at `outputs/rawgat_st/f2/source_recovery/1234/`.
Do not replace original `training_complete.json` or label its failed producer
successful. No targets, new fitting, cache, resume, retry, overwrite or fallback.

```bash
source activate.sh
PYTHONPATH=src:. HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python scripts/rawgat_st/recover_f2.py --wait-for-fit
```

One guarded launcher uses tmux `rawgat-st-f2-recovery`; logs/status/exit under
`outputs/rawgat_st/f2/source_recovery/launch/`. No CUDA is allocated during the
producer/resource waits. CPU tests prove logic only, not actual F2 recovery.
