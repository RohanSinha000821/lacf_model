"""Explicit F4 recovery with a process-local PyTorch 2.8 allocator workaround.

The original trainer, config and guards stay unchanged. A split threshold above
the entire device bypasses release_available_cached_blocks' oversize loop, whose
2.8.0 implementation dereferences an erased entry after release_block. This is
an execution change, recorded separately, requiring real-source parity proof.
"""

import argparse
import copy
import json
from pathlib import Path
import sys

import torch

from scripts.ssl_gating import train_last_f4 as trainer

SAFE_SPLIT_MB = 65536
SAFE_ALLOCATOR = f"max_split_size_mb:{SAFE_SPLIT_MB}"
GPU_CAP_GIB = 15
GPU_ALLOWANCE_GIB = 15.75
ORIGINAL_LAUNCH = trainer.BASE / "launch_corrected"
_configure_numerics = trainer.configure_numerics


class RecoveryLastSSLFeatureGating(trainer.LastSSLFeatureGating):
    def __init__(self, feature_extractor=None):
        super().__init__(feature_extractor)
        self.register_forward_pre_hook(release_inactive_cache)

    @classmethod
    def from_frontend_config(cls, frontend_config):
        # Transformers.from_dict can add a null attention key in-place. Keep
        # the original config immutable so subsequent snapshots still verify.
        return super().from_frontend_config(copy.deepcopy(frontend_config))


def release_inactive_cache(module, inputs):
    # Splitting large blocks avoids the defective oversize path but can leave
    # fragmented inactive segments. Evict them before each bounded forward,
    # after the trainer has released old gradients, without touching tensors/RNG.
    torch.cuda.empty_cache()


def configure_numerics():
    _configure_numerics()
    total = torch.cuda.get_device_properties(0).total_memory
    if total >= SAFE_SPLIT_MB * 1024**2:
        raise RuntimeError("Allocator bypass requires threshold above total device memory")
    if torch.cuda.memory.get_allocator_backend() != "native":
        raise RuntimeError("Recovery requires the original native CUDA allocator")
    torch.cuda.set_per_process_memory_fraction(GPU_CAP_GIB * 1024**3 / total)
    torch.cuda.memory._set_allocator_settings(SAFE_ALLOCATOR)
    # memory_stats caches this value when a device allocator is constructed;
    # snapshot settings expose the actual current configuration after override.
    settings = torch.cuda.memory._snapshot()["allocator_settings"]
    if settings["max_split_size"] != SAFE_SPLIT_MB * 1024**2:
        raise RuntimeError("Allocator workaround was not applied")


def verify_proof(path):
    proof = json.loads(Path(path).read_text())
    if (proof.get("passed") is not True or proof.get("target_access") is not False
            or proof.get("allocator") != SAFE_ALLOCATOR
            or proof.get("gpu_cap_gib") != GPU_CAP_GIB
            or proof.get("original_checkpoint_sha256") != trainer.checkpoint_digest(trainer.RUN / "recovery.pt")
            or proof.get("config_sha256") != trainer.checkpoint_digest(trainer.RUN / "config.json")
            or proof.get("original_guards_sha256") != trainer.checkpoint_digest(ORIGINAL_LAUNCH / "source_guards.json")
            or proof.get("actual_saved_update_parity") is not True
            or proof.get("source_stress_reload_passed") is not True):
        raise ValueError("Matching source GPU recovery/parity proof required")
    for name, digest in proof["recovery_source_sha256"].items():
        if trainer.checkpoint_digest(trainer.ROOT / name) != digest:
            raise ValueError("Recovery implementation changed: " + name)
    for name, digest in proof["evidence_sha256"].items():
        if trainer.checkpoint_digest(Path(path).parent / name) != digest:
            raise ValueError("Recovery evidence changed: " + name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proof", type=Path, required=True)
    args = parser.parse_args()
    verify_proof(args.proof)
    trainer.check_guards(ORIGINAL_LAUNCH)
    proof = json.loads(args.proof.read_text())
    original_check_guards = trainer.check_guards

    def check_recovery_guards(launch):
        original_check_guards(launch)
        for name, digest in proof["recovery_source_sha256"].items():
            if trainer.checkpoint_digest(trainer.ROOT / name) != digest:
                raise RuntimeError("Recovery runtime changed: " + name)

    trainer.LAUNCH = ORIGINAL_LAUNCH
    trainer.configure_numerics = configure_numerics
    trainer.LastSSLFeatureGating = RecoveryLastSSLFeatureGating
    trainer.check_guards = check_recovery_guards
    sys.argv = [sys.argv[0], "--resume"]
    trainer.main()


if __name__ == "__main__":
    main()
