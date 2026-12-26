"""LODO adapter of the released two-encoder RawGAT-ST-mul; no task pretraining.

Unmodified authors' architecture/license are in rawgat_st_arch.py/RAWGAT_ST_LICENSE.
"""

from copy import deepcopy
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

from audio_deepfake_detection.sota.rawgat_st_arch import RawGAT_ST
from audio_deepfake_detection.sota.frozen_training import load_fixed_audio

UPSTREAM_COMMIT = "e3b049f79b3cd9552e66f6d0ba844cbb9399c479"
PARAMETER_COUNT = 440810
MODEL_CONFIG = {"nb_samp": 64600, "out_channels": 70, "first_conv": 128,
                "in_channels": 1, "filts": [32, [32, 32], [32, 64], [64, 64]],
                "blocks": [2, 4], "nb_classes": 2}


class CachedSinc(nn.Module):
    """Compute the original fixed FP32 coefficients once, not every minibatch."""
    def __init__(self, original):
        super().__init__()
        # Same expressions and float conversions as CONV.forward; no learned filters.
        bank = original.band_pass.clone()
        for i in range(len(original.mel)-1):
            low, high = original.mel[i:i+2]
            h_high = (2*high/original.sample_rate)*np.sinc(2*high*original.hsupp/original.sample_rate)
            h_low = (2*low/original.sample_rate)*np.sinc(2*low*original.hsupp/original.sample_rate)
            bank[i] = torch.Tensor(np.hamming(original.kernel_size))*torch.Tensor(h_high-h_low)
        self.register_buffer("filters", bank.unsqueeze(1), persistent=False)
        self.stride, self.padding, self.dilation = original.stride, original.padding, original.dilation

    def forward(self, waves, mask=False):
        filters = self.filters
        if mask:
            filters = filters.clone()
            width = int(np.random.uniform(0, 14))
            start = random.randint(0, filters.shape[0]-width)
            filters[start:start+width] = 0
        return torch.nn.functional.conv1d(waves, filters, stride=self.stride,
                                         padding=self.padding, dilation=self.dilation)


class RawGATST(RawGAT_ST):
    def __init__(self):
        super().__init__(deepcopy(MODEL_CONFIG), "cpu")
        self.conv_time = CachedSinc(self.conv_time)

    def forward(self, waves):
        if waves.ndim != 2 or waves.shape[1] != 64600:
            raise ValueError("Expected [batch,64600] mono16kHz inputs")
        return super().forward(waves, Freq_aug=self.training).flip(1)

    @staticmethod
    def spoof_score(logits):
        return logits[:, 1]-logits[:, 0]


class RawGATDataset(Dataset):
    def __init__(self, records):
        if not records:
            raise ValueError("Nonempty source records required")
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        path, label = self.records[i]
        if label not in (0, 1):
            raise ValueError("Invalid canonical source label")
        # This shared helper's LHCC branch is exactly first64600/repeat-short,
        # including the 16kHz seek/read fast path and full-resample fallback.
        return load_fixed_audio(path, "lhcc", training=False), label
