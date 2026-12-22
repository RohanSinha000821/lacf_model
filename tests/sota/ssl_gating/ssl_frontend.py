"""Small deterministic frontend for CPU-only last-block tests."""
from types import SimpleNamespace
import torch
from torch import nn

class Extractor(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(8))
        self._requires_grad = True

    def _freeze_parameters(self):
        self.requires_grad_(False)
        self._requires_grad = False



class Frontend(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=1024, num_hidden_layers=24)
        self.feature_extractor = Extractor()
        self.encoder = nn.Module()
        self.encoder.layers = nn.ModuleList([nn.Linear(8,8) for _ in range(24)])
        self.grad_flags = []

    def forward(self, waves, *, output_hidden_states):
        x = waves[:,::100,None] * self.feature_extractor.weight
        states = [x.repeat(1,1,128)]
        for layer in self.encoder.layers:
            x = x + .1*torch.tanh(layer(x))
            states.append(x.repeat(1,1,128))
        self.grad_flags = [v.requires_grad for v in states]
        return SimpleNamespace(hidden_states=states)

