"""Two-expert control; retain the original LACF-MoE backend and objective."""
import torch
from torch import nn

from audio_deepfake_detection.lacf_moe.model import LACFMoE, LayerMoE, ResidualExpert
from audio_deepfake_detection.lacf.precision import FP32LayerNorm

TWO_GROUPS = ((0,6),(6,13))
TWO_PARAMETERS = 865_897


class TwoExpertFusion(LayerMoE):
    def __init__(self):
        nn.Module.__init__(self)
        self.experts=nn.ModuleList([ResidualExpert()for _ in TWO_GROUPS])
        self.router=nn.Sequential(FP32LayerNorm(768),nn.Linear(768,2))
        nn.init.zeros_(self.router[-1].weight)
        nn.init.zeros_(self.router[-1].bias)

    def forward(self,layers):
        if layers.ndim!=3 or layers.shape[1:]!=(13,768):
            raise ValueError('Expected thirteen cached pooled 768-D WavLM representations')
        with torch.autocast(layers.device.type,enabled=False):
            layers=layers.float();groups=[layers[:,start:end].mean(1)for start,end in TWO_GROUPS]
        experts=torch.stack([expert(value)for expert,value in zip(self.experts,groups)],dim=1)
        routing=self.routing_weights(layers)
        with torch.autocast(layers.device.type,enabled=False):
            return(experts.float()*routing[:,:,None]).sum(1),routing


class TwoExpertDetector(LACFMoE):
    def __init__(self,prototypes):
        nn.Module.__init__(self)
        reference=LACFMoE(prototypes)
        self.backend=reference.backend
        with torch.random.fork_rng(devices=[]):self.layer_fusion=TwoExpertFusion()
        if sum(p.numel()for p in self.parameters())!=TWO_PARAMETERS:
            raise ValueError('Two-expert parameter inventory changed')

    def configuration(self):
        result=super().configuration()
        result.update(condition='two_experts',model_name='LACF Layer-MoE (2 experts)',
            fusion='two residual experts with recording-dependent softmax routing',
            expert_count=2,expert_groups_half_open=[list(g)for g in TWO_GROUPS],
            router='LN(mean of13raw layers) -> Linear(768,2) -> softmax; zero-initialized linear',
            trainable_parameters=TWO_PARAMETERS,
            comparison_limits='Expert count, layer-group boundaries and capacity differ from the three/four-expert references')
        return result
