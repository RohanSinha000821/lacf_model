"""Matched A1 random reference banks: frozen versus source-learned directions."""
import hashlib
import torch
from torch import nn
from audio_deepfake_detection.experiments.lacf_moe_ablations.model import Ablation
from audio_deepfake_detection.lacf.model import anchor_distribution,unit_vectors

STUDY='a1_prototype_learning'
MODELS=('random_fixed_A1','random_learnable_A1')
SEEDS=(1234,42,2026)
ANCHOR_SEED=202601  # First predeclared bank, never selected by performance.
PARAMETERS=dict(random_fixed_A1=965556,random_learnable_A1=969652)
INPUTS={m:'weighted'for m in MODELS}
HISTORICAL={m:None for m in MODELS}
ASSIGNMENTS={'ssh1':('f1','f2'),'ssh2':('f3','f4')}

def random_prototypes():
    generator=torch.Generator(device='cpu').manual_seed(ANCHOR_SEED)
    return unit_vectors(torch.randn(8,512,generator=generator,dtype=torch.float32))

def prototype_digest(values):
    return hashlib.sha256(values.detach().float().cpu().contiguous().numpy().tobytes()).hexdigest()

class A1Prototypes(Ablation):
    def __init__(self,variant,prototypes):
        if variant not in MODELS:raise ValueError('Only the paired random A1 conditions')
        expected=random_prototypes()
        if not torch.equal(prototypes.detach().float().cpu(),expected):raise ValueError('Initial bank differs from predefined draw')
        super().__init__('A3',prototypes)
        self.condition=variant
        self.register_buffer('initial_prototypes',expected.clone())
        if variant=='random_learnable_A1':
            del self._buffers['prototypes']
            self.register_parameter('prototypes',nn.Parameter(expected.clone()))
        if sum(p.numel()for p in self.parameters())!=PARAMETERS[variant]:raise ValueError('A1 parameter inventory changed')

    def effective_prototypes(self):
        return unit_vectors(self.prototypes,validate=True)

    def forward(self,batch):
        pooled,routing=self.layer_fusion(batch['wavlm'])
        embedding=unit_vectors(self.adapter(pooled))
        probabilities=anchor_distribution(embedding,self.effective_prototypes(),0.07)
        return dict(v_w=embedding,p_w=probabilities,routing=routing,features=probabilities,
                    logit=self.classifier(probabilities).squeeze(-1))

    def configuration(self):
        result=super().configuration()
        result.update(study=STUDY,variant=self.condition,name=self.condition,
            trainable_parameters=PARAMETERS[self.condition],concepts=[f'random_anchor_{i}'for i in range(8)],templates=[],
            prototype_shape=[8,512],anchor_seed=ANCHOR_SEED,prototype_initial_sha256=prototype_digest(self.initial_prototypes),
            prototypes_frozen=self.condition=='random_fixed_A1',prototype_normalization='FP32 row L2 at every forward in BOTH conditions',
            prototype_optimizer='same AdamW lr3e-4 wd1e-4; no separate tuning',
            initial_bank_shared_across_conditions_folds_and_seeds=True,text_encoder_used=False,
            classifier=[8,64,16,1],objective='detection BCE only',clap_audio_enabled=False,
            comparison_limits='one predefined random bank; geometry and semantics not independently identified; learnable adds4096parameters')
        return result

def factory(model,prototypes):return A1Prototypes(model,prototypes)

def fresh_cases(host,fold):
    if host not in ASSIGNMENTS or fold not in ASSIGNMENTS[host]:return []
    return [(model,fold,seed)for seed in SEEDS for model in MODELS]
