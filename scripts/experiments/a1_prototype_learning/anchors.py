"""Small initial model artifact, never an audio/feature cache."""
from pathlib import Path
import torch
from audio_deepfake_detection.experiments.a1_prototype_learning.model import random_prototypes,prototype_digest,ANCHOR_SEED

def fixed_prototypes(provenance):
    from scripts.experiments.a1_prototype_learning import engine as e
    directory=e.FAMILY/'anchors';p=directory/'prototypes.pt';record=directory/'bank.json'
    metadata=e.read(record)
    if e.checkpoint_digest(p)!=metadata['file_sha256']:raise ValueError('Initial prototype artifact changed')
    if 'random_bank_sha256'in provenance and e.checkpoint_digest(record)!=provenance['random_bank_sha256']:raise ValueError('Initial bank metadata changed')
    values=torch.load(p,map_location='cpu',weights_only=True)
    if not torch.equal(values,random_prototypes())or prototype_digest(values)!=metadata['tensor_sha256']or metadata['anchor_seed']!=ANCHOR_SEED:raise ValueError('Initial bank identity differs')
    return values,metadata

def prepare():
    from scripts.experiments.a1_prototype_learning import engine as e
    root=e.FAMILY/'anchors'
    if root.exists():raise FileExistsError('Existing bank preserved')
    root.mkdir(parents=True,exist_ok=False);values=random_prototypes();torch.save(values,root/'prototypes.pt')
    e.save_json(root/'bank.json',dict(anchor_seed=ANCHOR_SEED,shape=[8,512],dtype='float32',tensor_sha256=prototype_digest(values),file_sha256=e.checkpoint_digest(root/'prototypes.pt'),selection='first predeclared draw, never selected by target scores',shared_across_conditions_folds_training_seeds=True))
if __name__=='__main__':prepare()
