"""Verify and bind24 completed semantic A1/A4 cases without refitting or rescoring."""
from functools import lru_cache
import json
from pathlib import Path
import torch
from scripts.experiments.a1_prototype_learning import engine as e

INDEX=e.FAMILY/'reuse_index.json'
BASELINES={'semantic_A1':'A1','embedding_A4':'A4'}

RECIPE=dict(batch_size=132,accumulation=1,optimizer='AdamW',lr=.0003,weight_decay=.0001,
 scheduler='constant',max_epochs=30,patience=5,feature_workers=0,resume=False)

@lru_cache(maxsize=None)
def labels(domain,split='dev'):
    return e.canonical_score_labels(domain,split,e.DATA)


def inspect_case(model,fold,seed,binding):
    original=BASELINES[model];ev=Path(binding['path'])
    if seed==1234:
        historical='A3_wavlm_anchors'if original=='A1'else'additional/B1_wavlm_embedding'
        run=e.ROOT/'outputs/experiments/lacf_moe_ablations'/historical/fold/'1234'
    else:run=e.ROOT/'outputs/experiments/lacf_moe_seed_robustness'/original/fold/str(seed)
    if e.checkpoint_digest(ev/'metrics.json')!=binding['metrics_sha256']:raise ValueError('Prior metric binding differs')
    done,digest=e.verify_completed_run(run,fold,seed)
    cfg=e.read(run/'config.json');report=e.read(ev/'metrics.json');ed=e.read(ev/'evaluation_complete.json')
    from audio_deepfake_detection.experiments.lacf_moe_ablations.model import Ablation
    from audio_deepfake_detection.experiments.lacf_moe_ablations.additional_model import AdditionalAblation
    from scripts.experiments.lacf_moe_relation_bce.train import PROTOTYPE_SHA256
    with torch.random.fork_rng(devices=[]):net=Ablation('A3',torch.eye(8,512))if original=='A1'else AdditionalAblation('B1',torch.eye(8,512))
    if (cfg['model']!=json.loads(json.dumps(net.configuration())) or cfg['seed']!=seed
        or cfg['sources']!=list(e.FOLDS[fold]['sources']) or cfg['target_access'] is not False
        or done['target_access'] is not False or not done['selected_checkpoint_reloaded_and_source_verified']
        or not cfg['precision'].startswith(e.PRECISION) or cfg['selection']!='strict equal-domain macro source-dev EER; ties earlier'
        or any(cfg.get(k)!=v for k,v in RECIPE.items())):raise ValueError('Historical architecture/recipe differs: '+str(run))
    state=torch.load(run/'best.pt',map_location='cpu',weights_only=True)
    net.load_state_dict(state['model_state_dict'],strict=True)
    if (state['epoch']!=done['best_epoch'] or state['config_sha256']!=done['config_sha256']
        or state['source_dev']!=e.read(run/'metrics.json')['source_dev']):raise ValueError('Historical source state differs')
    for key,value in state['model_state_dict'].items():
        if key.endswith('prototypes') and e.hashlib.sha256(value.numpy().tobytes()).hexdigest()!=PROTOTYPE_SHA256:raise ValueError('Historical prototypes differ')
    sh={};eh={}
    for name,key in [('best.pt','best_checkpoint_sha256'),('config.json','config_sha256'),('metrics.json','metrics_sha256'),
            ('routing.json','routing_sha256'),('source_calibration.json','calibration_sha256')]:
        sh[name]=e.checkpoint_digest(run/name)
        if sh[name]!=done[key]:raise ValueError('Historical completion hash differs')
    inputs={}
    for domain in e.FOLDS[fold]['sources']:
        name=f'source_dev_{domain}.csv';sh[name]=e.checkpoint_digest(run/name)
        if sh[name]!=done['source_scores_sha256'][name]:raise ValueError('Historical source export differs')
        inputs[domain]=e.read_score_csv(run/name,domain,expected_labels=labels(domain))
    calibration=e.calibrate_source_scores(inputs)
    if calibration!=e.read(run/'source_calibration.json') or abs(calibration['source_dev']['macro_eer']-done['best_macro_source_dev_eer'])>1e-12:raise ValueError('Historical calibration differs')
    sm=e.read(run/'score_manifest.json');em=e.read(ev/'score_manifest.json')
    if (sm['fold']!=fold or sm['seed']!=seed or sm['score_sha256']!=done['source_scores_sha256']
        or sm['checkpoint_sha256']!=digest or sm['training_completion_sha256']!=e.checkpoint_digest(run/'training_complete.json')):raise ValueError('Historical source manifest differs')
    if (report['fold']!=fold or report['seed']!=seed or report['checkpoint_sha256']!=digest
        or report['checkpoint_epoch']!=done['best_epoch'] or ed['checkpoint_sha256']!=digest
        or ed['metrics_sha256']!=e.checkpoint_digest(ev/'metrics.json') or ed['source_selected_checkpoint_only'] is not True
        or ed['no_target_tuning'] is not True or em['score_sha256']!=report['score_sha256']
        or ed['score_sha256']!=em['score_sha256'] or em['training_completion_sha256']!=e.checkpoint_digest(run/'training_complete.json')
        or e.read(ev/'source_calibration.json')!=calibration):raise ValueError('Historical evaluation binding differs')
    for name,h in ed['score_sha256'].items():
        eh[name]=e.checkpoint_digest(ev/name)
        if eh[name]!=h:raise ValueError('Historical target/source score hash differs')
    if e.checkpoint_digest(ev/'source_validation.json')!=ed['source_validation_sha256']:raise ValueError('Historical source proof differs')
    # Canonical complete target membership and labels; never fit/tune from these scores.
    spec=e.FOLDS[fold];y,s=e.read_score_csv(ev/'target_scores.csv',spec['target'],expected_labels=labels(spec['target'],spec['target_split']))
    if abs(e.compute_eer(y,s)-report['target']['eer'])>1e-12 or abs(e.compute_auroc(y,s)-report['target']['auroc'])>1e-12:raise ValueError('Historical target EER/AUROC differs')
    for n in ('training_complete.json','score_manifest.json'):sh[n]=e.checkpoint_digest(run/n)
    for n in ('metrics.json','evaluation_complete.json','source_validation.json','score_manifest.json','source_calibration.json','training_complete.json','config.json','best.pt'):eh[n]=e.checkpoint_digest(ev/n)
    return dict(model=model,fold=fold,seed=seed,training=str(run),evaluation=str(ev),
        training_sha256=sh,evaluation_sha256=eh,retrained=False,rescored=False)


def prepare():
    if INDEX.exists():raise FileExistsError('Historical binding already exists; preserve it')
    INDEX.parent.mkdir(parents=True,exist_ok=True)
    prior=e.ROOT/'outputs/experiments/lacf_moe_seed_robustness/summary.json';summary=e.read(prior);cases=[]
    for model,original in BASELINES.items():
        for fold in e.FOLDS:
            for seed in e.SEEDS:
                key=f'{original}/{fold}/{seed}';cases.append(inspect_case(model,fold,seed,summary['bindings'][key]));print('VERIFIED REUSE',model,fold,seed,flush=True)
    e.save_json(INDEX,dict(seeds=list(e.SEEDS),expected_cases=24,cases=cases,prior_summary=str(prior),prior_summary_sha256=e.checkpoint_digest(prior),target_guided_selection=False))

def verify():
    index=e.read(INDEX)
    if {(c['model'],c['fold'],c['seed'])for c in index['cases']}!={(m,f,s)for m in BASELINES for f in e.FOLDS for s in e.SEEDS}:raise ValueError('Historical baseline matrix differs')
    for c in index['cases']:
        for root,key in [('training','training_sha256'),('evaluation','evaluation_sha256')]:
            for name,digest in c[key].items():
                if e.checkpoint_digest(Path(c[root])/name)!=digest:raise ValueError('Historical bound artifact changed')
    if e.checkpoint_digest(Path(index['prior_summary']))!=index['prior_summary_sha256']:raise ValueError('Prior summary changed')
    return index

if __name__=='__main__':prepare()
