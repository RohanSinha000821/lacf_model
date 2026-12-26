"""Corrected four-variant seed report; scalar-JS results remain separate."""
import csv
import statistics
from pathlib import Path
from scripts.summarize_results import flat_metrics
from scripts.experiments.a1_prototype_learning import engine as e,reuse,evaluate,common

MODELS=('semantic_A1','embedding_A4',*e.MODELS)

def aggregate(reports):
    expected={(m,f,s)for m in MODELS for f in e.FOLDS for s in e.SEEDS}
    if set(reports)!=expected:raise ValueError('All48 correctly mapped model/fold/seed results required')
    flat={k:flat_metrics(v)for k,v in reports.items()};names=set(next(iter(flat.values())))
    if any(set(v)!=names for v in flat.values()):raise ValueError('Metric columns differ')
    def stat(v):return dict(mean=statistics.mean(v),sample_std=statistics.stdev(v))
    result=dict(seeds=list(e.SEEDS),folds=list(e.FOLDS),models={},fresh_fits=24,reused_results=24,
        overall='equal-fold mean within each seed, then mean/sample SD(ddof1) across three seeds',units='fractions',
        model_mapping=dict(semantic_A1='original fixed semantic A1',embedding_A4='original WavLM embedding control',random_fixed_A1='A1 fixed random bank',random_learnable_A1='A1 same initial random bank, learned directions'),
        limitations=['exploratory after prior target exposure','three training seeds; one predefined random bank',
            'fixed physical seed1234 cached views','frozen encoders; learned prototypes add4096trainables',
            'semantic versus random geometry confounded; A1 versus A4 changes softmax/head size as well as dimension'])
    for model in MODELS:
        per_seed={str(s):{n:statistics.mean(flat[model,f,s][n]for f in e.FOLDS)for n in names}for s in e.SEEDS}
        result['models'][model]=dict(by_fold={f:{n:{**stat([flat[model,f,s][n]for s in e.SEEDS]),'seed_values':{str(s):flat[model,f,s][n]for s in e.SEEDS}}for n in sorted(names)}for f in e.FOLDS},equal_fold_mean_by_seed=per_seed,equal_fold_mean={n:stat([per_seed[str(s)][n]for s in e.SEEDS])for n in sorted(names)})
    result['paired_difference_definition']='random_fixed_A1 minus random_learnable_A1; positive EER/ACER favors learnable'
    result['paired_differences']={}
    for metric in sorted(names):
        per_seed={str(seed):statistics.mean(flat['random_fixed_A1',fold,seed][metric]-flat['random_learnable_A1',fold,seed][metric]for fold in e.FOLDS)for seed in e.SEEDS}
        result['paired_differences'][metric]={**stat(list(per_seed.values())),'equal_fold_mean_by_seed':per_seed,
            'by_fold':{fold:{str(seed):flat['random_fixed_A1',fold,seed][metric]-flat['random_learnable_A1',fold,seed][metric]for seed in e.SEEDS}for fold in e.FOLDS}}
    return result

def main():
    root=e.FAMILY/'evaluations/launch';x=e.read(root/'exit.json')
    if not x['verified_complete']or x['process_exit']!=0 or x['logger_exit']!=0 or e.read(root/'complete.json')['completed_evaluations']!=24:raise ValueError('All24 successful targets required')
    index=reuse.verify();reports={};bindings={}
    for c in index['cases']:
        key=c['model'],c['fold'],c['seed'];reports[key]=e.read(Path(c['evaluation'])/'metrics.json')
        bindings['/'.join(map(str,key))]=dict(path=c['evaluation'],metrics_sha256=c['evaluation_sha256']['metrics.json'],historical=True)
    for model,fold,seed in sorted(e.AUTHORIZED_FRESH):
        evaluate.verify_producer(model,fold,seed);evaluate.verify_result(model,fold,seed);_,out=e.paths(model,fold,seed)
        reports[model,fold,seed]=e.read(out/'metrics.json');bindings[f'{model}/{fold}/{seed}']=dict(path=str(out),metrics_sha256=e.checkpoint_digest(out/'metrics.json'),historical=False)
    result=aggregate(reports);result['bindings']=bindings;e.save_json(e.FAMILY/'summary.json',result)
    metrics=['target.eer']+[f'{b}.{r}.acer'for b in('strict_raw_transfer','unlabeled_zscore_transfer')for r in('1%','5%','10%')]
    with(e.FAMILY/'seed_robustness_percent.csv').open('x',newline='')as f:
        w=csv.writer(f);w.writerow(['paper_variant','fold_or_overall','metric','mean_percent','sample_sd_percentage_points','seeds'])
        for model,v in result['models'].items():
            for fold,values in [*v['by_fold'].items(),('equal_fold_mean',v['equal_fold_mean'])]:
                for metric in metrics:
                    x=values[metric];w.writerow([model,fold,metric,100*x['mean'],100*x['sample_std'],'1234;42;2026'])
    e.save_json(e.FAMILY/'complete.json',dict(fresh_fits=24,target_evaluations=24,reused_results=24,total_results=48,summary_sha256=e.checkpoint_digest(e.FAMILY/'summary.json'),csv_sha256=e.checkpoint_digest(e.FAMILY/'seed_robustness_percent.csv')))
    print('Paired A1 reference-bank report complete; all24 fresh targets and24 baseline cases',flush=True)
if __name__=='__main__':main()
