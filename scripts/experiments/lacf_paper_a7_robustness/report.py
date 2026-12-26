"""Corrected four-variant seed report; scalar-JS results remain separate."""
import csv
import statistics
from pathlib import Path
from scripts.summarize_results import flat_metrics
from scripts.experiments.lacf_paper_a7_robustness import engine as e,reuse,evaluate,common

MODELS=('LACF','A1','A4','A7')

def aggregate(reports):
    expected={(m,f,s)for m in MODELS for f in e.FOLDS for s in e.SEEDS}
    if set(reports)!=expected:raise ValueError('All48 correctly mapped model/fold/seed results required')
    flat={k:flat_metrics(v)for k,v in reports.items()};names=set(next(iter(flat.values())))
    if any(set(v)!=names for v in flat.values()):raise ValueError('Metric columns differ')
    def stat(v):return dict(mean=statistics.mean(v),sample_std=statistics.stdev(v))
    result=dict(seeds=list(e.SEEDS),folds=list(e.FOLDS),models={},fresh_correction_fits=8,reused_results=40,
        overall='equal-fold mean within each seed, then mean/sample SD(ddof1) across three seeds',units='fractions',
        model_mapping=dict(LACF='full model',A1='without CLAP audio',A4='WavLM embedding',A7='[pW,pC,JS],17-D; historical B7_anchor_pair_js'),
        limitations=['exploratory after prior target exposure','three seeds only','fixed physical seed1234 cached views',
            'frozen encoders; seeds vary detector initialization/dropout/sampler/logical views','different model capacities',
            'scalar-JS-only historical study is excluded from paper A7'])
    for model in MODELS:
        per_seed={str(s):{n:statistics.mean(flat[model,f,s][n]for f in e.FOLDS)for n in names}for s in e.SEEDS}
        result['models'][model]=dict(by_fold={f:{n:{**stat([flat[model,f,s][n]for s in e.SEEDS]),'seed_values':{str(s):flat[model,f,s][n]for s in e.SEEDS}}for n in sorted(names)}for f in e.FOLDS},equal_fold_mean_by_seed=per_seed,equal_fold_mean={n:stat([per_seed[str(s)][n]for s in e.SEEDS])for n in sorted(names)})
    return result

def main():
    root=e.FAMILY/'evaluations/launch';x=e.read(root/'exit.json')
    if not x['verified_complete']or x['process_exit']!=0 or x['logger_exit']!=0 or e.read(root/'complete.json')['completed_evaluations']!=8:raise ValueError('All8 successful targets required')
    index=reuse.verify();reports={};bindings={}
    for key,b in index['other_model_bindings'].items():
        model,fold,seed=key.split('/');reports[model,fold,int(seed)]=e.read(Path(b['path'])/'metrics.json');bindings[key]=b
    for c in index['cases']:
        reports['A7',c['fold'],1234]=e.read(Path(c['evaluation'])/'metrics.json')
        bindings['A7/'+c['fold']+'/1234']=dict(path=c['evaluation'],metrics_sha256=c['evaluation_sha256']['metrics.json'],historical=True)
    for _,fold,seed in sorted(e.AUTHORIZED_FRESH):
        evaluate.verify_producer(fold,seed);evaluate.verify_result(fold,seed);_,out=e.paths('A7',fold,seed)
        reports['A7',fold,seed]=e.read(out/'metrics.json');bindings[f'A7/{fold}/{seed}']=dict(path=str(out),metrics_sha256=e.checkpoint_digest(out/'metrics.json'),historical=False)
    result=aggregate(reports);result['bindings']=bindings;e.save_json(e.FAMILY/'summary.json',result)
    metrics=['target.eer']+[f'{b}.{r}.acer'for b in('strict_raw_transfer','unlabeled_zscore_transfer')for r in('1%','5%','10%')]
    with(e.FAMILY/'seed_robustness_percent.csv').open('x',newline='')as f:
        w=csv.writer(f);w.writerow(['paper_variant','fold_or_overall','metric','mean_percent','sample_sd_percentage_points','seeds'])
        for model,v in result['models'].items():
            for fold,values in [*v['by_fold'].items(),('equal_fold_mean',v['equal_fold_mean'])]:
                for metric in metrics:
                    x=values[metric];w.writerow([model,fold,metric,100*x['mean'],100*x['sample_std'],'1234;42;2026'])
    e.save_json(e.FAMILY/'complete.json',dict(corrected_fresh_fits=8,corrected_target_evaluations=8,reused_results=40,total_results=48,summary_sha256=e.checkpoint_digest(e.FAMILY/'summary.json'),csv_sha256=e.checkpoint_digest(e.FAMILY/'seed_robustness_percent.csv')))
    print('Corrected four-model three-seed report complete; paper A7 is17-D',flush=True)
if __name__=='__main__':main()
