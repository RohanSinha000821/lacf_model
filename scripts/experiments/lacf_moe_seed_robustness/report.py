"""Seed robustness: sample SD across seeds, after equal-fold averaging per seed."""
import csv
import statistics
from pathlib import Path
from scripts.experiments.lacf_moe_seed_robustness import engine as e,reuse,evaluate
from scripts.summarize_results import flat_metrics


def aggregate(reports):
    expected={(m,f,s)for m in e.MODELS for f in e.FOLDS for s in e.SEEDS}
    if set(reports)!=expected:raise ValueError('All48 model/fold/seed results are required')
    flat={key:flat_metrics(value)for key,value in reports.items()}
    names=set(next(iter(flat.values())))
    if any(set(v)!=names for v in flat.values()):raise ValueError('Metric columns differ')
    output=dict(seeds=list(e.SEEDS),folds=list(e.FOLDS),models={},reused_seed1234_results=12,fresh_fits=36,
        standard_deviation='sample SD across training seeds, ddof=1; not domain SD or conditional bootstrap CI',
        overall='equal-fold mean computed separately within each seed, then mean and sample SD across three seeds',
        units='fractions; multiply EER/ACER/APCER/BPCER by100 for percent',
        limitations=['exploratory after prior target exposure','three seeds only','fixed seed1234 physical cached views',
            'frozen encoders; seed variation covers fresh detector initialization/dropout/sampler/logical views',
            'different detector capacities; A7 both branches/anchors retained, scalar classifier with first LayerNorm omitted'],
        model_mapping=e.HISTORICAL)
    def stat(values):return dict(mean=statistics.mean(values),sample_std=statistics.stdev(values))
    for m in e.MODELS:
        per_seed={str(s):{n:statistics.mean(flat[m,f,s][n]for f in e.FOLDS)for n in names}for s in e.SEEDS}
        output['models'][m]=dict(
            by_fold={f:{n:{**stat([flat[m,f,s][n]for s in e.SEEDS]),
                'seed_values':{str(s):flat[m,f,s][n]for s in e.SEEDS}}for n in sorted(names)}for f in e.FOLDS},
            equal_fold_mean_by_seed=per_seed,
            equal_fold_mean={n:stat([per_seed[str(s)][n]for s in e.SEEDS])for n in sorted(names)})
    return output


def main():
    if e.read(evaluate.LAUNCH/'exit.json').get('verified_complete')is not True or e.read(evaluate.LAUNCH/'complete.json')['completed_evaluations']!=36:raise ValueError('All36 new fixed targets must finish successfully')
    index=reuse.verify();reports={};bindings={}
    for c in index['cases']:
        key=c['model'],c['fold'],1234;out=Path(c['evaluation']);reports[key]=e.read(out/'metrics.json')
        bindings['/'.join(map(str,key))]=dict(metrics_sha256=e.checkpoint_digest(out/'metrics.json'),historical=True,path=str(out))
    for key in sorted(e.AUTHORIZED_FRESH):
        evaluate.verify_producer(*key);completion=evaluate.verify_result(*key);_,out=e.paths(*key)
        reports[key]=e.read(out/'metrics.json');bindings['/'.join(map(str,key))]=dict(
            metrics_sha256=e.checkpoint_digest(out/'metrics.json'),evaluation_completion_sha256=completion,historical=False,path=str(out))
    result=aggregate(reports);result['bindings']=bindings
    e.save_json(e.FAMILY/'summary.json',result)
    metrics=['target.eer']+[f'{b}.{r}.acer'for b in ('strict_raw_transfer','unlabeled_zscore_transfer')for r in ('1%','5%','10%')]
    with (e.FAMILY/'seed_robustness_percent.csv').open('x',newline='')as f:
        writer=csv.writer(f);writer.writerow(['paper_variant','fold_or_overall','metric','mean_percent','sample_sd_percentage_points','seeds'])
        for model,v in result['models'].items():
            for fold,values in [*v['by_fold'].items(),('equal_fold_mean',v['equal_fold_mean'])]:
                for metric in metrics:
                    x=values[metric];writer.writerow([model,fold,metric,100*x['mean'],100*x['sample_std'],'1234;42;2026'])
    e.save_json(e.FAMILY/'complete.json',dict(fresh_fits=36,fresh_target_evaluations=36,historical_reused=12,total_results=48,
        summary_sha256=e.checkpoint_digest(e.FAMILY/'summary.json'),csv_sha256=e.checkpoint_digest(e.FAMILY/'seed_robustness_percent.csv')))
    print('All48 results verified; seed mean±sampleSD saved to',e.FAMILY,flush=True)

if __name__=='__main__':main()
