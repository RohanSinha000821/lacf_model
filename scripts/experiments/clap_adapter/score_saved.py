"""Exploratory transforms of verified existing MoE scores; no inference or tuning."""
import csv
import json
import logging
from pathlib import Path

import numpy as np

from audio_deepfake_detection.experiments.clap_adapter.scoring import METHODS, compare
from audio_deepfake_detection.metrics import read_score_csv
from audio_deepfake_detection.protocol import FOLDS, checkpoint_digest, read_dataset, utterance_id
from scripts.feature_cache.cache_4s import save_json

ROOT = Path(__file__).resolve().parents[3]
OUTPUT = ROOT / 'outputs/experiments/clap_adapter/scoring'
DATA = Path('/mnt/drive/audio-deepfake-cache')
FAMILIES = {
    'lacf_moe': 'outputs/lacf_moe/evaluations',
    'clap_embedding': 'outputs/experiments/lacf_moe_ablations/evaluations/A1_clap_embedding',
    'clap_concepts': 'outputs/experiments/lacf_moe_ablations/additional/evaluations/B2_clap_anchors',
}


def read(path):
    return json.loads(path.read_text())


def verified_scores(folder, manifest, name):
    path = folder / name
    if checkpoint_digest(path) != manifest['score_sha256'][name]:
        raise ValueError('Preserved CSV changed: ' + str(path))
    membership = manifest['splits'][name]
    domain = membership['dataset']
    records = read_dataset(domain, membership['split'], DATA)
    canonical = {utterance_id(p, domain, DATA): label for p, label in records}
    if len(canonical) != len(records):
        raise ValueError('Duplicate canonical IDs')
    return read_score_csv(path, domain, expected_labels=canonical)


def main():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    OUTPUT.mkdir(parents=True, exist_ok=False)
    # Persist the fixed methods before opening any target score file.
    save_json(OUTPUT / 'plan.json', {
        'methods': METHODS, 'folds': list(FOLDS), 'model_families': FAMILIES,
        'seed': 1234, 'source_apcer_rates': [.01, .05, .10], 'target_scores': 'existing exports only',
        'exploratory_after_prior_target_exposure': True, 'new_inference': False,
        'method_selection_using_target_labels': False, 'bootstrap_resamples': 0,
        'script_sha256': checkpoint_digest(Path(__file__)),
        'limitations': [
            'Unlabeled target scaling is transductive and affected by class prevalence.',
            'Monotone transforms preserve ranking; they only alter transferred operating points.',
            'Source rotation below tests calibration transfer; models were trained on all three sources.',
            'No new confidence intervals; historical BF16 ties and original results preserved.',
        ]})
    results, flat = [], []
    for family, fold in ((family, fold) for family in FAMILIES for fold in FOLDS):
        definition = FOLDS[fold]
        folder = ROOT / FAMILIES[family] / fold / '1234'
        manifest = read(folder / 'score_manifest.json')
        completion = read(folder / 'evaluation_complete.json')
        if (manifest['fold'] != fold or manifest['seed'] != 1234 or
                completion['score_sha256'] != manifest['score_sha256'] or
                completion['checkpoint_sha256'] != manifest['checkpoint_sha256'] or
                checkpoint_digest(folder / 'metrics.json') != completion['metrics_sha256'] or
                checkpoint_digest(folder / 'source_validation.json') != completion['source_validation_sha256']):
            raise ValueError('Evaluation completion/manifest bindings changed')
        source = {d: verified_scores(folder, manifest, f'source_dev_{d}.csv') for d in definition['sources']}
        saved = read(folder / 'metrics.json')
        labels, scores = verified_scores(folder, manifest, 'target_scores.csv')
        row = {'model': family, 'fold': fold, 'score_manifest_sha256': checkpoint_digest(folder / 'score_manifest.json'),
               'scores_sha256': manifest['score_sha256'], 'methods': {}, 'source_calibration_transfer': {}}
        for method in METHODS:
            value = compare(source, labels, scores, method)
            if abs(value['eer'] - saved['target']['eer']) > 1e-12 or abs(value['auroc'] - saved['target']['auroc']) > 1e-12:
                raise ValueError('Transform altered saved ranking')
            if method in ('raw', 'zscore'):
                branch = 'strict_raw_transfer' if method == 'raw' else 'unlabeled_zscore_transfer'
                for rate, metrics in value['operating_points'].items():
                    old = saved[branch]['target_operating_points'][rate]
                    if any(abs(metrics[k] - old[k]) > 1e-12 for k in metrics):
                        raise ValueError('Existing raw/zscore operating points did not reproduce')
            row['methods'][method] = value
            row['source_calibration_transfer'][method] = {
                d: compare({k: v for k, v in source.items() if k != d}, *source[d], method)
                for d in source}
            for rate, metrics in value['operating_points'].items():
                flat.append({'model': family, 'fold': fold, 'method': method, 'source_apcer': rate,
                             'eer': value['eer'], 'auroc': value['auroc'], **metrics})
            logging.info('%s %s %s ACER1/5/10%%: %s', family, fold, method,
                         ', '.join(f'{100*x["acer"]:.3f}%' for x in value['operating_points'].values()))
        results.append(row)
        save_json(OUTPUT / f'{family}_{fold}.json', row)
    save_json(OUTPUT / 'results.json', {'results': results, 'exploratory': True,
                                       'original_artifacts_changed': False, 'new_inference': False})
    with (OUTPUT / 'comparison.csv').open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    save_json(OUTPUT / 'complete.json', {'folds': 4, 'models': len(FAMILIES), 'methods': 4, 'operating_rows': len(flat),
                                        'results_sha256': checkpoint_digest(OUTPUT / 'results.json')})


if __name__ == '__main__':
    main()
