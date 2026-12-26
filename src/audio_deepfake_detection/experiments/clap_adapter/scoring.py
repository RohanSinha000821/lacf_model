"""Fixed label-free score transforms; calibration always uses source labels only."""
import numpy as np
from audio_deepfake_detection.metrics import calibrate_apcer_thresholds, compute_eer, compute_auroc

METHODS = ('raw', 'zscore', 'median_iqr', 'percentile')


def transform(scores, method):
    """Fit separately to each unlabeled domain, never to either class alone."""
    x = np.asarray(scores, dtype=np.float64)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError('Expected finite nonempty scalar scores')
    if method == 'raw':
        return x.copy(), {'kind': 'identity'}
    if method == 'zscore':
        center, scale = float(np.mean(x)), float(np.std(x))
    elif method == 'median_iqr':
        low, center, high = np.quantile(x, [.25, .5, .75])
        center, scale = float(center), float(high - low)
    elif method == 'percentile':
        # Midranks give identical transformed values to tied BF16 scores.
        ordered = np.sort(x)
        mapped = (np.searchsorted(ordered, x, side='left') +
                  np.searchsorted(ordered, x, side='right')) / (2.0 * len(x))
        return mapped, {'kind': 'within-domain empirical CDF midrank', 'records': len(x)}
    else:
        raise ValueError('Unknown predeclared score transform')
    if not np.isfinite(scale) or scale <= 1e-12:
        raise ValueError('Degenerate normalization scale; no fallback')
    return (x - center) / scale, {'center': center, 'scale': scale, 'records': len(x)}


def compare(source, labels, scores, method):
    """Labels enter threshold calibration and final metrics, never normalization."""
    transformed, stats = {}, {}
    for domain, (y, s) in source.items():
        transformed[domain], stats[domain] = transform(s, method)
    pooled_y = np.concatenate([np.asarray(y) for y, _ in source.values()])
    pooled_s = np.concatenate(list(transformed.values()))
    thresholds = calibrate_apcer_thresholds(pooled_y, pooled_s)
    target, target_stats = transform(scores, method)
    y = np.asarray(labels)
    if set(np.unique(y)) != {0, 1} or len(y) != len(target):
        raise ValueError('Expected equal-length binary labels containing both classes')
    points = {}
    for rate, threshold in thresholds.items():
        apcer = float(np.mean(target[y == 1] < threshold))
        bpcer = float(np.mean(target[y == 0] >= threshold))
        points[rate] = {'apcer': apcer, 'bpcer': bpcer, 'acer': (apcer + bpcer) / 2}
    return {'thresholds': thresholds, 'source_stats': stats, 'target_stats': target_stats,
            'operating_points': points, 'eer': compute_eer(y, target), 'auroc': compute_auroc(y, target),
            'transductive': method != 'raw'}
