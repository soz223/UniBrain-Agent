"""Read-only screening of saved validation supervision trajectories."""

import math
from datetime import datetime, timezone


METRICS = ('segmentation_loss', 'tissue_dice', 'diagnostic_target_foreground_fraction',
           'diagnostic_affine_determinant', 'diagnostic_target_subject_dice',
           'diagnostic_subject_foreground_ce', 'diagnostic_foreground_outside_fraction',
           'diagnostic_tissue_1_dice', 'diagnostic_tissue_2_dice', 'diagnostic_tissue_3_dice')
THRESHOLDS = {'loss_relative_drop': .1, 'foreground_relative_drop': .1, 'dice_absolute_drop': .02}


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def series(report):
    rows, seen = [], set()
    for row in report.get('history', []):
        epoch, values = row.get('epoch'), row.get('validation')
        if type(epoch) is not int or epoch < 1 or epoch in seen or not isinstance(values, dict):
            raise ValueError('Unique positive epochs and saved validation metrics are required')
        seen.add(epoch)
        rows.append({'epoch': epoch, 'metrics': {key: values[key] for key in METRICS if number(values.get(key))}})
    return sorted(rows, key=lambda row: row['epoch'])


def changes(before, after):
    result = {}
    for key in METRICS:
        a, b = before.get(key), after.get(key)
        if number(a) and number(b):
            result[key] = {'before': a, 'after': b, 'delta': b - a,
                           'relative_change': (b - a) / abs(a) if a else None}
    return result


def flags(delta):
    loss = delta.get('segmentation_loss', {}).get('relative_change')
    volume = delta.get('diagnostic_target_foreground_fraction', {}).get('relative_change')
    dice = delta.get('tissue_dice', {}).get('delta')
    if loss is None or dice is None or loss > -THRESHOLDS['loss_relative_drop'] or dice > -THRESHOLDS['dice_absolute_drop']:
        return []
    return ['moving_target_shrinkage_risk'] if volume is not None and volume <= -THRESHOLDS['foreground_relative_drop'] else ['segmentation_loss_dice_discordance']


def correlations(rows):
    result = {}
    for key in METRICS[1:]:
        values = []
        for left, right in zip(rows, rows[1:]):
            if right['epoch'] != left['epoch'] + 1:
                continue
            delta = changes(left['metrics'], right['metrics'])
            if key in delta and 'segmentation_loss' in delta:
                values.append((delta['segmentation_loss']['delta'], delta[key]['delta']))
        value = None
        if len(values) >= 3:
            x, y = zip(*values)
            dx, dy = [v - sum(x) / len(x) for v in x], [v - sum(y) / len(y) for v in y]
            denominator = math.sqrt(sum(v * v for v in dx) * sum(v * v for v in dy))
            if denominator:
                value = sum(a * b for a, b in zip(dx, dy)) / denominator
        result[key] = {'consecutive_epoch_changes': len(values), 'pearson_r_of_changes': value}
    return result


def trajectory(report, window):
    all_rows = series(report)
    rows = all_rows[-window:]
    transitions = []
    for left, right in zip(rows, rows[1:]):
        delta = changes(left['metrics'], right['metrics'])
        transitions.append({'from_epoch': left['epoch'], 'to_epoch': right['epoch'],
                            'consecutive': right['epoch'] == left['epoch'] + 1,
                            'changes': delta, 'flags': flags(delta)})
    endpoint = changes(rows[0]['metrics'], rows[-1]['metrics']) if len(rows) >= 2 else {}
    issues = sorted(set(flags(endpoint)).union(*(row['flags'] for row in transitions)))
    return {'saved_validation_epochs': len(all_rows), 'selected_epochs': rows,
            'transitions': transitions, 'window_change': endpoint, 'issues': issues,
            'correlations': correlations(rows),
            'status': 'descriptive_only' if len(rows) >= 2 else 'insufficient_longitudinal_evidence',
            'missing_latest_metrics': [key for key in METRICS if not rows or key not in rows[-1]['metrics']]}


def analyze(report, reference=None, window=5):
    if type(window) is not int or window < 2:
        raise ValueError('A window of at least two saved epochs is required')
    config = report.get('config', {})
    runs = {'current': trajectory(report, window)}
    comparison = None
    if reference is not None:
        other = reference.get('config', {})
        hashes = report.get('audit', {}).get('data_hashes')
        if (not hashes or hashes != reference.get('audit', {}).get('data_hashes')
                or any(config.get(key) is None or config.get(key) != other.get(key) for key in ('dataset', 'fold', 'seed'))):
            raise ValueError('A cross-run comparison requires matching dataset, fold, seed and data fingerprints')
        runs['reference'] = trajectory(reference, window)
        current, baseline = {row['epoch']: row for row in series(report)}, {row['epoch']: row for row in series(reference)}
        common = current.keys() & baseline.keys()
        if common:
            epoch = max(common)
            delta = changes(baseline[epoch]['metrics'], current[epoch]['metrics'])
            comparison = {'epoch': epoch, 'direction': 'current minus reference', 'changes': delta,
                          'flags': ['cross_run_supervision_discordance'] if flags(delta) else [],
                          'scope': 'Matched-epoch cross-run co-occurrence, not a longitudinal trend or a causal comparison'}
    issues = sorted(set().union(*(run['issues'] for run in runs.values()), comparison['flags'] if comparison else []))
    return {'supervision_trends': {'updated_at': datetime.now(timezone.utc).isoformat(),
            'dataset': config.get('dataset'), 'fold': config.get('fold'), 'runs': runs,
            'matched_epoch_comparison': comparison, 'issues': issues, 'thresholds': THRESHOLDS,
            'automatic_changes_applied': False,
            'scope': 'Saved validation aggregates only; no checkpoint, image, test evaluation or optimizer access',
            'boundary': 'Screening thresholds are heuristic, not acceptance criteria. Correlations use consecutive epoch changes and require three pairs; they are descriptive, with no significance claim. Shrinkage can reflect useful registration or a changing supervision target. Determinant alone is not anatomical validity. Reference-mask validity and cohort membership must remain fixed. No causal diagnosis or automatic repair.'}}
