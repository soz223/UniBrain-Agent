"""Inspect campaign progress without loading checkpoints or exporting case records."""

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from unibrain_agent.training_monitor import agent_state

METRICS = ('auc', 'accuracy', 'balanced_accuracy', 'macro_f1', 'sensitivity', 'specificity',
           'brain_dice', 'brain_jaccard', 'tissue_dice', 'tissue_jaccard', 'atlas_dice', 'atlas_jaccard',
           'registration_dice', 'registration_mi', 'registration_cc', 'reference_loss',
           'extraction_loss', 'segmentation_loss', 'registration_loss', 'classification_loss')


def read(path, errors):
    try:
        value = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(value, dict):
            raise ValueError('Expected an object')
        return value
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        errors.append({'source': path.name, 'kind': 'unreadable_or_invalid_json'})
        return {}


def latest_update(path):
    try:
        with path.open('rb') as stream:
            stream.seek(0, 2)
            stream.seek(max(0, stream.tell() - 262144))
            lines = stream.read().splitlines()
    except FileNotFoundError:
        return {}
    for line in reversed(lines):
        try:
            value = json.loads(line)
        except (ValueError, UnicodeDecodeError):
            continue
        if isinstance(value, dict) and isinstance(value.get('step'), int):
            return value
    return {}


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def metrics(values):
    return {name: values[name] for name in METRICS if number(values.get(name))}


def error_kind(value):
    text = str(value).lower()
    for terms, kind in ((('gpu is occupied', 'gpu occupied'), 'gpu_unavailable'),
                        (('retired dataset', 'not approved', 'validation is not complete'), 'dataset_not_approved'),
                        (('out of memory',), 'out_of_memory'), (('gradient',), 'gradient_failure'),
                        (('nonfinite', 'nan'), 'numerical_failure'),
                        (('release mismatch', 'identity', 'checksum'), 'provenance_mismatch'),
                        (('stall',), 'worker_stall')):
        if any(term in text for term in terms):
            return kind
    return 'recorded_error'


def process_matches(pid, script, artifact):
    if not isinstance(pid, int) or pid <= 0:
        return False
    if not sys.platform.startswith('linux'):
        return None
    process = Path('/proc') / str(pid)
    try:
        args = (process / 'cmdline').read_bytes().decode(errors='replace').split('\0')
        if not any(Path(arg).name == script for arg in args if arg):
            return False
        cwd = (process / 'cwd').resolve(strict=True)
        return any((cwd / arg).resolve() == artifact.resolve() for arg in args if arg and not arg.startswith('-'))
    except FileNotFoundError:
        return False
    except OSError:
        return None


def lock_pid(path):
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return None


def run_snapshot(job, pair, queue, campaign_alive):
    folder = Path(job['output'])
    errors = []
    report = read(folder / 'report.json', errors)
    health = read(folder / 'health.json', errors)
    supervisor = read(folder / 'supervisor.json', errors)
    update = latest_update(folder / 'updates.jsonl')
    for source, record in (('report.json', report), ('supervisor.json', supervisor)):
        if record.get('error'):
            errors.append({'source': source, 'kind': error_kind(record['error'])})
    steps = int(update.get('step', report.get('steps', 0)) or 0)
    target = pair['epochs'] * pair['steps_per_epoch']
    pid = supervisor.get('worker_pid')
    if queue.get('active') == job['name'] and queue.get('worker_pid'):
        pid = queue['worker_pid']
    alive = process_matches(pid, 'train_replacement.py', folder)
    finished = report.get('status') == 'complete' and steps >= target
    if alive:
        status = 'validating' if health.get('phase') == 'validation' else 'running'
    elif finished:
        status = 'complete'
    elif campaign_alive and (supervisor.get('status') == 'waiting_for_gpu'
                            or queue.get('active') == job['name'] and queue.get('status') == 'waiting_for_gpu'):
        status = 'waiting_for_gpu'
    elif errors or report.get('status') == 'failed' or supervisor.get('status') == 'needs_attention':
        status = 'needs_attention'
    elif not steps:
        status = 'not_started'
    elif campaign_alive:
        status = 'waiting_for_turn'
    else:
        status = 'inactive' if campaign_alive is False and alive is False else 'liveness_unverified'
    history = [row for row in report.get('history', []) if isinstance(row.get('validation'), dict)]
    latest = history[-1] if history else {}
    selection = report.get('selection', {})
    observed = [row for row in history if number(row['validation'].get('auc'))]
    best_auc = max(observed, key=lambda row: row['validation']['auc']) if observed else {}
    gradient = report.get('gradient_verification', {})
    recent_gradient = update.get('gradient_verification') or {}
    files = [folder / name for name in ('report.json', 'health.json', 'updates.jsonl')]
    times = [path.stat().st_mtime for path in files if path.exists()]
    agent = agent_state(folder, report, [update])
    return {'dataset': pair['dataset'], 'fold': pair['fold'], 'arm': job['name'], 'status': status,
        'worker_alive': alive, 'steps': steps, 'target_steps': target,
        'epoch': max(int(record.get('epoch', 0) or 0) for record in (health, update, latest)),
        'target_epochs': pair['epochs'], 'completed_fold': finished,
        'artifact_updated_at': datetime.fromtimestamp(max(times), timezone.utc).isoformat() if times else None,
        'latest_losses': {key: value for key, value in update.get('losses', {}).items()
                          if key in ('extraction', 'registration', 'segmentation', 'classification', 'parcellation') and number(value)},
        'latest_validation': {'epoch': latest.get('epoch'), 'metrics': metrics(latest.get('validation', {}))},
        'best_validation': {'epoch': selection.get('best_epoch'), 'selection_metric': selection.get('metric'),
                            'metrics': metrics(report.get('best_validation', {}))},
        'highest_observed_validation_auc': {'epoch': best_auc.get('epoch'), 'auc': best_auc.get('validation', {}).get('auc')},
        'test_metrics': metrics(report.get('test', {}).get('metrics', {})),
        'gradient_verification': {'enabled': gradient.get('enabled'), 'report_verified_steps': gradient.get('verified_steps'),
                                 'latest_verified_update': update.get('step') if recent_gradient else None},
        'validation_progress': {key: health[key] for key in ('completed_subjects', 'total_subjects')
                                if health.get('phase') == 'validation' and isinstance(health.get(key), int)},
        'policy_updates': agent['policy_updates'] if agent else 0, 'agent_state': agent,
        'errors': errors}


def aggregate(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row['dataset'], row['arm']), []).append(row)
    result = []
    for (dataset, arm), members in sorted(groups.items()):
        complete = [row for row in members if row['completed_fold']]
        summary = {'dataset': dataset, 'arm': arm, 'n_complete': len(complete), 'n_planned': len(members),
                   'scope': 'completed_folds_only', 'best_validation': {}, 'test': {}}
        for field, selector in (('best_validation', lambda row: row['best_validation']['metrics']),
                                ('test', lambda row: row['test_metrics'])):
            for metric in METRICS:
                values = [selector(row)[metric] for row in complete if metric in selector(row)]
                if values:
                    summary[field][metric] = {'n': len(values), 'mean': statistics.mean(values),
                                             'sd': statistics.stdev(values) if len(values) > 1 else None}
        result.append(summary)
    return result


def snapshot(path, root=None):
    path = Path(path).resolve()
    root = Path(root).resolve() if root is not None else path.parent
    if root not in path.parents:
        raise ValueError('Campaign must remain inside the trusted root')
    errors = []
    spec = read(path, errors)
    state = read(path.parent / 'campaign_status.json', errors)
    alive = process_matches(lock_pid(path.parent / 'campaign.lock'), 'run_prepared_campaign.py', path)
    rows = []
    for relative in spec.get('pairs', []):
        manifest = (path.parent / relative).resolve()
        if root not in manifest.parents:
            raise ValueError('Pair manifest must remain inside the trusted root')
        pair = read(manifest, errors)
        queue = read(manifest.parent / 'queue.json', errors)
        if queue.get('error'):
            errors.append({'source': 'queue.json', 'kind': error_kind(queue['error'])})
        for job in pair.get('jobs', []):
            if root not in Path(job['output']).resolve().parents:
                raise ValueError('Run output must remain inside the trusted root')
            rows.append(run_snapshot(job, pair, queue, alive))
    if state.get('error'):
        errors.append({'source': 'campaign_status.json', 'kind': error_kind(state['error'])})
    active_workers = sum(row['worker_alive'] is True for row in rows)
    status = ('complete' if rows and all(row['completed_fold'] for row in rows)
              else 'running' if alive or active_workers else 'inactive' if alive is False else 'liveness_unverified')
    return {'checked_at': datetime.now(timezone.utc).isoformat(), 'status': status,
            'recorded_status': state.get('status'), 'scheduler_alive': alive, 'target_epochs': spec.get('epochs'),
            'active_workers': active_workers,
            'excluded_datasets': sorted(spec.get('excluded', {})),
            'runs': rows, 'completed_fold_summary': aggregate(rows), 'errors': errors,
            'privacy': 'Aggregate metrics only; no subject identifiers, filesystem paths, or raw error text.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('campaign', type=Path)
    parser.add_argument('--root', type=Path, help='Trusted common experiment root for lane manifests')
    args = parser.parse_args()
    print(json.dumps(snapshot(args.campaign, args.root), indent=2, allow_nan=False))
