"""Read an allowlisted batch of UniBrain scalars, locally or over SSH."""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

TASKS = ('classification', 'extraction', 'registration', 'segmentation', 'parcellation', 'regularization')
METRICS = ('auc', 'accuracy', 'balanced_accuracy', 'macro_f1', 'sensitivity', 'specificity',
           'brain_dice', 'brain_jaccard', 'tissue_dice', 'tissue_jaccard', 'atlas_dice',
           'atlas_jaccard', 'registration_mi', 'registration_cc', 'reference_loss',
           *(task + '_loss' for task in TASKS))


def quality_status(report):
    try:
        from unibrain_agent.supervision_trends import trajectory
    except ModuleNotFoundError as error:
        if error.name not in ('unibrain_agent', 'unibrain_agent.supervision_trends'):
            raise
        return {'status': 'unavailable', 'issues': [], 'source': 'screening_module_unavailable'}
    try:
        result = trajectory(report, 5)
    except ValueError:
        return {'status': 'invalid_history', 'issues': [], 'source': 'validation_history_invalid'}
    rows = result['selected_epochs']
    if len(rows) < 2:
        status = 'insufficient_history'
    elif result['missing_latest_metrics'] and not result['issues']:
        status = 'insufficient_metrics'
    else:
        status = 'review_recommended' if result['issues'] else 'no_flags_in_window'
    return {'status': status, 'issues': result['issues'], 'source': 'saved_validation_screening',
            'epoch': rows[-1]['epoch'] if rows else None, 'window_epochs': len(rows),
            'missing_metrics': result['missing_latest_metrics']}


def scalars(values, keys, prefix):
    return {prefix + key: values[key] for key in keys
            if type(values.get(key)) in (int, float) and math.isfinite(values[key])}


def read_json(path):
    try:
        value = json.loads(path.read_text())
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def worker_alive(pid, folder, proc_root=None):
    proc_root = Path('/proc') if proc_root is None else Path(proc_root)
    if not sys.platform.startswith('linux') or not proc_root.is_dir():
        return None
    if type(pid) is not int or pid <= 0:
        return False
    process = proc_root / str(pid)
    try:
        args = (process / 'cmdline').read_bytes().decode(errors='replace').split('\0')
        cwd = (process / 'cwd').resolve(strict=True)
        if not any(Path(arg).name == 'train_replacement.py' for arg in args if arg):
            return False
        return '--output' in args and (cwd / args[args.index('--output') + 1]).resolve() == folder.resolve()
    except (FileNotFoundError, IndexError):
        return False
    except OSError:
        return None


def execution_status(folder, report, verify_process=True):
    supervisor = read_json(folder / 'supervisor.json')
    health = read_json(folder / 'health.json')
    alive = worker_alive(supervisor.get('worker_pid'), folder) if verify_process else None
    recorded = supervisor.get('status')
    if alive is True:
        status = 'validating' if health.get('phase') == 'validation' else 'training'
        source = 'verified_worker_process'
    elif report.get('status') == 'failed' or recorded == 'needs_attention':
        status, source = 'needs_attention', 'saved_diagnostics'
    elif recorded in ('waiting_for_turn', 'waiting_for_gpu', 'stopped', 'recovering'):
        status, source = recorded, 'supervisor_record'
    elif report.get('status') == 'complete':
        status, source = 'complete', 'saved_report'
    else:
        status, source = ('inactive' if alive is False else 'unverified'), 'worker_process_check'
    return {'status': status, 'source': source, 'worker_alive': alive}


def validation_event(row):
    return {'epoch': row['epoch'], **scalars(row.get('validation', {}), METRICS, 'val/'),
            **scalars(row.get('training_probe', {}), METRICS, 'probe/')}


def read_batch(folder, offset, previous_step, previous_epoch, verify_process=True):
    report_path = folder / 'report.json'
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    events = []
    path = folder / 'updates.jsonl'
    if path.exists():
        with path.open('rb') as stream:
            stream.seek(offset if path.stat().st_size >= offset else 0)
            while len(events) < 1024:
                line = stream.readline()
                if not line.endswith(b'\n'):
                    break
                offset = stream.tell()
                row = json.loads(line)
                step = row.get('step', 0)
                if step <= previous_step or not row.get('losses'):
                    continue
                event = {'optimizer_step': step, **scalars(row['losses'], TASKS, 'train/')}
                event.update(scalars(row, ('total_loss',), 'train/'))
                policy = row.get('gradient_policy') or {}
                event.update(scalars(policy, ('reward', 'accepted_action_fraction', 'trust_radius',
                    'policy_updates', 'actor_optimizer_steps', 'critic_optimizer_steps', 'replay_size'), 'agent/'))
                event.update(scalars(policy.get('reward_terms', {}), ('classification_advantage',
                    'baseline_classification_loss', 'agent_classification_loss',
                    'same_subject_improvement', 'cross_subject_improvement'), 'agent/'))
                event.update(scalars(policy.get('weights', {}), TASKS, 'weight/'))
                events.append(event)
                previous_step = step
    for row in report.get('history', []):
        epoch = row['epoch']
        if epoch > previous_epoch:
            events.append(validation_event(row))
            previous_epoch = epoch
    latest = max(report.get('history', []), key=lambda row: row['epoch'], default=None)
    return {'events': events, 'cursor': [offset, previous_step, previous_epoch],
            'status': report.get('status'), 'ready': bool(report),
            'execution': execution_status(folder, report, verify_process),
            'quality': quality_status(report),
            'latest_validation': validation_event(latest) if latest else None,
            'more': path.exists() and offset < path.stat().st_size}


if __name__ == '__main__':
    print(json.dumps(read_batch(Path(sys.argv[1]), *map(int, sys.argv[2:5]),
                               verify_process='--shared-filesystem' not in sys.argv[5:])))
