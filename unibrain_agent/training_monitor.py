"""Read bounded, aggregate training telemetry without loading model checkpoints."""

import json
import math
import re
import statistics
from datetime import datetime, timezone
from pathlib import Path


TASKS = ('extraction', 'registration', 'segmentation', 'classification')
MAX_ROWS = 128
MAX_BYTES = 4 * 1024 * 1024


def number(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else None


def numeric_map(value, keys=TASKS):
    return {key: number(value[key]) for key in keys if isinstance(value, dict) and key in value}


def matrix(value):
    if not isinstance(value, list) or len(value) != 4 or any(not isinstance(row, list) or len(row) != 4 for row in value):
        return None
    return [[number(item) for item in row] for row in value]


def policy_record(value):
    if not isinstance(value, dict):
        return None
    result = {key: numeric_map(value.get(key, {})) for key in
              ('weights', 'task_losses', 'base_weights', 'actions', 'gradient_norms', 'raw_gradient_norms', 'gradient_scales',
               'action_logits', 'actor_objectives', 'critic_td_losses')}
    for key in ('gram', 'raw_gram', 'cosine_similarity'):
        result[key] = matrix(value.get(key))
    result.update({key: number(value.get(key)) for key in
                   ('reward', 'policy_updates', 'actor_optimizer_steps', 'critic_optimizer_steps', 'replay_size',
                    'model_steps', 'trust_radius', 'accepted_action_fraction', 'noise_scale', 'gradient_parameter_tensors', 'gradient_parameter_elements', 'action_bound')})
    result['reward_terms'] = numeric_map(value.get('reward_terms'),
                                       ('training_loss_improvement', 'same_subject_improvement', 'cross_subject_improvement',
                                        'classification_advantage', 'baseline_classification_loss', 'agent_classification_loss',
                                        'gradient_norm_penalty', 'gradient_penalty_weight'))
    choices = {'profile': ('paper_core', 'unibrain_anchored'), 'gradient_scope': ('all_trainable_parameters', 'recorded_probe_parameters'),
               'gradient_normalization': ('l2', 'bounded_l2', 'anchored', 'none'), 'critic_action_space': ('raw_logits',),
               'update_order': ('model_then_policy',), 'noise_type': ('ornstein_uhlenbeck',),
               'weight_rule': ('softmax_div_gradient_scale', 'original_weights_with_guarded_residual'),
               'reward_scope': ('same_training_subject_before_after_update', 'other_training_subject_before_after_update',
                                'other_training_subject_agent_vs_original_classification')}
    for key, allowed in choices.items():
        result[key] = value.get(key) if value.get(key) in allowed else None
    result['gradient_scope'] = result['gradient_scope'] or 'recorded_probe_parameters'
    result['model_step_completed'] = value.get('model_step_completed') is True
    result['validation_used'] = False if (value.get('reward_terms') or {}).get('validation_used') is False else None
    observations = value.get('observations')
    if isinstance(observations, dict):
        result['observations'] = {task: [number(x) for x in observations[task]] for task in TASKS
                                  if isinstance(observations.get(task), list) and len(observations[task]) == 5}
    return result


def objective_record(value):
    if not isinstance(value, dict):
        return None
    result = {key: value[key] for key in ('status', 'step', 'total', 'reconstructed_total') if key in value}
    fields = {'stages': ('id', 'name', 'method', 'loss_ids', 'branch'),
              'terms': ('id', 'name', 'definition', 'weight', 'value', 'requires_grad'),
              'modules': ('id', 'name'), 'connections': ('loss', 'module', 'status')}
    for key, allowed in fields.items():
        result[key] = [{field: item[field] for field in allowed if field in item}
                       for item in value.get(key, [])[:64] if isinstance(item, dict)]
    return result


def paper_layout(packet):
    if packet is None:
        return None
    for stage in packet.get('stages', []):
        if stage['id'] == 'parcellation':
            stage['method'] = 'Inverse affine, trilinear atlas'
    packet['forward_edges'] = [['input', 'extraction'], ['input', 'segmentation'], ['input', 'graph'],
                               ['extraction', 'registration'], ['registration', 'parcellation'],
                               ['parcellation', 'graph'], ['graph', 'classification']]
    packet['layout_source'] = 'PaperUniBrain.forward; template inputs omitted from schematic'
    return packet


def tail_records(path):
    if not path.is_file():
        return []
    with path.open('rb') as stream:
        stream.seek(0, 2)
        start = max(0, stream.tell() - MAX_BYTES)
        stream.seek(start)
        if start:
            stream.readline()
        lines = stream.read(MAX_BYTES).splitlines()
    rows = []
    for line in lines[-MAX_ROWS - 1:]:
        try:
            row = json.loads(line)
            if isinstance(row, dict) and number(row.get('step')) is not None:
                rows.append(row)
        except (ValueError, UnicodeDecodeError):
            continue
    return rows[-MAX_ROWS:]


def timestamp(value):
    return datetime.fromtimestamp(value, timezone.utc).isoformat()


def health_record(folder):
    def read(name):
        try:
            return json.loads((folder / name).read_text(encoding='utf-8'))
        except (OSError, ValueError):
            return {}
    health, supervisor = read('health.json'), read('supervisor.json')
    diagnosis = read('training_diagnosis.json')
    if not health and not supervisor:
        return None
    last = health.get('last_recovery', {})
    allowed = {'ext_net', 'reg_net', 'feature_net', 'gnn_pred', 'classification_to_input',
               'ext_net:total', 'reg_net:total', 'feature_net:total', 'gnn_pred:total'}
    return {'phase': health.get('phase') if health.get('phase') in ('training', 'validation') else None,
            'diagnosis': {'epoch': number(diagnosis.get('epoch')),
                          'warnings': [value for value in diagnosis.get('warnings', []) if value in
                                       ('training_validation_gap', 'five_validation_epochs_near_chance')],
                          'targets': {name: {**numeric_map(value, ('target', 'observed')), 'met': value.get('met')}
                                      for name, value in diagnosis.get('targets', {}).items() if name in
                                      ('brain_dice', 'brain_jaccard', 'tissue_dice', 'tissue_jaccard', 'atlas_dice',
                                       'atlas_jaccard', 'registration_mi', 'registration_cc', 'accuracy', 'auc')}},
            **numeric_map(health, ('step', 'epoch', 'recovery_count', 'completed_subjects', 'total_subjects')),
            'last_recovery': {'step': number(last.get('step')), 'paths': [p for p in last.get('paths', []) if p in allowed],
                              'optimizer_modified': False if last.get('optimizer_modified') is False else None},
            'supervisor': {'status': supervisor.get('status') if supervisor.get('status') in
                          ('starting', 'running', 'waiting_for_gpu', 'waiting_for_turn', 'checkpointing', 'recovering', 'complete', 'budget_exhausted', 'stopped', 'needs_attention') else None,
                          **numeric_map(supervisor, ('restarts', 'max_restarts', 'heartbeat_age_seconds')),
                          'updated_at': supervisor.get('updated_at')}}


def agent_state(folder, report, updates):
    """Separate recorded policy learning, probe eligibility, and recovery artifacts."""
    coordination = report.get('coordination') or {}
    latest = next((row for row in reversed(updates) if isinstance(row.get('gradient_policy'), dict)), {})
    if (report.get('config', {}).get('coordination') != 'taskforce'
            and coordination.get('mode') != 'taskforce' and not latest):
        return None
    policy, source = coordination, 'report.json'
    if latest and (number(latest.get('step')) or 0) >= (number(report.get('steps')) or 0):
        policy, source = latest['gradient_policy'], 'updates.jsonl'
    count = number(policy.get('policy_updates'))
    count = int(count) if count is not None and count >= 0 and int(count) == count else None
    history = [row for row in report.get('history', []) if isinstance(row, dict) and 'training_probe' in row]
    row = history[-1] if history else {}
    probe = numeric_map(row.get('training_probe'), ('classification_loss', 'predicted_positive_fraction'))
    qualified = None
    if len(probe) == 2 and all(value is not None for value in probe.values()):
        from .training_stability import stable_probe
        qualified = stable_probe(probe)
    stable = Path(folder) / 'stable.pt'
    return {'policy_learning': 'unreported' if count is None else 'updates_recorded' if count else 'no_updates_recorded',
            'policy_updates': count, 'policy_counter_source': source,
            'latest_training_probe': {'epoch': number(row.get('epoch')), 'qualified': qualified,
                                     'metrics': probe, 'scope': 'training_subjects'},
            'stable_checkpoint': {'present': stable.is_file(), 'contents_verified': False},
            'current_model_stability': 'not_established',
            'qualification_source': 'latest_recorded_training_probe',
            'bootstrap_report_is_authoritative': False}


def snapshot(folder, identifier, label=None):
    folder = Path(folder)
    mirror = folder / 'snapshot.json'
    if mirror.is_file():
        packet = json.loads(mirror.read_text(encoding='utf-8'))
        packet.update(id=identifier, label=label or identifier)
        return packet
    report_path, updates_path = folder / 'report.json', folder / 'updates.jsonl'
    try:
        report = json.loads(report_path.read_text(encoding='utf-8')) if report_path.is_file() else {}
    except (ValueError, UnicodeDecodeError):
        report = {}
    rows = tail_records(updates_path)
    history = [{**numeric_map(row, ('step', 'epoch', 'total_loss', 'weighted_loss')),
                'losses': numeric_map(row.get('losses')), 'gradient_policy': policy_record(row.get('gradient_policy')),
                'objective': objective_record(row.get('objective'))} for row in rows]
    config = report.get('config', {})
    if config.get('paper_original'):
        for row in history:
            row['objective'] = paper_layout(row['objective'])
    metric_keys = ('accuracy', 'balanced_accuracy', 'auc', 'brain_dice', 'tissue_dice', 'atlas_dice', 'registration_dice',
                   'brain_jaccard', 'tissue_jaccard', 'atlas_jaccard', 'registration_mi', 'registration_cc',
                   'classification_loss', 'probability_std', 'predicted_positive_fraction')
    validation = [{**numeric_map(row, ('epoch',)), 'validation': numeric_map(row.get('validation'), metric_keys),
                   'training_probe': numeric_map(row.get('training_probe'), metric_keys)}
                  for row in report.get('history', [])[-1000:]]
    files = [path for path in (report_path, updates_path) if path.is_file()]
    return {'id': identifier, 'label': label or identifier, 'source': 'training_files',
            'health': health_record(folder),
            'agent_state': agent_state(folder, report, rows),
            'reported_status': report.get('status', 'no_records'),
            'stop_reason': report.get('stop_reason') if report.get('stop_reason') in
                           ('wall_time_budget', 'step_budget', 'termination_signal', 'validation_patience') else None,
            'training_probe_size': number(report.get('training_probe', {}).get('size')),
            'dataset': config.get('dataset') if config.get('dataset') in ('abide', 'adhd', 'hcp', 'abcd', 'aomic') else None,
            'fold': number(config.get('fold')), 'epochs': number(config.get('epochs')),
            'paper_original': config.get('paper_original') is True,
            'coordination': 'taskforce' if config.get('coordination') == 'taskforce' else 'none',
            'selection': {key: report.get('selection', {}).get(key) for key in ('metric', 'best_epoch')},
            'best_validation': numeric_map(report.get('best_validation'), metric_keys),
            'test': numeric_map(report.get('test', {}).get('metrics'), metric_keys),
            'family_disjoint_verified': report.get('audit', {}).get('cohort', {}).get('family_disjoint_verified'),
            'observed_at': timestamp(max(path.stat().st_mtime for path in files)) if files else None,
            'captured_at': datetime.now(timezone.utc).isoformat(), 'history': history, 'validation': validation}


class TrainingMonitor:
    def __init__(self, entries=None, base=None):
        if entries is None:
            from .paths import LOCAL, CONFIG
            entries, base = LOCAL.get('training_runs', {}), CONFIG.parent
        self.entries = entries
        self.base = Path(base or '.')

    def listing(self):
        return [{'id': key, 'label': value.get('label', key) if isinstance(value, dict) else key}
                for key, value in self.entries.items() if re.fullmatch(r'[A-Za-z0-9_]+', key)]

    def experiments(self):
        groups = {}
        for run in self.listing():
            value = self.entries[run['id']]
            meta = value.get('experiment', {}) if isinstance(value, dict) else {}
            key = meta.get('id', run['id'])
            if not re.fullmatch(r'[A-Za-z0-9_]+', key):
                continue
            group = groups.setdefault(key, {'id': key, 'label': meta.get('label', run['label']),
                'expected_folds': meta.get('expected_folds', 1), 'server': meta.get('server', 'Configured backend'),
                'protocol': meta.get('protocol', 'Not specified'), 'runs': []})
            group['runs'].append(run['id'])
        return list(groups.values())

    def experiment(self, identifier):
        entry = next((item for item in self.experiments() if item['id'] == identifier), None)
        if entry is None:
            raise ValueError('Unknown experiment')
        folds = []
        for run in entry['runs']:
            packet = self.read(run)
            settings = self.entries[run]
            meta = settings.get('experiment', {}) if isinstance(settings, dict) else {}
            folds.append({'run': run, 'fold': packet.get('fold') or meta.get('fold'),
                'status': packet.get('reported_status'), 'health': packet.get('health'),
                'epoch': packet.get('validation', [{}])[-1].get('epoch') if packet.get('validation') else 0,
                'epochs': packet.get('epochs'), 'selection': packet.get('selection', {}),
                'validation': packet.get('best_validation', {}), 'test': packet.get('test', {}),
                'family_disjoint_verified': packet.get('family_disjoint_verified'),
                'observed_at': packet.get('observed_at'),
                'source': meta.get('source', settings.get('path') if isinstance(settings, dict) else settings)})
        complete = [item for item in folds if item['status'] == 'complete']
        summaries = {}
        for split in ('validation', 'test'):
            summaries[split] = {}
            for metric in ('auc', 'accuracy', 'brain_dice', 'tissue_dice', 'atlas_dice', 'registration_mi', 'registration_cc'):
                values = [item[split][metric] for item in complete if number(item[split].get(metric)) is not None]
                summaries[split][metric] = {'n': len(values), 'mean': statistics.mean(values) if values else None,
                    'std': statistics.stdev(values) if len(values) > 1 else None,
                    'variance': statistics.variance(values) if len(values) > 1 else None}
        return {**entry, 'folds': sorted(folds, key=lambda item: item['fold'] or 0), 'summary': summaries,
                'completed_folds': len(complete), 'aggregation': 'Completed folds only; sample SD and variance (ddof=1).',
                'selection_scope': 'Validation metrics belong to each validation-selected checkpoint. Test is shown only when recorded.'}

    def read(self, identifier):
        if not re.fullmatch(r'[A-Za-z0-9_]+', identifier) or identifier not in self.entries:
            raise ValueError('Unknown monitored run')
        value = self.entries[identifier]
        path = Path(value['path'] if isinstance(value, dict) else value).expanduser()
        path = path if path.is_absolute() else self.base / path
        return snapshot(path.resolve(), identifier, value.get('label') if isinstance(value, dict) else None)
