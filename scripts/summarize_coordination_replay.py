"""Summarize matched numerical controls without inferring clinical performance."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re


BRANCHES = ('null', 'fixed', 'learned')
HASH_FIELDS = ('augmented_inputs_sha256', 'model_sha256', 'optimizer_sha256')


def summarize(report):
    if report.get('status') != 'complete' or report.get('input_checkpoint_unchanged') is not True:
        raise ValueError('A completed replay with a preserved input checkpoint is required')
    rows = report.get('records')
    if not isinstance(rows, list) or not rows:
        raise ValueError('Replay records are missing')
    indexed = {}
    for row in rows:
        repeat, branch = row.get('repeat'), row.get('branch')
        if type(repeat) is not int or repeat < 1 or branch not in BRANCHES:
            raise ValueError('Invalid repeat or branch')
        key = (repeat, branch)
        if key in indexed:
            raise ValueError('Duplicate repeat and branch')
        for field in HASH_FIELDS:
            if not re.fullmatch('[0-9a-f]{64}', str(row.get(field, ''))):
                raise ValueError('Missing or invalid state hash: ' + field)
        for field in ('reward', 'accepted_action_fraction'):
            value = row.get(field)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError('Nonfinite or missing measurement: ' + field)
        if not 0 <= row['accepted_action_fraction'] <= 1:
            raise ValueError('Invalid accepted action fraction')
        for field in ('weights', 'base_weights'):
            values = row.get(field)
            if not isinstance(values, dict) or not values or any(
                    type(v) not in (int, float) or not math.isfinite(v) for v in values.values()):
                raise ValueError('Missing or invalid coefficients')
        if row['weights'].keys() != row['base_weights'].keys():
            raise ValueError('Coefficient task sets differ')
        if branch == 'null' and row['weights'] != row['base_weights']:
            raise ValueError('Null control must use original coefficients')
        indexed[key] = row
    repeats = sorted({key[0] for key in indexed})
    if repeats != list(range(1, len(repeats) + 1)) or len(rows) != len(repeats) * len(BRANCHES):
        raise ValueError('Incomplete control matrix')
    matched = len({row['augmented_inputs_sha256'] for row in rows}) == 1
    branches = {}
    for branch in BRANCHES:
        group = [indexed[n, branch] for n in repeats]
        rewards = [row['reward'] for row in group]
        hashes = {field: len({row[field] for row in group}) == 1 for field in HASH_FIELDS}
        branches[branch] = {
            'repetitions': len(group),
            'state_hashes_equal': hashes,
            'coefficients_equal': all(row['weights'] == group[0]['weights'] for row in group),
            'reward_min': min(rewards), 'reward_max': max(rewards),
            'reward_range': max(rewards) - min(rewards),
            'nonbase_coefficient_repetitions': sum(row['weights'] != row['base_weights'] for row in group),
            'model_differs_from_null': sum(row['model_sha256'] != indexed[n, 'null']['model_sha256']
                                           for n, row in zip(repeats, group)),
            'adam_differs_from_null': sum(row['optimizer_sha256'] != indexed[n, 'null']['optimizer_sha256']
                                          for n, row in zip(repeats, group)),
            'accepted_fractions': [row['accepted_action_fraction'] for row in group],
        }
    checks = all(row.get('gradient_checks_passed') is True for row in rows)
    null_max = max(abs(indexed[n, 'null']['reward']) for n in repeats)
    conditions = {
        'unmatched_augmented_inputs': not matched,
        'failed_recorded_gradient_check': not checks,
        'nonzero_null_reward': null_max != 0,
        'state_drift': any(not all(b['state_hashes_equal'].values()) for b in branches.values()),
        'coefficient_drift': any(not b['coefficients_equal'] for b in branches.values()),
        'reward_drift': any(b['reward_range'] != 0 for b in branches.values()),
    }
    issues = [key for key, present in conditions.items() if present]
    status = 'review_required' if issues else (
        'insufficient_repeats' if len(repeats) < 2 else 'repeatable_on_observed_controls')
    return {
        'status': status, 'device': report.get('device'), 'repetitions': len(repeats),
        'matched_augmented_inputs': matched, 'recorded_gradient_checks_passed': checks,
        'branches': branches, 'issues': issues,
        'null_reward_max_abs': null_max,
        'performance_advantage_established': False,
        'boundary': 'Recorded same-state controls only. Hash changes establish intervention, not benefit. '
                    'CPU repeats cannot establish CUDA repeatability or population performance.',
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    raw = args.report.read_bytes()
    result = summarize(json.loads(raw))
    result['source_report_sha256'] = hashlib.sha256(raw).hexdigest()
    with args.output.open('x', encoding='utf-8') as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write('\n')
    print(json.dumps({'status': result['status'], 'repetitions': result['repetitions']}))


if __name__ == '__main__':
    main()
