"""Estimate campaign storage from file metadata and sampled update records."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil


CHECKPOINTS = ('last.pt', 'best.pt', 'stable.pt', 'stable_best.pt')


def inside(root, path):
    path = Path(path).resolve()
    if root not in path.parents:
        raise ValueError('Campaign inputs must remain inside the trusted root')
    return path


def update_sample(path, sample_bytes=4 * 1024 * 1024, full_scan=False):
    result = {'file_bytes': 0, 'allocated_bytes': 0, 'bytes_read': 0, 'sampled_update_records': 0, 'sampled_update_bytes': 0,
              'latest_logged_step': 0, 'max_record_bytes': 0, 'invalid_complete_records': 0,
              'other_records': 0, 'full_scan': full_scan, 'incomplete_last_record': False}
    if not path.exists():
        return result
    stat = path.stat()
    result['file_bytes'] = stat.st_size
    result['allocated_bytes'] = stat.st_blocks * 512 if hasattr(stat, 'st_blocks') else None
    with path.open('rb') as stream:
        if not full_scan and result['file_bytes'] > sample_bytes:
            stream.seek(result['file_bytes'] - sample_bytes)
            result['bytes_read'] += len(stream.readline(result['file_bytes'] - stream.tell()))
        while stream.tell() < result['file_bytes']:
            line = stream.readline(result['file_bytes'] - stream.tell())
            if not line:
                break
            result['bytes_read'] += len(line)
            if not line.endswith(b'\n'):
                result['incomplete_last_record'] = True
                continue
            try:
                value = json.loads(line)
            except (ValueError, UnicodeDecodeError):
                result['invalid_complete_records'] += 1
                continue
            if isinstance(value, dict) and type(value.get('step')) is int and isinstance(value.get('losses'), dict):
                result['sampled_update_records'] += 1
                result['sampled_update_bytes'] += len(line)
                result['latest_logged_step'] = max(result['latest_logged_step'], value['step'])
                result['max_record_bytes'] = max(result['max_record_bytes'], len(line))
            else:
                result['other_records'] += 1
    return result


def estimate(campaign, root=None, sample_bytes=4 * 1024 * 1024, full_scan=False):
    campaign = Path(campaign).resolve()
    root = Path(root).resolve() if root is not None else campaign.parent
    inside(root, campaign)
    if type(sample_bytes) is not int or sample_bytes < 4096:
        raise ValueError('Sample size must be at least 4096 bytes')
    spec = json.loads(campaign.read_text(encoding='utf-8'))
    disk = shutil.disk_usage(root)
    runs, profiles, checkpoint_profiles, unique, named_unique, errors = [], {}, {}, {}, {}, []
    devices = {root.stat().st_dev}
    for relative in spec['pairs']:
        manifest = inside(root, campaign.parent / relative)
        pair = json.loads(manifest.read_text(encoding='utf-8'))
        count, epochs = pair['steps_per_epoch'], pair['epochs']
        if type(count) is not int or type(epochs) is not int or min(count, epochs) < 1:
            raise ValueError('Positive audited train count and epoch budget are required')
        for job in pair['jobs']:
            folder = inside(root, manifest.parent / job['output'])
            arm = job['name']
            row = {'dataset': pair['dataset'], 'fold': pair['fold'], 'arm': arm,
                   'training_subjects': count, 'epochs': epochs, 'planned_updates': count * epochs,
                   'report_steps': None, 'completed_validation_epochs': 0, 'checkpoints': []}
            report = inside(root, folder / 'report.json')
            if report.exists():
                try:
                    value = json.loads(report.read_text(encoding='utf-8'))
                    row['report_steps'] = value.get('steps')
                    row['completed_validation_epochs'] = len(value.get('history', []))
                except (OSError, ValueError, TypeError, AttributeError):
                    errors.append({'dataset': pair['dataset'], 'fold': pair['fold'], 'arm': arm, 'kind': 'report_unreadable'})
            sample = update_sample(inside(root, folder / 'updates.jsonl'), sample_bytes, full_scan)
            row['updates_log'] = sample
            profile = profiles.setdefault(arm, {'records': 0, 'bytes': 0, 'max_record_bytes': 0})
            profile['records'] += sample['sampled_update_records']
            profile['bytes'] += sample['sampled_update_bytes']
            profile['max_record_bytes'] = max(profile['max_record_bytes'], sample['max_record_bytes'])
            if folder.exists():
                devices.add(folder.stat().st_dev)
                row['all_direct_files_logical_bytes'] = sum(path.stat().st_size for path in folder.iterdir() if path.is_file() and not path.is_symlink())
                for path in folder.glob('*.pt'):
                    path = inside(root, path)
                    stat = path.stat()
                    allocated = getattr(stat, 'st_blocks', (stat.st_size + 511) // 512) * 512
                    unique.setdefault((stat.st_dev, stat.st_ino), allocated)
                    row['checkpoints'].append({'name': path.name if path.name in CHECKPOINTS else 'other_checkpoint',
                                               'logical_bytes': stat.st_size, 'allocated_bytes': allocated,
                                               'hardlink_count': stat.st_nlink})
                    if path.name in CHECKPOINTS:
                        named_unique.setdefault((stat.st_dev, stat.st_ino), allocated)
                        values = checkpoint_profiles.setdefault(arm, {})
                        values[path.name] = max(values.get(path.name, 0), stat.st_size)
            runs.append(row)
    for profile in profiles.values():
        profile['mean_bytes_per_update'] = profile['bytes'] / profile['records'] if profile['records'] else None
    projection, missing = [], []
    for row in runs:
        arm, log = row['arm'], row['updates_log']
        rate = profiles[arm]['mean_bytes_per_update']
        if rate is None:
            missing.append(arm)
            continue
        remaining = max(0, row['planned_updates'] - log['latest_logged_step'])
        checkpoint_names = ('last.pt', 'best.pt') if arm == 'original' else CHECKPOINTS
        sizes = checkpoint_profiles.get(arm, {})
        if any(name not in sizes for name in checkpoint_names):
            missing.append(arm + '_checkpoint_sizes')
        projection.append({'dataset': row['dataset'], 'fold': row['fold'], 'arm': arm,
                           'remaining_updates': remaining, 'additional_log_bytes': round(rate * remaining),
                           'logs_at_full_budget_from_zero_bytes': round(rate * row['planned_updates']),
                           'maximum_observed_record_rate_log_bytes': profiles[arm]['max_record_bytes'] * row['planned_updates'],
                           'named_checkpoints_logical_bytes': sum(sizes.get(name, 0) for name in checkpoint_names)})
    current_logs = sum(row['updates_log']['file_bytes'] for row in runs)
    allocated_logs = [row['updates_log']['allocated_bytes'] for row in runs]
    current_log_allocation = sum(allocated_logs) if all(value is not None for value in allocated_logs) else None
    future_logs = sum(row['additional_log_bytes'] for row in projection)
    checkpoints = sum(row['named_checkpoints_logical_bytes'] for row in projection)
    current_checkpoint_allocated = sum(unique.values())
    checkpoint_growth = max(0, checkpoints - sum(named_unique.values()))
    temporary = 2 * max((value for sizes in checkpoint_profiles.values() for value in sizes.values()), default=0)
    base = future_logs + checkpoint_growth + temporary
    contingency = round(.2 * future_logs)
    return {'checked_at': datetime.now(timezone.utc).isoformat(), 'status': 'partial_projection' if missing or errors else 'estimated',
            'observed': {'filesystem_bytes': {'total': disk.total, 'used': disk.used, 'free': disk.free},
                         'filesystem_devices_seen': len(devices), 'runs': runs,
                         'log_bytes_read': sum(row['updates_log']['bytes_read'] for row in runs),
                         'current_updates_log_bytes': current_logs,
                         'current_updates_log_allocated_bytes': current_log_allocation,
                         'log_allocation_ratio': current_log_allocation / current_logs if current_log_allocation is not None and current_logs else None,
                         'checkpoint_logical_bytes': sum(v['logical_bytes'] for row in runs for v in row['checkpoints']),
                         'checkpoint_unique_allocated_bytes': current_checkpoint_allocated,
                         'named_checkpoint_unique_allocated_bytes': sum(named_unique.values()),
                         'unique_checkpoint_inodes': len(unique), 'log_profiles': profiles,
                         'checkpoint_size_profiles': checkpoint_profiles},
            'projection': {'planned_pairs': len(spec['pairs']), 'planned_arms': len(runs),
                           'planned_updates': sum(row['planned_updates'] for row in runs), 'runs': projection,
                           'logs_at_full_budget_from_zero_bytes': sum(row['logs_at_full_budget_from_zero_bytes'] for row in projection),
                           'maximum_observed_record_rate_log_bytes': sum(row['maximum_observed_record_rate_log_bytes'] for row in projection),
                           'additional_log_bytes': future_logs, 'named_checkpoint_bytes': checkpoints,
                           'additional_checkpoint_bytes': checkpoint_growth, 'two_concurrent_checkpoint_temp_bytes': temporary,
                           'additional_bytes_with_temp': base, 'headroom_bytes_at_mean_rate': disk.free - base,
                           'extra_log_growth_20_percent_bytes': contingency,
                           'headroom_bytes_with_20_percent_log_growth': disk.free - base - contingency,
                           'log_plus_named_checkpoint_migration_bytes': current_logs + future_logs + checkpoints},
            'missing_projection_evidence': sorted(set(missing)), 'errors': errors,
            'boundary': 'Extrapolation, not reserved storage or a quota guarantee. Future update lengths can change. Log projections use logical bytes; observed allocated bytes can differ due to compression, sparse files or pending writes and are not a guaranteed future ratio. Missing allocation metadata is null. Named checkpoint sizes are maximum observed per role; projection assumes distinct files, not preserved hardlinks. Two simultaneous temporary checkpoint files are assumed. Images and checkpoint contents are never read. Dataset payloads, archival runs, diagnostic events, stdout, filesystem metadata, migration staging and other users are excluded from projected growth. Current free space includes existing occupancy. A multi-filesystem result needs per-filesystem capacity analysis.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('campaign', type=Path)
    parser.add_argument('--root', type=Path)
    parser.add_argument('--sample-bytes', type=int, default=4 * 1024 * 1024)
    parser.add_argument('--full-log-scan', action='store_true')
    args = parser.parse_args()
    print(json.dumps(estimate(args.campaign, args.root, args.sample_bytes, args.full_log_scan), indent=2, allow_nan=False))
