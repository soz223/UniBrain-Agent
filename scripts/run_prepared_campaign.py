"""Run matched UniBrain pairs on validated indexed cohorts using one GPU."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from unibrain_agent.paired_training import run
from unibrain_agent.training_supervisor import atomic_json, read_json


def prepare(args):
    import numpy as np
    registry = read_json(args.registry)
    destination = args.output.resolve()
    destination.mkdir(parents=True, exist_ok=False)
    manifests = []
    excluded = {}
    for dataset, record in registry.items():
        if not isinstance(record, dict):
            continue
        if not record.get('training_allowed'):
            excluded[dataset] = record.get('status', 'not approved')
            continue
        cohort = (args.registry.parent / record['path']).resolve()
        for fold in args.folds:
            directory = destination / dataset / f'round{fold}'
            directory.mkdir(parents=True)
            indices = np.load(cohort / 'rounds' / f'round{fold}' / 'train_indices.npy', allow_pickle=False)
            pair = {'dataset': dataset, 'fold': fold, 'steps_per_epoch': len(indices),
                    'epochs': args.epochs, 'jobs': [], 'initialization': 'matched_random_seed',
                    'release_manifest': str(destination / 'release.json')}
            for arm in ('original', 'agent'):
                output = directory / arm
                command = [sys.executable, '-u', str(ROOT / 'scripts/train_replacement.py'),
                    '--source', str(args.source.resolve()), '--data', str(cohort), '--prepared-data',
                    '--data-cache', str(destination / 'data_cache'), '--output', str(output),
                    '--method', 'original', '--setting', 'original', '--paper-original',
                    '--dataset', dataset, '--fold', str(fold), '--epochs', str(args.epochs),
                    '--patience', '0', '--seed', '17', '--train-probe-size', '64',
                    '--template-normalization', 'minmax', '--registration-normalization', 'per_image',
                    '--verify-gradients', '--checkpoint-mode', 'resume',
                    '--selection-metric', 'classification_loss', '--gpu', '0', '--threads', '2',
                    '--coordination', 'none' if arm == 'original' else 'taskforce']
                if arm == 'agent':
                    command.extend(['--taskforce-profile', 'paper', '--coordination-batch-size', '64',
                        '--taskforce-action-bound', '1', '--taskforce-gradient-normalization', 'anchored',
                        '--coordination-reward', 'classification_advantage', '--coordination-bootstrap-epochs', '3'])
                pair['jobs'].append({'name': arm, 'command': command, 'cwd': str(ROOT), 'output': str(output),
                    'environment': {'CUDA_VISIBLE_DEVICES': args.gpu, 'UNIBRAIN_SOURCES': str(args.source.resolve().parent),
                                    'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2'},
                    'wall_seconds': None, 'max_restarts': 2, 'stall_seconds': 1800, 'targets': {},
                    'stability_recovery': arm == 'agent', 'coordination_recovery': arm == 'agent'})
            path = directory / 'paired_manifest.json'
            atomic_json(path, pair)
            manifests.append(path.relative_to(destination).as_posix())
    if not manifests:
        raise ValueError('No approved datasets in registry')
    order = {'hcp': 0, 'aomic': 1, 'abcd': 2}
    manifests.sort(key=lambda value: (int(Path(value).parts[1][5:]), order.get(Path(value).parts[0], 99)))
    subprocess.run([sys.executable, str(ROOT / 'scripts/verify_code_release.py'), str(ROOT),
                    str(args.source.resolve()), str(destination / 'release.json'), '--create'], check=True)
    atomic_json(destination / 'campaign.json', {'version': 1, 'pairs': manifests, 'epochs': args.epochs,
        'excluded': excluded, 'source': str(args.source.resolve()), 'release': 'release.json',
        'test_used_for_selection': False})
    print(json.dumps({'campaign': str(destination / 'campaign.json'), 'pairs': len(manifests), 'excluded': excluded}))


def execute(path, epoch_limit=None):
    root = path.resolve().parent
    spec = read_json(path)
    limit = spec['epochs'] if epoch_limit is None else epoch_limit
    if not 1 <= limit <= spec['epochs']:
        raise ValueError('Invalid campaign epoch limit')
    subprocess.run([sys.executable, str(ROOT / 'scripts/verify_code_release.py'), str(ROOT),
                    spec['source'], str(root / spec['release'])], check=True)
    lock = root / 'campaign.lock'
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    try:
        folds = sorted({read_json(root / relative)['fold'] for relative in spec['pairs']})
        for fold in folds:
            schedule = ((epoch, relative) for epoch in range(1, limit + 1) for relative in spec['pairs']
                        if read_json(root / relative)['fold'] == fold)
            for epoch, relative in schedule:
                manifest = root / relative
                pair = read_json(manifest)
                atomic_json(root / 'campaign_status.json', {'status': 'running', 'epoch': epoch,
                    'dataset': pair['dataset'], 'fold': pair['fold'], 'pair': relative,
                    'target_epochs': spec['epochs'], 'excluded': spec['excluded']})
                run(pair, manifest.parent, epoch_limit=epoch)
                status = read_json(manifest.parent / 'queue.json')['status']
                if status not in ('waiting_for_turn', 'complete'):
                    atomic_json(root / 'campaign_status.json', {'status': status, 'pair': relative})
                    return
        atomic_json(root / 'campaign_status.json', {'status': 'complete' if limit == spec['epochs'] else 'paused_at_requested_epoch',
                                                  'epochs': limit, 'pairs': len(spec['pairs'])})
    except Exception as error:
        atomic_json(root / 'campaign_status.json', {'status': 'needs_attention', 'error': str(error)})
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    build = commands.add_parser('prepare')
    for name in ('registry', 'output', 'source'):
        build.add_argument('--' + name, type=Path, required=True)
    build.add_argument('--gpu', required=True)
    build.add_argument('--epochs', type=int, default=1000)
    build.add_argument('--folds', type=int, nargs='+', choices=range(1, 6), default=list(range(1, 6)))
    launch = commands.add_parser('run')
    launch.add_argument('manifest', type=Path)
    launch.add_argument('--epoch-limit', type=int)
    args = parser.parse_args()
    prepare(args) if args.action == 'prepare' else execute(args.manifest, args.epoch_limit)
