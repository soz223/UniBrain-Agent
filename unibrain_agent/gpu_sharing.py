"""Admit only registered experiment processes within a GPU memory budget."""

import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import uuid

import psutil

from .worker_lifecycle import GPUUnavailable

STATE_KEY = 'UNIBRAIN_GPU_POOL_STATE'
TOKEN_KEY = 'UNIBRAIN_GPU_POOL_TOKEN'


def identity(pid):
    process = psutil.Process(pid)
    return {'pid': pid, 'created': process.create_time(), 'user': process.username()}


def alive(record):
    try:
        return identity(record['pid']) == record and psutil.Process(record['pid']).status() != psutil.STATUS_ZOMBIE
    except (psutil.Error, KeyError):
        return False


def belongs(pid, record):
    try:
        if not alive(record):
            return False
        process = psutil.Process(pid)
        if process.username() != record['user']:
            return False
        return any(p.pid == record['pid'] and p.create_time() == record['created']
                   for p in [process, *process.parents()])
    except psutil.Error:
        return False


def policy(value):
    result = {'max_workers': 1, 'worker_memory_mib': 24576, 'reserve_mib': 8192, **value}
    if set(result) != {'max_workers', 'worker_memory_mib', 'reserve_mib'}:
        raise ValueError('Unknown GPU pool setting')
    if any(type(v) is not int or v <= 0 for v in result.values()):
        raise ValueError('GPU pool limits must be positive integers in MiB')
    return result


def snapshot(gpu):
    if not gpu.startswith('GPU-') or ',' in gpu:
        raise ValueError('A single physical GPU UUID is required')

    def query(arguments):
        result = subprocess.run(['nvidia-smi', *arguments, '--format=csv,noheader,nounits'],
                                capture_output=True, text=True, check=True, timeout=15)
        return [list(map(str.strip, line.split(','))) for line in result.stdout.splitlines() if line.strip()]

    rows = query(['--id=' + gpu, '--query-gpu=uuid,memory.total,memory.free,memory.used,utilization.gpu'])
    if len(rows) != 1 or len(rows[0]) != 5 or rows[0][0] != gpu:
        raise RuntimeError('GPU identity or telemetry is unavailable')
    try:
        total, free, used, utilization = map(int, rows[0][1:])
        clients = []
        for row in query(['--query-compute-apps=gpu_uuid,pid,used_gpu_memory']):
            if len(row) != 3:
                raise ValueError('Malformed compute telemetry')
            if row[0] == gpu:
                clients.append({'pid': int(row[1]), 'memory_mib': int(row[2])})
        if not 0 <= free <= total or used < 0 or any(row['memory_mib'] < 0 for row in clients):
            raise ValueError('Invalid GPU memory values')
    except ValueError as error:
        raise RuntimeError('GPU memory telemetry is unavailable; sharing is disabled') from error
    return {'gpu': gpu, 'total_mib': total, 'free_mib': free, 'used_mib': used,
            'utilization': utilization, 'clients': clients}


def capacity(view, entries, limits, ownership=belongs):
    limits = policy(limits)
    usage = {entry['id']: 0 for entry in entries}
    reason = None
    for client in view['clients']:
        owners = [entry for entry in entries if entry.get('process') and ownership(client['pid'], entry['process'])]
        if len(owners) != 1:
            reason = 'unowned_compute_process'
            break
        usage[owners[0]['id']] += client['memory_mib']
    budget = limits['worker_memory_mib']
    pending = sum(max(0, budget - usage[entry['id']]) for entry in entries)
    safe_free = view['free_mib'] - pending - limits['reserve_mib']
    if reason is None and not entries and (view['used_mib'] > 256 or view['utilization'] > 10):
        reason = 'device_not_idle'
    if reason is None and any(used > budget for used in usage.values()):
        reason = 'worker_exceeded_memory_budget'
    slots = max(0, min(limits['max_workers'] - len(entries), safe_free // budget,
                       (view['total_mib'] - limits['reserve_mib']) // budget - len(entries)))
    if reason is None and slots == 0:
        reason = 'memory_or_concurrency_limit'
    return {'additional_slots': 0 if reason else slots, 'reason': reason,
            'reserved_workers': len(entries), 'unallocated_reservation_mib': pending,
            'safe_free_mib': safe_free, 'worker_usage_mib': usage}


def shared_check(gpu, environment=None):
    environment = os.environ if environment is None else environment
    if STATE_KEY not in environment and TOKEN_KEY not in environment:
        return None
    try:
        path = Path(environment[STATE_KEY])
        state = json.loads(path.read_text(encoding='utf-8'))
        owner = state['owner']
        if (state['token'] != environment[TOKEN_KEY] or state['gpu'] != gpu
                or state['host'] != socket.gethostname() or not alive(owner)
                or owner['user'] != psutil.Process().username()):
            raise ValueError('Unverified pool owner')
        entries = state['workers']
        if not any(entry.get('process') and belongs(os.getpid(), entry['process']) for entry in entries):
            raise ValueError('Caller has no live reservation')
        limits = policy(state['limits'])
        view = snapshot(gpu)
        result = capacity(view, entries, limits)
        if result['reason'] == 'unowned_compute_process':
            raise GPUUnavailable('Selected GPU has an unowned compute process')
        if len(entries) > limits['max_workers'] or len(entries) * limits['worker_memory_mib'] + limits['reserve_mib'] > view['total_mib']:
            raise GPUUnavailable('GPU reservations exceed capacity')
        if result['safe_free_mib'] < 0:
            raise GPUUnavailable('GPU headroom is below reserved peak memory')
        return {'uuid': gpu, 'free_mib': view['free_mib'], 'scope': 'Verified shared pool reservation'}
    except GPUUnavailable:
        raise
    except (OSError, ValueError, KeyError, TypeError, psutil.Error) as error:
        raise GPUUnavailable('GPU pool reservation cannot be verified') from error


class DeviceLease:
    def __init__(self, gpu):
        root = Path.home() / '.cache' / 'unibrain_agent' / 'gpu_locks'
        self.path = root / (hashlib.sha256(gpu.encode()).hexdigest() + '.lock')
        self.acquired = False
        self.token = uuid.uuid4().hex

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open('x', encoding='utf-8') as stream:
            self.acquired = True
            json.dump({'owner': identity(os.getpid()), 'host': socket.gethostname(), 'token': self.token}, stream)
        return self

    def __exit__(self, *unused):
        if self.acquired:
            try:
                if json.loads(self.path.read_text(encoding='utf-8')).get('token') == self.token:
                    self.path.unlink()
            except (OSError, ValueError):
                pass
