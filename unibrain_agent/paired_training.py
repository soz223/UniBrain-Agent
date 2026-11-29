"""Alternate matched training budgets on one available GPU."""

import argparse
import copy
import json
import os
import signal
import subprocess
import time
import uuid
from pathlib import Path

from .training_supervisor import atomic_json, gpu_available, option, read_json, supervise
from .worker_lifecycle import GPUUnavailable, resource_wait, training_signature, worker_exit


def budgets(steps_per_epoch, epochs):
    if steps_per_epoch < 2 or epochs < 1:
        raise ValueError('Positive epochs and at least two training subjects are required')
    return sorted(set([2] + [steps_per_epoch * epoch for epoch in range(1, epochs + 1)]))


def run(spec, directory, epoch_limit=None):
    if epoch_limit is not None and (type(epoch_limit) is not int or not 1 <= epoch_limit <= spec['epochs']):
        raise ValueError('Epoch limit must be between one and the configured total')
    epochs = spec['epochs'] if epoch_limit is None else epoch_limit
    directory.mkdir(parents=True, exist_ok=True)
    jobs = spec['jobs']
    if len(jobs) != 2 or len({Path(job['output']).resolve() for job in jobs}) != 2:
        raise ValueError('Two distinct experiment directories are required')
    lock = directory / 'paired.lock'
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    stopping = []
    handlers = {sig: signal.signal(sig, lambda number, frame: stopping.append(number))
                for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        for limit in budgets(spec['steps_per_epoch'], epochs):
            for job in jobs:
                if stopping:
                    atomic_json(directory / 'queue.json', {'status': 'stopped'})
                    return
                folder = Path(job['output'])
                report = read_json(folder / 'report.json')
                if report.get('steps', 0) >= limit and report.get('status') != 'failed':
                    continue
                current = copy.deepcopy(job)
                current['command'] = option(current['command'], '--max-steps', limit)
                atomic_json(directory / 'queue.json', {'status': 'running', 'active': job['name'], 'target_steps': limit})
                if (folder / 'last.pt').is_file():
                    current['command'] = option(current['command'], '--resume', folder / 'last.pt')
                    current['resume_supervisor_state'] = True
                    status = supervise(current)
                    if status['status'] == 'stopped':
                        atomic_json(directory / 'queue.json', {'status': 'stopped'})
                        return
                else:
                    if folder.exists():
                        raise ValueError('Existing experiment lacks a resume checkpoint: ' + job['name'])
                    while not stopping:
                        try:
                            gpu_available(job.get('environment', {}))
                        except GPUUnavailable as error:
                            atomic_json(directory / 'queue.json', {'status': 'waiting_for_gpu', 'active': job['name'],
                                                                  'reason': str(error)})
                            time.sleep(5)
                            continue
                        with (directory / (job['name'] + '_initial.log')).open('ab', buffering=0) as log:
                            log_offset = log.tell()
                            before = training_signature(folder)
                            attempt_id = uuid.uuid4().hex
                            child = subprocess.Popen(current['command'], cwd=job['cwd'],
                                env={**os.environ, **job.get('environment', {}), 'UNIBRAIN_WORKER_ATTEMPT': attempt_id},
                                stdout=log, stderr=subprocess.STDOUT)
                            atomic_json(directory / 'queue.json', {'status': 'running', 'active': job['name'],
                                                                  'target_steps': limit, 'worker_pid': child.pid})
                            requested_stop = None
                            while child.poll() is None:
                                if stopping and requested_stop is None:
                                    child.terminate()
                                    requested_stop = time.monotonic()
                                if requested_stop is not None and time.monotonic() - requested_stop > 180:
                                    child.kill()
                                    child.wait()
                                    raise RuntimeError('Initial worker did not checkpoint on termination: ' + job['name'])
                                time.sleep(1)
                            if stopping:
                                break
                            exit_record = worker_exit(log.name, log_offset, attempt_id)
                            if resource_wait(child.returncode, exit_record, before, training_signature(folder)):
                                atomic_json(directory / 'queue.json', {'status': 'waiting_for_gpu', 'active': job['name'],
                                                                      'reason': exit_record.get('error')})
                                time.sleep(5)
                                continue
                            if child.returncode:
                                raise RuntimeError('Initial full-model check failed: ' + job['name'] + ': '
                                                   + str(exit_record.get('error', child.returncode)))
                            break
                    if stopping:
                        atomic_json(directory / 'queue.json', {'status': 'stopped'})
                        return
                report = read_json(folder / 'report.json')
                if report.get('status') not in ('budget_exhausted', 'complete') or report.get('steps', 0) < limit:
                    raise RuntimeError('Training did not reach its matched budget: ' + job['name'])
                state = read_json(folder / 'supervisor.json')
                state['status'] = 'complete' if report['status'] == 'complete' else 'waiting_for_turn'
                atomic_json(folder / 'supervisor.json', state)
            reports = [read_json(Path(job['output']) / 'report.json') for job in jobs]
            hashes = [r.get('architecture', {}).get('initial_state_sha256') for r in reports]
            if not all(hashes) or len(set(hashes)) != 1:
                raise RuntimeError('Paired runs do not have identical initialized model states')
            atomic_json(directory / 'paired_acceptance.json', {'status': 'passed', 'matched_steps': limit,
                'initial_state_sha256': hashes[0], 'test_evaluated': False})
        atomic_json(directory / 'queue.json', {'status': 'complete' if epochs == spec['epochs'] else 'waiting_for_turn',
                                              'completed_epoch': epochs})
    except Exception as error:
        atomic_json(directory / 'queue.json', {'status': 'needs_attention', 'error': str(error)})
        raise
    finally:
        lock.unlink(missing_ok=True)
        for sig, handler in handlers.items():
            signal.signal(sig, handler)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    args = parser.parse_args()
    run(json.loads(args.manifest.read_text()), args.manifest.parent)
