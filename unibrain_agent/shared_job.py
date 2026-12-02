"""Run one reserved experiment through warmup and a complete epoch."""

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import uuid

from .training_supervisor import atomic_json, gpu_available, option, read_json, supervise
from .worker_lifecycle import GPUUnavailable, resource_wait, training_signature, worker_exit


def execute(spec, workspace):
    job, target = spec['job'], spec['target_steps']
    folder = Path(job['output'])
    stopping = []
    handlers = {sig: signal.signal(sig, lambda number, frame: stopping.append(number))
                for sig in (signal.SIGINT, signal.SIGTERM)}
    child = None
    try:
        while not (folder / 'last.pt').exists():
            if stopping:
                return {'status': 'stopped'}
            if folder.exists():
                raise ValueError('Existing experiment lacks a resume checkpoint')
            try:
                gpu_available(job['environment'])
            except GPUUnavailable:
                time.sleep(2)
                continue
            attempt = uuid.uuid4().hex
            before = training_signature(folder)
            with (workspace / 'initial.log').open('ab', buffering=0) as log:
                offset = log.tell()
                command = option(job['command'], '--max-steps', min(2, target))
                child = subprocess.Popen(command, cwd=job['cwd'],
                    env={**os.environ, **job['environment'], 'UNIBRAIN_WORKER_ATTEMPT': attempt},
                    stdout=log, stderr=subprocess.STDOUT, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                requested = None
                while child.poll() is None:
                    if stopping and requested is None:
                        child.terminate()
                        requested = time.monotonic()
                    if requested and time.monotonic() - requested > 180:
                        child.kill()
                    time.sleep(.2)
                if stopping:
                    return {'status': 'stopped'}
                record = worker_exit(log.name, offset, attempt)
                if resource_wait(child.returncode, record, before, training_signature(folder)):
                    time.sleep(2)
                    continue
                if child.returncode:
                    raise RuntimeError('Initial worker failed: ' + str(record.get('error', child.returncode)))
            report = read_json(folder / 'report.json')
            if report.get('status') not in ('budget_exhausted', 'complete') or report.get('steps', 0) < min(2, target):
                raise RuntimeError('Initial worker did not complete verified warmup')
            if not (folder / 'last.pt').is_file():
                raise RuntimeError('Initial worker did not save a resumable checkpoint')
        if stopping:
            return {'status': 'stopped'}
        if read_json(folder / 'report.json').get('steps', 0) >= target:
            return {'status': 'budget_exhausted'}
        current = {**job, 'resume_supervisor_state': True}
        current['command'] = option(option(job['command'], '--max-steps', target), '--resume', folder / 'last.pt')
        return supervise(current)
    finally:
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=180)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        for sig, handler in handlers.items():
            signal.signal(sig, handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    args = parser.parse_args()
    try:
        result = execute(json.loads(args.manifest.read_text(encoding='utf-8')), args.manifest.parent)
    except Exception as error:
        result = {'status': 'needs_attention', 'error': str(error)}
    atomic_json(args.manifest.parent / 'result.json', result)
    return int(result['status'] not in ('budget_exhausted', 'complete', 'stopped'))


if __name__ == '__main__':
    raise SystemExit(main())
