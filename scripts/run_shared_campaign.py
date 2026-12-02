"""Schedule isolated experiment epochs within one GPU's reserved memory."""

import argparse
import copy
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import run_variant_campaign as variant
from unibrain_agent import gpu_sharing as gpu
from unibrain_agent.owned_process import OWNER_KEY, WindowsJob, stop_linux_owned


class Child:
    def __init__(self, command, environment, log):
        self.token = uuid.uuid4().hex
        self.job = WindowsJob() if os.name == 'nt' else None
        self.stream = log.open('ab', buffering=0)
        environment = {**os.environ, **environment}
        environment[OWNER_KEY] = ','.join(filter(None, [environment.get(OWNER_KEY), self.token]))
        try:
            self.process = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=self.stream,
                stderr=subprocess.STDOUT, start_new_session=os.name != 'nt',
                creationflags=(getattr(subprocess, 'CREATE_NO_WINDOW', 0) | (4 if self.job else 0)))
            if self.job:
                self.job.attach_and_resume(self.process)
            self.identity = gpu.identity(self.process.pid)
        except BaseException:
            if hasattr(self, 'process'):
                self.process.kill()
                self.process.wait()
            if self.job:
                self.job.close()
            self.stream.close()
            raise

    def finish(self):
        try:
            if self.job:
                self.job.finish()
            elif sys.platform.startswith('linux'):
                stop_linux_owned(self.token)
            else:
                raise RuntimeError('Shared training requires Linux or Windows process ownership')
        finally:
            if self.process.poll() is None:
                self.process.kill()
            self.process.wait()
            self.stream.close()


def load(path):
    campaign = variant.load(path)
    campaign['limits'] = gpu.policy(campaign['spec'].get('gpu_pool', {}))
    for release in campaign['spec']['releases'].values():
        code = variant.resolve(campaign['path'].parent, release['code'])
        if not (code / 'unibrain_agent/gpu_sharing.py').is_file():
            raise ValueError('Worker release lacks the shared GPU protocol; use a new verified release')
    return campaign


def state(campaign):
    result = variant.read(campaign['state_dir'] / 'shared_state.json', optional=True)
    files = [Path(__file__), ROOT / 'scripts/run_variant_campaign.py',
             *(ROOT / 'unibrain_agent' / name for name in
               ('gpu_sharing.py', 'shared_job.py', 'training_supervisor.py', 'owned_process.py', 'worker_lifecycle.py'))]
    identity = {str(path.relative_to(ROOT)): variant.digest(path) for path in files}
    if result and (result['manifest_sha256'] != campaign['sha256'] or result['code'] != identity):
        raise ValueError('Controller identity changed; use a separate state directory')
    return result or {'manifest_sha256': campaign['sha256'], 'code': identity,
                      'status': 'ready', 'quarantined': {}, 'completed_turns': 0}


def plan(campaign):
    previous = state(campaign)
    progress = [variant.pair_progress(pair) for group in campaign['groups'] for pair in group['pairs']]
    return {'gpu': campaign['gpu'], 'gpu_pool': campaign['limits'], 'pairs': progress,
            'state': previous, 'scope': 'Read only; no process is launched and no GPU is allocated'}


def inspect(campaign):
    view = gpu.snapshot(campaign['gpu'])
    pool = variant.read(campaign['state_dir'] / 'gpu_pool.json', optional=True)
    entries = pool.get('workers', []) if pool.get('gpu') == campaign['gpu'] and gpu.alive(pool.get('owner', {})) else []
    return {'gpu': view, 'policy': campaign['limits'], 'capacity': gpu.capacity(view, entries, campaign['limits']),
            'scope': 'Admission estimate, not a hardware reservation or throughput measurement'}


def run(campaign, probe=gpu.snapshot, launcher=Child, sleep=time.sleep):
    variant.validate(campaign)
    current = state(campaign)
    active, pending = {}, []
    pairs = {pair['key']: pair for group in campaign['groups'] for pair in group['pairs']}
    stopping = []
    handlers = {sig: signal.signal(sig, lambda number, frame: stopping.append(number))
                for sig in (signal.SIGINT, signal.SIGTERM)}
    pool_path = campaign['state_dir'] / 'gpu_pool.json'
    pool = {'host': socket.gethostname(), 'owner': gpu.identity(os.getpid()), 'token': uuid.uuid4().hex,
            'gpu': campaign['gpu'], 'limits': campaign['limits'], 'workers': []}

    def publish(event, **values):
        current.update(updated_at=variant.now(), **values)
        current['active'] = [{k: item[k] for k in ('id', 'pair', 'arm', 'epoch', 'process')} for item in active.values()]
        variant.atomic_json(campaign['state_dir'] / 'shared_state.json', current)
        with (campaign['state_dir'] / 'shared_events.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps({'time': variant.now(), 'event': event, **values}) + '\n')
        pool['workers'] = [{'id': item['id'], 'process': item['process']} for item in active.values()]
        variant.atomic_json(pool_path, pool)
        if os.name != 'nt':
            pool_path.chmod(0o600)

    try:
        with gpu.DeviceLease(campaign['gpu']), variant.Leases(campaign):
            publish('started', status='running')
            try:
                while not stopping:
                    if variant.digest(campaign['path']) != campaign['sha256']:
                        raise ValueError('Shared campaign manifest changed')
                    for identifier, task in list(active.items()):
                        child = task['child']
                        if child.process.poll() is None:
                            continue
                        code = child.process.returncode
                        child.finish()
                        del active[identifier]
                        job = task['job']
                        progress = variant.job_progress(job, task['steps_per_epoch'])
                        if code != 0 or progress['problems'] or progress['completed_epochs'] < task['epoch']:
                            current['quarantined'][task['pair']] = {'time': variant.now(), 'reason': 'Worker failed its complete epoch contract',
                                'returncode': code, 'problems': progress['problems']}
                            pending[:] = [p for p in pending if p['pair'] != task['pair']]
                            publish('quarantined', last_failure=task['pair'])
                        else:
                            current['completed_turns'] += 1
                            publish('epoch_completed', last_completed={'pair': task['pair'], 'arm': task['arm'], 'epoch': task['epoch']})

                    occupied_pairs = {item['pair'] for item in [*active.values(), *pending]}
                    for key, pair in pairs.items():
                        if key in occupied_pairs or key in current['quarantined']:
                            continue
                        progress = variant.pair_progress(pair)
                        if progress['problems']:
                            current['quarantined'][key] = {'time': variant.now(), 'reason': '; '.join(progress['problems'])}
                            publish('quarantined', last_failure=key)
                            continue
                        if progress['complete']:
                            continue
                        epoch = progress['next_epoch']
                        for job, observed in zip(pair['spec']['jobs'], progress['jobs']):
                            if observed['completed_epochs'] >= epoch:
                                continue
                            pending.append({'id': uuid.uuid4().hex, 'pair': key, 'arm': job['name'], 'epoch': epoch,
                                'steps_per_epoch': pair['spec']['steps_per_epoch'], 'job': job})
                    if not pending and not active:
                        publish('finished', status='needs_attention' if current['quarantined'] else 'complete')
                        return current

                    view = probe(campaign['gpu'])
                    if view['total_mib'] < campaign['limits']['worker_memory_mib'] + campaign['limits']['reserve_mib']:
                        raise ValueError('The configured worker budget does not fit this GPU')
                    decision = gpu.capacity(view, pool['workers'], campaign['limits'])
                    if pending and decision['additional_slots']:
                        task = pending.pop(0)
                        pair = pairs[task['pair']]
                        variant.verify_job_release(campaign, pair, task['job'])
                        # Release verification can take time; check resource ownership again.
                        decision = gpu.capacity(probe(campaign['gpu']), pool['workers'], campaign['limits'])
                        if not decision['additional_slots']:
                            pending.insert(0, task)
                        else:
                            workspace = campaign['state_dir'] / 'attempts' / task['id']
                            workspace.mkdir(parents=True)
                            job = copy.deepcopy(task['job'])
                            environment = {**job.get('environment', {}), gpu.STATE_KEY: str(pool_path), gpu.TOKEN_KEY: pool['token']}
                            job['environment'] = environment
                            spec = workspace / 'job.json'
                            variant.atomic_json(spec, {'job': job, 'target_steps': task['epoch'] * task['steps_per_epoch']})
                            if os.name != 'nt':
                                spec.chmod(0o600)
                            child = launcher([sys.executable, '-m', 'unibrain_agent.shared_job', str(spec)], environment, workspace / 'launcher.log')
                            task.update(child=child, process=child.identity)
                            active[task['id']] = task
                            publish('launched', status='running', capacity=decision)
                            continue
                    publish('resource_status', status='running' if active else 'waiting_for_gpu',
                            capacity=decision, pending_jobs=len(pending))
                    sleep(2)
                publish('stopping', status='stopping')
            except BaseException as error:
                publish('controller_error', status='needs_attention', error=str(error))
                raise
            finally:
                for task in active.values():
                    if task['child'].process.poll() is None:
                        task['child'].process.terminate()
                deadline = time.monotonic() + 190
                for task in list(active.values()):
                    try:
                        task['child'].process.wait(timeout=max(.1, deadline - time.monotonic()))
                    except subprocess.TimeoutExpired:
                        pass
                    task['child'].finish()
                    del active[task['id']]
                publish('released', status='stopped' if stopping else current['status'])
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
    return current


def prepare(args):
    from scripts.run_prepared_campaign import prepare as prepare_pairs
    limits = gpu.policy({key: getattr(args, key) for key in ('max_workers', 'worker_memory_mib', 'reserve_mib')})
    prepare_pairs(args)
    folder = args.output.resolve()
    prepared = variant.read(folder / 'campaign.json')
    groups = {}
    for relative in prepared['pairs']:
        path = folder / relative
        pair = variant.read(path)
        groups.setdefault(pair['dataset'], []).append({'manifest': relative, 'sha256': variant.digest(path),
                                                       'releases': {job['name']: 'worker' for job in pair['jobs']}})
    release = folder / 'release.json'
    spec = {'version': 1, 'state_dir': 'shared_controller', 'gpu_pool': limits,
            'releases': {'worker': {'code': str(ROOT), 'source': str(args.source.resolve()),
                        'manifest': 'release.json', 'sha256': variant.digest(release)}},
            'groups': [{'name': name, 'pairs': pairs} for name, pairs in groups.items()]}
    variant.atomic_json(folder / 'shared_campaign.json', spec)
    load(folder / 'shared_campaign.json')
    print(json.dumps({'shared_campaign': str(folder / 'shared_campaign.json'), 'gpu_pool': limits}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    build = commands.add_parser('prepare')
    for name in ('registry', 'output', 'source'):
        build.add_argument('--' + name, type=Path, required=True)
    build.add_argument('--gpu', required=True)
    build.add_argument('--epochs', type=int, default=1000)
    build.add_argument('--folds', nargs='+', type=int, choices=range(1, 6), default=list(range(1, 6)))
    build.add_argument('--max-workers', type=int, default=1)
    build.add_argument('--worker-memory-mib', type=int, default=24576)
    build.add_argument('--reserve-mib', type=int, default=8192)
    for command in ('plan', 'inspect', 'validate', 'run'):
        commands.add_parser(command).add_argument('manifest', type=Path)
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare(args)
        return
    campaign = load(args.manifest)
    result = {'plan': plan, 'inspect': inspect, 'validate': variant.validate, 'run': run}[args.action](campaign)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
