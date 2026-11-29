"""Rotate independent paired experiments by their next complete epoch."""

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import uuid
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
FAILURES = {'failed', 'needs_attention'}


def read(path, optional=False):
    path = Path(path)
    if optional and not path.exists():
        return {}
    value = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(value, dict):
        raise ValueError('Expected a JSON object: ' + str(path))
    return value


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def resolve(base, value):
    path = Path(value)
    return (path if path.is_absolute() else base / path).resolve()


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, value):
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def argument(command, flag):
    if command.count(flag) != 1:
        raise ValueError('Expected one argument: ' + flag)
    index = command.index(flag)
    if index + 1 >= len(command):
        raise ValueError('Missing argument value: ' + flag)
    return command[index + 1]


def load(path):
    path = Path(path).resolve()
    spec = read(path)
    if spec.get('version') != 1 or not spec.get('groups'):
        raise ValueError('Expected a version 1 manifest with groups')
    campaign = {'path': path, 'sha256': digest(path), 'spec': spec,
                'state_dir': resolve(path.parent, spec['state_dir']), 'groups': []}
    names, outputs, pair_paths, devices = set(), set(), set(), set()
    for group in spec['groups']:
        name = group['name']
        if not name or name in names or not group.get('pairs'):
            raise ValueError('Group names must be unique and contain pairs')
        names.add(name)
        pairs, folds = [], []
        for reference in group['pairs']:
            manifest = resolve(path.parent, reference['manifest'])
            if manifest in pair_paths or digest(manifest) != reference['sha256']:
                raise ValueError('Duplicate or changed pair manifest: ' + str(manifest))
            pair_paths.add(manifest)
            pair = read(manifest)
            if (type(pair.get('steps_per_epoch')) is not int or pair['steps_per_epoch'] < 2
                    or type(pair.get('epochs')) is not int or pair['epochs'] < 1
                    or type(pair.get('fold')) is not int or pair['fold'] < 1):
                raise ValueError('Invalid pair epoch or fold contract')
            jobs = pair.get('jobs', [])
            if len(jobs) != 2 or len({job['name'] for job in jobs}) != 2:
                raise ValueError('Each pair must have two distinctly named jobs')
            if set(reference['releases']) != {job['name'] for job in jobs}:
                raise ValueError('Every job needs its own release binding')
            for job_name, preserved in reference.get('preserved_jobs', {}).items():
                previous = resolve(path.parent, preserved['manifest'])
                if digest(previous) != preserved['sha256']:
                    raise ValueError('Preserved job source manifest changed')
                original = next(job for job in read(previous)['jobs'] if job['name'] == preserved['job'])
                current = next(job for job in jobs if job['name'] == job_name)
                if current != original:
                    raise ValueError('Preserved job was modified: ' + job_name)
            for job in jobs:
                command = job['command']
                if not command or not all(isinstance(value, str) for value in command):
                    raise ValueError('Job command must be an argument list')
                # Imported worker commands remain unchanged, including absolute paths.
                for field in ('cwd', 'output'):
                    if not Path(job[field]).is_absolute():
                        raise ValueError('Worker ' + field + ' must be absolute')
                folder = Path(job['output']).resolve()
                if folder in outputs:
                    raise ValueError('An output cannot belong to multiple pairs: ' + str(folder))
                outputs.add(folder)
                if not Path(argument(command, '--output')).is_absolute() or Path(argument(command, '--output')).resolve() != folder:
                    raise ValueError('Worker output and command disagree')
                if '--verify-gradients' not in command or '--resume' in command or '--max-steps' in command:
                    raise ValueError('Pair commands require gradient checks and scheduler-owned resume budgets')
                if int(argument(command, '--epochs')) != pair['epochs'] or int(argument(command, '--fold')) != pair['fold']:
                    raise ValueError('Worker epoch or fold differs from its pair')
                device = job.get('environment', {}).get('CUDA_VISIBLE_DEVICES', '')
                if not device.startswith('GPU-') or ',' in device:
                    raise ValueError('Each worker needs a single GPU UUID')
                devices.add(device)
                release = spec['releases'][reference['releases'][job['name']]]
                code = resolve(path.parent, release['code'])
                source = resolve(path.parent, release['source'])
                script_index = 2 if len(command) > 1 and command[1] == '-u' else 1
                if (len(command) <= script_index or not Path(command[0]).is_absolute()
                        or Path(command[script_index]).resolve() != code / 'scripts/train_replacement.py'
                        or Path(job['cwd']).resolve() != code
                        or Path(argument(command, '--source')).resolve() != source):
                    raise ValueError('Worker command does not match its release binding')
            folds.append(pair['fold'])
            pairs.append({'path': manifest, 'sha256': reference['sha256'], 'spec': pair,
                          'releases': reference['releases'], 'key': str(manifest),
                          'preserved_jobs': reference.get('preserved_jobs', {})})
        if folds != sorted(set(folds)):
            raise ValueError('Each group must list folds once in ascending order')
        campaign['groups'].append({'name': name, 'pairs': pairs})
    if len(devices) != 1:
        raise ValueError('This controller owns exactly one GPU')
    campaign['outputs'] = sorted(outputs)
    campaign['gpu'] = devices.pop()
    return campaign


def process_exists(pid):
    if type(pid) is not int or pid <= 0:
        raise ValueError('Predecessor PID must be a positive integer')
    if os.name == 'nt':
        import ctypes
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.OpenProcess.restype = ctypes.c_void_p
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            return ctypes.get_last_error() != 87
        try:
            code = ctypes.c_ulong()
            if not kernel.GetExitCodeProcess(ctypes.c_void_p(handle), ctypes.byref(code)):
                return True
            return code.value == 259
        finally:
            kernel.CloseHandle(ctypes.c_void_p(handle))
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def predecessor_problems(campaign):
    problems = []
    for previous in campaign['spec'].get('predecessors', []):
        if not previous.get('lock') or not previous.get('pid'):
            raise ValueError('Every predecessor requires its lock path and PID')
        lock = resolve(campaign['path'].parent, previous['lock'])
        if lock.exists():
            problems.append('Predecessor lock exists: ' + str(lock))
        if process_exists(previous['pid']):
            problems.append('Predecessor PID is alive: ' + str(previous['pid']))
    return problems


def lease_path(output):
    output = Path(output).resolve()
    return output.parent / ('.' + output.name + '.controller.lock')


class Leases:
    def __init__(self, campaign):
        self.campaign = campaign
        self.token = uuid.uuid4().hex
        self.owned = []

    def __enter__(self):
        problems = predecessor_problems(self.campaign)
        if problems:
            raise RuntimeError('; '.join(problems))
        paths = [self.campaign['state_dir'] / 'controller.lock']
        paths.extend(lease_path(folder) for folder in self.campaign['outputs'])
        payload = {'pid': os.getpid(), 'host': socket.gethostname(), 'token': self.token,
                   'manifest': str(self.campaign['path']), 'manifest_sha256': self.campaign['sha256'], 'time': now()}
        try:
            for path in paths:
                path.parent.mkdir(parents=True, exist_ok=True)
                fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                self.owned.append(path)
                with os.fdopen(fd, 'w', encoding='utf-8') as stream:
                    json.dump(payload, stream)
            problems = predecessor_problems(self.campaign)
            if problems:
                raise RuntimeError('; '.join(problems))
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *unused):
        for path in reversed(self.owned):
            if path.exists():
                try:
                    owned = read(path).get('token') == self.token
                except (OSError, ValueError):
                    owned = False
                if owned:
                    path.unlink()
        self.owned.clear()


def job_progress(job, steps_per_epoch):
    folder = Path(job['output'])
    report = read(folder / 'report.json', optional=True)
    supervisor = read(folder / 'supervisor.json', optional=True)
    reasons = []
    for label, value in (('report', report), ('supervisor', supervisor)):
        if value.get('status') in FAILURES:
            reasons.append(label + ': ' + value['status'] + ': ' + str(value.get('error', value.get('reason', ''))))
    if (folder / 'supervisor.lock').exists():
        reasons.append('Supervisor lock exists')
    if supervisor.get('worker_pid') and process_exists(supervisor['worker_pid']):
        reasons.append('Existing worker PID is alive: ' + str(supervisor['worker_pid']))
    steps = report.get('steps', 0)
    if type(steps) is not int or steps < 0:
        raise ValueError('Invalid recorded step count: ' + str(folder))
    validation_epochs = {row['epoch'] for row in report.get('history', [])
                         if isinstance(row.get('validation'), dict) and row['validation']
                         and type(row.get('epoch')) is int and row['epoch'] > 0}
    full_epochs = min(steps // steps_per_epoch, max(validation_epochs, default=0))
    if steps and not (folder / 'last.pt').is_file():
        reasons.append('Recorded updates lack a resume checkpoint')
    if steps and not report.get('architecture', {}).get('initial_state_sha256'):
        reasons.append('Recorded updates lack initialized-model identity')
    return {'name': job['name'], 'steps': steps, 'completed_epochs': full_epochs,
            'latest_validation_epoch': max(validation_epochs, default=0),
            'status': report.get('status', 'not_started'), 'problems': reasons,
            'initial_state_sha256': report.get('architecture', {}).get('initial_state_sha256')}


def pair_progress(pair):
    if digest(pair['path']) != pair['sha256']:
        raise ValueError('Pair manifest changed: ' + str(pair['path']))
    spec = pair['spec']
    jobs = [job_progress(job, spec['steps_per_epoch']) for job in spec['jobs']]
    problems = [job['name'] + ': ' + reason for job in jobs for reason in job['problems']]
    queue = read(pair['path'].parent / 'queue.json', optional=True)
    if queue.get('status') in FAILURES:
        problems.append('Pair queue: ' + queue['status'] + ': ' + str(queue.get('error', '')))
    if (pair['path'].parent / 'paired.lock').exists():
        problems.append('Pair lock exists')
    identities = [job['initial_state_sha256'] for job in jobs if job['steps']]
    if len(identities) == 2 and identities[0] != identities[1]:
        problems.append('Initialized model identities differ')
    completed = min(job['completed_epochs'] for job in jobs)
    return {'pair': pair['key'], 'dataset': spec['dataset'], 'fold': spec['fold'], 'jobs': jobs,
            'completed_epochs': completed, 'next_epoch': min(completed + 1, spec['epochs']),
            'complete': completed >= spec['epochs'], 'problems': problems}


def controller_identity():
    files = [Path(__file__), ROOT / 'unibrain_agent/paired_training.py',
             ROOT / 'unibrain_agent/training_supervisor.py', ROOT / 'unibrain_agent/worker_lifecycle.py']
    return {str(path.relative_to(ROOT)): digest(path) for path in files}


def saved_state(campaign):
    state = read(campaign['state_dir'] / 'state.json', optional=True)
    if state and (state.get('manifest_sha256') != campaign['sha256']
                  or state.get('controller_identity') != controller_identity()):
        raise ValueError('Controller manifest or code changed; use a separate state directory')
    return state or {'version': 1, 'manifest_sha256': campaign['sha256'],
                     'controller_identity': controller_identity(), 'cursor': 0, 'turns': 0,
                     'quarantined': {}, 'status': 'ready'}


def plan(campaign, state=None):
    state = saved_state(campaign) if state is None else state
    groups = []
    for group in campaign['groups']:
        active = None
        for pair in group['pairs']:
            progress = pair_progress(pair)
            if pair['key'] in state['quarantined']:
                progress['problems'].append('Persistently quarantined: ' + state['quarantined'][pair['key']]['reason'])
            if progress['problems'] or not progress['complete']:
                active = progress
                break
        groups.append({'name': group['name'], 'active': active, 'complete': active is None})
    locks = [str(path) for path in [campaign['state_dir'] / 'controller.lock',
             *(lease_path(folder) for folder in campaign['outputs'])] if path.exists()]
    return {'manifest_sha256': campaign['sha256'], 'gpu': campaign['gpu'], 'cursor': state['cursor'],
            'groups': groups, 'predecessor_problems': predecessor_problems(campaign), 'existing_leases': locks,
            'excluded_pairs': campaign['spec'].get('excluded_pairs', []),
            'comparison': 'Use validation records at the same completed epoch. Reused baseline history retains its original identity.'}


def verify_job_release(campaign, pair, job):
    release_name = pair['releases'][job['name']]
    release = campaign['spec']['releases'][release_name]
    base = campaign['path'].parent
    code, source, manifest = (resolve(base, release[key]) for key in ('code', 'source', 'manifest'))
    if digest(manifest) != release['sha256']:
        raise ValueError('Release manifest hash mismatch: ' + release_name)
    checker = code / 'scripts/verify_code_release.py'
    expected = read(manifest)
    if expected['code'].get('scripts/verify_code_release.py') != digest(checker):
        raise ValueError('Release verifier hash mismatch: ' + release_name)
    result = subprocess.run([job['command'][0], str(checker), str(code), str(source), str(manifest)],
        cwd=code, env={**os.environ, **job.get('environment', {}), 'PYTHONDONTWRITEBYTECODE': '1'},
        check=True, capture_output=True, text=True, timeout=120)
    verified = json.loads(result.stdout.strip())
    if verified.get('status') != 'passed' or verified.get('manifest_sha256', release['sha256']) != release['sha256']:
        raise ValueError('Release verification did not pass: ' + release_name)
    return {'job': job['name'], 'release': release_name, 'manifest_sha256': release['sha256'],
            'code_commit_declared': release.get('commit'), 'python': job['command'][0],
            'verification': verified}


def validate(campaign):
    result = plan(campaign)
    problems = result['predecessor_problems'] + ['Existing lease: ' + path for path in result['existing_leases']]
    if problems:
        raise RuntimeError('; '.join(problems))
    evidence = []
    for group in campaign['groups']:
        for pair in group['pairs']:
            for job in pair['spec']['jobs']:
                evidence.append(verify_job_release(campaign, pair, job))
    result['release_verification'] = evidence
    result['status'] = 'validated'
    result['blocked_groups'] = [group['name'] for group in result['groups']
                                if group['active'] and group['active']['problems']]
    return result


def run(campaign, runner=None):
    if runner is None:
        sys.path.insert(0, str(ROOT))
        from unibrain_agent.paired_training import run as runner
    validate(campaign)
    with Leases(campaign):
        state = saved_state(campaign)
        state_dir = campaign['state_dir']

        def publish(event, **values):
            state.update(updated_at=now(), **values)
            atomic_json(state_dir / 'state.json', state)
            with (state_dir / 'events.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps({'time': now(), 'event': event, **values}, allow_nan=False) + '\n')

        publish('controller_started', status='running', pid=os.getpid(), host=socket.gethostname(),
                excluded_pairs=campaign['spec'].get('excluded_pairs', []),
                source_pairs=[{'manifest': pair['key'], 'sha256': pair['sha256'],
                               'preserved_jobs': pair['preserved_jobs'], 'releases': pair['releases']}
                              for group in campaign['groups'] for pair in group['pairs']])
        try:
            while True:
                if digest(campaign['path']) != campaign['sha256']:
                    raise ValueError('Controller manifest changed during execution')
                current = plan(campaign, state)
                eligible = []
                for index, group in enumerate(current['groups']):
                    active = group['active']
                    if active and active['problems']:
                        if active['pair'] not in state['quarantined']:
                            state['quarantined'][active['pair']] = {'time': now(), 'reason': '; '.join(active['problems'])}
                            publish('pair_quarantined', group=group['name'], pair=active['pair'])
                    elif active:
                        eligible.append(index)
                if not eligible:
                    status = 'complete' if all(group['complete'] for group in current['groups']) else 'needs_attention'
                    publish('controller_finished', status=status, active=None)
                    return state
                index = min(eligible, key=lambda value: (value - state['cursor']) % len(current['groups']))
                group = current['groups'][index]
                active = group['active']
                pair = next(pair for pair in campaign['groups'][index]['pairs'] if pair['key'] == active['pair'])
                evidence = [verify_job_release(campaign, pair, job) for job in pair['spec']['jobs']]
                publish('epoch_started', status='running', active={'group': group['name'], 'pair': pair['key'],
                        'epoch': active['next_epoch'], 'release_verification': evidence})
                try:
                    runner(copy.deepcopy(pair['spec']), pair['path'].parent, epoch_limit=active['next_epoch'])
                    queue = read(pair['path'].parent / 'queue.json')
                    if queue.get('status') == 'stopped':
                        publish('controller_stopped', status='stopped')
                        return state
                    after = pair_progress(pair)
                    if queue.get('status') not in ('waiting_for_turn', 'complete') or after['problems']:
                        raise RuntimeError('Pair did not finish cleanly: ' + json.dumps(after))
                    if after['completed_epochs'] < active['next_epoch']:
                        raise RuntimeError('Pair did not complete its scheduled validation epoch')
                    publish('epoch_completed', last_completed={'group': group['name'], 'pair': pair['key'],
                            'epoch': active['next_epoch'], 'jobs': after['jobs']})
                except Exception as error:
                    state['quarantined'][pair['key']] = {'time': now(), 'reason': str(error)}
                    publish('pair_quarantined', group=group['name'], pair=pair['key'], error=str(error))
                state['cursor'] = (index + 1) % len(current['groups'])
                state['turns'] += 1
                publish('rotation_advanced', active=None)
        except BaseException as error:
            publish('controller_error', status='needs_attention', error=str(error))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'validate', 'run'))
    parser.add_argument('manifest', type=Path)
    args = parser.parse_args()
    campaign = load(args.manifest)
    result = {'plan': plan, 'validate': validate, 'run': run}[args.action](campaign)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
