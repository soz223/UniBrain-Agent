"""Publish UniBrain metrics to W&B from a separate monitoring process."""
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

import wandb
try:
    from .wandb_metrics import read_batch
except ImportError:
    from wandb_metrics import read_batch


def heartbeat(run, execution, source_available, quality=None):
    status = execution.get('status', 'unverified')
    alive = execution.get('worker_alive')
    quality = quality or {'status': 'unavailable', 'issues': [], 'source': 'reader_did_not_report'}
    if not source_available:
        quality = {'status': 'source_unavailable', 'issues': [], 'source': 'reader_error'}
    screened = quality['status'] in ('review_recommended', 'no_flags_in_window')
    run.log({'sample_time': time.time(), 'monitor/heartbeat_unix_seconds': time.time(),
             'monitor/source_available': int(source_available),
             'execution/worker_alive': int(alive) if alive is not None else -1,
             'execution/is_training': int(status == 'training'),
             'execution/is_validating': int(status == 'validating'),
             'execution/is_waiting': int(status in ('waiting_for_turn', 'waiting_for_gpu')),
             'execution/needs_attention': int(status == 'needs_attention'),
             'quality/review_recommended': int(bool(quality['issues'])) if screened else -1,
             'quality/issue_count': len(quality['issues']) if screened else -1,
             'quality/observed_epoch': quality.get('epoch') or -1})
    run.summary.update({'execution/status': status, 'execution/status_source': execution.get('source', 'unavailable')})
    run.summary.update({'quality/status': quality['status'], 'quality/issues': quality['issues'],
                        'quality/source': quality['source'], 'quality/advisory_only': True,
                        'quality/missing_metrics': quality.get('missing_metrics', [])})


def delta(command, spec):
    options = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8']
    if spec.get('ssh_socket'):
        options.extend(['-S', str(Path(spec['ssh_socket']).expanduser())])
    return subprocess.check_output([*options, spec['ssh_host'], shlex.join(command)], text=True, timeout=60)


def gpu_stats(spec):
    query = ['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,power.draw,temperature.gpu',
             '--format=csv,noheader,nounits']
    if spec.get('slurm_name'):
        jobs = delta(['squeue', '--me', '--name', spec['slurm_name'], '-t', 'RUNNING', '-h', '-o', '%A'], spec).split()
        if len(jobs) != 1 or not jobs[0].isdigit():
            return {}
        output = delta(['srun', '--jobid='+jobs[0], '--overlap', '--immediate=3', '-N1', '-n1', '-c1',
                        '--gpus-per-task=1', 'bash', '-c', 'exec "$@" -i "${CUDA_VISIBLE_DEVICES%%,*}"', 'bash', *query], spec)
    else:
        folder = Path(spec['path'])
        state = folder / 'supervisor.json'
        if not state.exists():
            return {}
        supervisor = json.loads(state.read_text())
        if supervisor.get('status') != 'running':
            return {}
        processes = subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid',
                                            '--format=csv,noheader'], text=True, timeout=10)
        devices = [line.split(',')[1].strip() for line in processes.splitlines()
                   if line.split(',')[0].strip() == str(supervisor.get('worker_pid'))]
        if len(devices) != 1:
            return {}
        output = subprocess.check_output([*query, '-i', devices[0]], text=True, timeout=10)
    values = output.strip().split(',')
    if len(values) != 4:
        return {}
    return {'gpu/'+key:float(value) for key,value in zip(
        ('utilization_pct','memory_MiB','power_W','temperature_C'),values) if value.strip() not in ('N/A','[N/A]')}


def monitor(spec, state):
    cursor = json.loads(state.read_text()) if state.exists() else [0,0,0]
    run = None
    last_hardware = 0
    last_heartbeat = None
    while True:
        connected_now = False
        try:
            if 'remote_reader' in spec:
                flags = ['--shared-filesystem'] if spec.get('slurm_name') else []
                batch = json.loads(delta(['python3',spec['remote_reader'],spec['path'],*map(str,cursor),*flags], spec))
            else:
                batch = read_batch(Path(spec['path']), *cursor)
        except (OSError, ValueError, subprocess.SubprocessError):
            if run:
                heartbeat(run, {'status': 'source_unavailable'}, False)
                last_heartbeat = time.monotonic()
            time.sleep(45)
            continue
        if batch['ready'] and run is None:
            run = wandb.init(entity=spec.get('entity') or os.environ.get('WANDB_ENTITY'),
                project=spec.get('project', 'unibrain'), group=spec.get('group'), name=spec['name'],
                id=hashlib.sha256(spec['name'].encode()).hexdigest()[:16], resume='allow',
                config={'dataset':spec['dataset'],'fold':spec.get('fold', 1),'method':spec['method'],
                        'data_version':spec.get('data_version')},
                settings=wandb.Settings(x_disable_stats=True,disable_git=True,save_code=False,console='off'))
            for prefix, axis in [('train','optimizer_step'),('agent','optimizer_step'),('weight','optimizer_step'),
                                 ('val','epoch'),('probe','epoch'),('gpu','sample_time'),
                                 ('monitor','sample_time'),('execution','sample_time'),('quality','sample_time')]:
                run.define_metric(prefix+'/*',step_metric=axis)
            connected_now = True
        if run:
            execution = batch.get('execution') or {'status': 'unverified'}
            if not any(cursor) and 'remote_reader' not in spec:
                probes = Path(spec['path']) / 'early_auc.jsonl'
                if probes.exists():
                    run.define_metric('early_validation/*', step_metric='probe_step')
                    for line in probes.read_text().splitlines():
                        row = json.loads(line)
                        run.log({'probe_step': row['step'], 'early_validation/auc': row['auc'],
                                 'early_validation/accuracy': row['accuracy']})
            for event in batch['events']:
                run.log(event)
            latest = batch.get('latest_validation')
            if connected_now and latest and not any(event.get('epoch') == latest['epoch'] for event in batch['events']):
                run.log(latest)
            cursor = batch['cursor']
            tmp = state.with_suffix('.tmp')
            tmp.write_text(json.dumps(cursor))
            tmp.replace(state)
            if last_heartbeat is None or time.monotonic()-last_heartbeat >= 45:
                heartbeat(run, execution, True, batch.get('quality'))
                last_heartbeat = time.monotonic()
            if not batch['more'] and batch['status']=='complete' and execution.get('worker_alive') is not True:
                run.finish()
                return
            if time.monotonic()-last_hardware>=120:
                try:
                    hw=gpu_stats(spec) if execution.get('worker_alive') is True else {}
                    if hw:run.log({'sample_time':time.time(),**hw})
                except (OSError,ValueError,subprocess.SubprocessError):
                    pass
                last_hardware=time.monotonic()
        if not batch['more'] or not run:
            time.sleep(45)


if __name__=='__main__':
    specfile=Path(sys.argv[1])
    os.environ.setdefault('WANDB_DISABLE_CODE','true')
    monitor(json.loads(specfile.read_text()),specfile.with_suffix('.cursor'))
