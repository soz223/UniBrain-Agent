import json
from pathlib import Path
import sys
import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch

from unibrain_agent.training_supervisor import gpu_available, supervise
from unibrain_agent.worker_lifecycle import GPUUnavailable, resource_wait, worker_exit


class ResourceWaitTests(unittest.TestCase):
    def test_idle_memory_does_not_override_an_existing_compute_client(self):
        outputs = ['0, 0', 'GPU-example, 48000', 'GPU-example, 12345, python']
        results = [subprocess.CompletedProcess([], 0, value, '') for value in outputs]
        with patch('subprocess.run', side_effect=results):
            with self.assertRaises(GPUUnavailable):
                gpu_available({'CUDA_VISIBLE_DEVICES': 'GPU-example'})

    def test_only_an_explicit_pretraining_wait_can_retry(self):
        record = {'status': 'waiting_for_gpu', 'phase': 'gpu_preflight', 'training_started': False}
        self.assertTrue(resource_wait(75, record, [None], [None]))
        self.assertFalse(resource_wait(1, record, [None], [None]))
        self.assertFalse(resource_wait(75, record, [None], [(1, 2)]))
        self.assertFalse(resource_wait(75, {**record, 'training_started': True}, [None], [None]))
        self.assertFalse(resource_wait(75, {'error': 'GPU busy'}, [None], [None]))

    def test_old_log_records_and_other_attempts_are_ignored(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / 'worker.log'
            log.write_text(json.dumps({'event': 'worker_exit', 'attempt_id': 'old'}) + '\n')
            offset = log.stat().st_size
            with log.open('a') as stream:
                stream.write(json.dumps({'event': 'worker_exit', 'attempt_id': 'current'}) + '\n')
            self.assertEqual(worker_exit(log, offset, 'old'), {})
            self.assertEqual(worker_exit(log, offset, 'current')['attempt_id'], 'current')

    def execute(self, worker, report=None):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            script = folder / 'worker.py'
            script.write_text(worker)
            if report:
                (folder / 'report.json').write_text(json.dumps(report))
            actual_sleep = time.sleep
            with patch('unibrain_agent.training_supervisor.time.sleep', lambda delay: actual_sleep(min(delay, .02))):
                result = supervise({'output': directory, 'cwd': directory, 'wall_seconds': 10, 'max_restarts': 0,
                    'command': [sys.executable, str(script), '--verify-gradients', '--output', directory]})
            events = [json.loads(line) for line in (folder / 'supervisor_events.jsonl').read_text().splitlines()]
            diagnosis = json.loads((folder / 'training_diagnosis.json').read_text())
            return result, events, diagnosis

    def test_gpu_race_after_supervisor_check_retries_without_training_restart(self):
        result, events, _ = self.execute('''import json, os
from pathlib import Path
p = Path(__file__).parent
if not (p / "attempted").exists():
    (p / "attempted").touch()
    print(json.dumps({"event": "worker_exit", "attempt_id": os.environ['UNIBRAIN_WORKER_ATTEMPT'], "status": "waiting_for_gpu",
        "phase": "gpu_preflight", "training_started": False, "error": "GPU occupied"}), flush=True)
    raise SystemExit(75)
(p / "report.json").write_text(json.dumps({"status": "complete", "steps": 110}))
''', {'status': 'budget_exhausted', 'steps': 109})
        self.assertEqual(result['status'], 'complete')
        self.assertEqual(result['restarts'], 0)
        self.assertEqual(sum(row['action'] == 'launch' for row in events), 2)
        self.assertEqual(sum(row['action'] == 'gpu_wait' for row in events), 1)

    def test_stale_success_report_cannot_hide_startup_failure(self):
        result, events, diagnosis = self.execute('''import json, os
print(json.dumps({"event": "worker_exit", "attempt_id": os.environ['UNIBRAIN_WORKER_ATTEMPT'], "status": "failed", "error": "Retired dataset"}), flush=True)
raise SystemExit(1)
''', {'status': 'budget_exhausted', 'steps': 109})
        self.assertEqual(result['status'], 'needs_attention')
        self.assertEqual(result['error'], 'Retired dataset')
        self.assertEqual(diagnosis['kind'], 'worker_error')
        self.assertEqual(sum(row['action'] == 'launch' for row in events), 1)

    def test_gpu_query_errors_are_not_treated_as_resource_waits(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch('unibrain_agent.training_supervisor.gpu_available', side_effect=RuntimeError('Driver unavailable')):
                with self.assertRaisesRegex(RuntimeError, 'Driver unavailable'):
                    supervise({'output': directory, 'cwd': directory,
                        'command': ['unused', '--verify-gradients', '--output', directory]})
            result = json.loads((Path(directory) / 'supervisor.json').read_text())
            self.assertEqual(result['status'], 'needs_attention')
            self.assertFalse((Path(directory) / 'supervisor.lock').exists())

    def test_changed_training_state_rejects_resource_retry(self):
        result, events, _ = self.execute('''import json, os
from pathlib import Path
(Path(__file__).parent / "updates.jsonl").write_text("training happened")
print(json.dumps({"event": "worker_exit", "attempt_id": os.environ['UNIBRAIN_WORKER_ATTEMPT'], "status": "waiting_for_gpu",
    "phase": "gpu_preflight", "training_started": False, "error": "GPU occupied"}), flush=True)
raise SystemExit(75)
''', {'status': 'budget_exhausted', 'steps': 109})
        self.assertEqual(result['status'], 'needs_attention')
        self.assertEqual(sum(row['action'] == 'launch' for row in events), 1)
        self.assertFalse(any(row['action'] == 'gpu_wait' for row in events))
