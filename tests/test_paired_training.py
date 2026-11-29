import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from unibrain_agent.paired_training import run
from unibrain_agent.worker_lifecycle import GPUUnavailable


class PairedTrainingTests(unittest.TestCase):
    def execute(self, directory, mismatch=False, busy=False, startup_busy=False, epoch_limit=None):
        seen = []
        jobs = [{'name': name, 'cwd': str(directory), 'output': str(directory / name),
                 'command': ['python', 'train.py', '--output', str(directory / name)]}
                for name in ('original', 'agent')]
        def write(command):
            folder = Path(command[command.index('--output') + 1])
            steps = int(command[command.index('--max-steps') + 1])
            seen.append((folder.name, steps))
            folder.mkdir(exist_ok=True)
            (folder / 'last.pt').touch()
            (folder / 'report.json').write_text(json.dumps({'status': 'budget_exhausted', 'steps': steps,
                'architecture': {'initial_state_sha256': folder.name if mismatch else 'same'}}))
        class Child:
            returncode = 0
            pid = 123
            def __init__(self, command, **kwargs):
                nonlocal startup_busy
                if startup_busy:
                    startup_busy = False
                    self.returncode = 75
                    kwargs['stdout'].write((json.dumps({'event': 'worker_exit', 'pid': self.pid,
                        'attempt_id': kwargs['env']['UNIBRAIN_WORKER_ATTEMPT'],
                        'status': 'waiting_for_gpu', 'phase': 'gpu_preflight', 'training_started': False}) + '\n').encode())
                    return
                write(command)
            def poll(self):
                return self.returncode
        def supervise(spec):
            self.assertIn('--resume', spec['command'])
            self.assertTrue(spec['resume_supervisor_state'])
            write(spec['command'])
            return {'status': 'budget_exhausted'}
        with patch('unibrain_agent.paired_training.gpu_available', side_effect=[GPUUnavailable('busy'), None, None] if busy else None), \
             patch('unibrain_agent.paired_training.time.sleep'), \
             patch('unibrain_agent.paired_training.subprocess.Popen', Child), \
             patch('unibrain_agent.paired_training.supervise', supervise):
            run({'jobs': jobs, 'steps_per_epoch': 3, 'epochs': 2}, directory, epoch_limit=epoch_limit)
        return seen

    def test_startup_gpu_race_waits_and_retries_first_job(self):
        with tempfile.TemporaryDirectory() as folder:
            seen = self.execute(Path(folder), startup_busy=True)
            self.assertEqual(seen[:2], [('original', 2), ('agent', 2)])
            self.assertEqual(json.loads((Path(folder) / 'queue.json').read_text())['status'], 'complete')

    def test_campaign_epoch_limit_yields_without_changing_total_epochs(self):
        with tempfile.TemporaryDirectory() as folder:
            seen = self.execute(Path(folder), epoch_limit=1)
            self.assertEqual(seen, [('original', 2), ('agent', 2), ('original', 3), ('agent', 3)])
            self.assertEqual(json.loads((Path(folder) / 'queue.json').read_text()),
                             {'status': 'waiting_for_turn', 'completed_epoch': 1})
            self.assertFalse((Path(folder) / 'paired.lock').exists())

    def test_existing_pair_lock_is_never_removed(self):
        with tempfile.TemporaryDirectory() as folder:
            lock = Path(folder) / 'paired.lock'
            lock.write_text('another scheduler')
            with self.assertRaises(FileExistsError):
                self.execute(Path(folder))
            self.assertEqual(lock.read_text(), 'another scheduler')

    def test_invalid_epoch_limit_does_not_launch(self):
        with tempfile.TemporaryDirectory() as folder:
            for value in (0, 3, 1.5, True):
                with self.subTest(value=value), self.assertRaises(ValueError):
                    run({'epochs': 2}, Path(folder), epoch_limit=value)

    def test_waits_for_gpu_release_before_launch(self):
        with tempfile.TemporaryDirectory() as folder:
            seen = self.execute(Path(folder), busy=True)
            self.assertEqual(seen[:2], [('original', 2), ('agent', 2)])
            self.assertEqual(json.loads((Path(folder) / 'queue.json').read_text())['status'], 'complete')

    def test_alternates_matched_budgets_and_resumes_each_checkpoint(self):
        with tempfile.TemporaryDirectory() as folder:
            seen = self.execute(Path(folder))
            self.assertEqual(seen, [('original', 2), ('agent', 2), ('original', 3), ('agent', 3), ('original', 6), ('agent', 6)])

    def test_mismatched_initialization_stops_before_long_training(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(RuntimeError, 'identical initialized'):
                self.execute(Path(folder), mismatch=True)
            self.assertEqual(json.loads((Path(folder) / 'queue.json').read_text())['status'], 'needs_attention')
