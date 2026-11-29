import importlib
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

from scripts.wandb_metrics import execution_status, worker_alive

with patch.dict('sys.modules', {'wandb': SimpleNamespace()}):
    monitor = importlib.import_module('scripts.wandb_monitor')


class StopMonitor(Exception):
    pass


class WandbMonitorTests(unittest.TestCase):
    def exercise(self, directory, batches):
        run = Mock()
        run.summary = {}
        wandb = Mock()
        wandb.init.return_value = run
        clock = [120.]
        sleeps = [0]
        def sleep(seconds):
            clock[0] += seconds
            sleeps[0] += 1
            if sleeps[0] == len(batches):
                raise StopMonitor()
        spec = {'path': directory, 'name': 'private-test', 'dataset': 'hcp', 'method': 'agent'}
        with patch.object(monitor, 'wandb', wandb), patch.object(monitor, 'read_batch', side_effect=batches), \
                patch.object(monitor, 'gpu_stats') as gpu, patch.object(monitor.time, 'sleep', side_effect=sleep), \
                patch.object(monitor.time, 'monotonic', side_effect=lambda: clock[0]):
            with self.assertRaises(StopMonitor):
                monitor.monitor(spec, Path(directory)/'cursor')
        return run, wandb, gpu

    def test_waiting_run_emits_heartbeat_without_training_or_gpu_measurements(self):
        batch = {'ready': True, 'events': [], 'cursor': [10, 2, 1], 'more': False,
                 'status': 'budget_exhausted', 'execution': {'status': 'waiting_for_turn',
                    'source': 'supervisor_record', 'worker_alive': False}}
        with tempfile.TemporaryDirectory() as directory:
            run, wandb, gpu = self.exercise(directory, [batch, batch])
        self.assertEqual(wandb.init.call_count, 1)
        self.assertEqual(run.log.call_count, 2)
        for call in run.log.call_args_list:
            values = call.args[0]
            self.assertEqual(values['execution/is_waiting'], 1)
            self.assertEqual(values['execution/is_training'], 0)
            self.assertEqual(values['monitor/source_available'], 1)
            self.assertNotIn('optimizer_step', values)
        self.assertEqual(run.summary['execution/status'], 'waiting_for_turn')
        gpu.assert_not_called()
        run.finish.assert_not_called()

    def test_future_fold_without_report_does_not_create_cloud_run(self):
        batch = {'ready': False, 'events': [], 'cursor': [0, 0, 0], 'more': False, 'status': None}
        with tempfile.TemporaryDirectory() as directory:
            run, wandb, gpu = self.exercise(directory, [batch, batch])
            self.assertFalse((Path(directory)/'cursor').exists())
        wandb.init.assert_not_called()
        gpu.assert_not_called()
        run.log.assert_not_called()

    def test_reader_error_keeps_heartbeat_but_clears_training_claim(self):
        batch = {'ready': True, 'events': [], 'cursor': [1, 1, 0], 'more': False,
                 'status': 'running', 'execution': {'status': 'unverified', 'worker_alive': None}}
        with tempfile.TemporaryDirectory() as directory:
            run, _, gpu = self.exercise(directory, [batch, OSError('private source unavailable')])
        last = run.log.call_args.args[0]
        self.assertEqual(last['monitor/source_available'], 0)
        self.assertEqual(last['execution/worker_alive'], -1)
        self.assertEqual(last['execution/is_training'], 0)
        self.assertEqual(run.summary['execution/status'], 'source_unavailable')
        gpu.assert_not_called()

    def test_saved_running_does_not_override_worker_check_or_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder/'supervisor.json').write_text('{"status":"running","worker_pid":123}')
            with patch('scripts.wandb_metrics.worker_alive', return_value=False):
                self.assertEqual(execution_status(folder, {'status': 'running'})['status'], 'inactive')
                self.assertEqual(execution_status(folder, {'status': 'failed'})['status'], 'needs_attention')
            (folder/'health.json').write_text('{"phase":"validation"}')
            with patch('scripts.wandb_metrics.worker_alive', return_value=True):
                self.assertEqual(execution_status(folder, {'status': 'running'})['status'], 'validating')
            self.assertIsNone(execution_status(folder, {}, verify_process=False)['worker_alive'])

    def test_process_identity_matches_script_and_output_not_only_pid(self):
        with tempfile.TemporaryDirectory() as directory, patch('scripts.wandb_metrics.sys.platform', 'linux'):
            root = Path(directory)
            process = root/'123'
            (process/'cwd').mkdir(parents=True)
            folder = root/'run'
            command = ['python', '/code/train_replacement.py', '--output', str(folder.resolve())]
            (process/'cmdline').write_bytes('\0'.join(command).encode())
            self.assertTrue(worker_alive(123, folder, root))
            self.assertFalse(worker_alive(123, root/'other_run', root))
            (process/'cmdline').write_bytes(b'python\0unrelated.py')
            self.assertFalse(worker_alive(123, folder, root))
            self.assertIsNone(worker_alive(123, folder, root/'missing_proc'))
            with patch('scripts.wandb_metrics.sys.platform', 'win32'):
                self.assertIsNone(worker_alive(123, folder, root))
