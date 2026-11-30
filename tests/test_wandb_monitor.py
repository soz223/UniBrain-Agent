import importlib
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import subprocess
import sys
import unittest
from unittest.mock import Mock, patch

from scripts.wandb_metrics import execution_status, worker_alive, quality_status, read_batch
from tests.test_supervision_trends import metrics, report

with patch.dict('sys.modules', {'wandb': SimpleNamespace()}):
    monitor = importlib.import_module('scripts.wandb_monitor')


class StopMonitor(Exception):
    pass


class WandbMonitorTests(unittest.TestCase):
    def test_restart_republishes_last_validation_once_when_cursor_already_advanced(self):
        last = {'epoch': 18, 'val/auc': .91}
        batch = {'ready': True, 'events': [], 'cursor': [10, 10008, 18], 'more': False,
                 'status': 'budget_exhausted', 'latest_validation': last}
        with tempfile.TemporaryDirectory() as directory:
            run, _, _ = self.exercise(directory, [batch, batch])
        self.assertEqual([c.args[0] for c in run.log.call_args_list if 'epoch' in c.args[0]], [last])
        batch['events'] = [last]
        with tempfile.TemporaryDirectory() as directory:
            run, _, _ = self.exercise(directory, [batch])
        self.assertEqual([c.args[0] for c in run.log.call_args_list if 'epoch' in c.args[0]], [last])

    def test_reader_exposes_latest_validation_after_cursor(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            value = report([metrics(), metrics()])
            value['history'][-1]['validation']['auc'] = .91
            value['test'] = {'id': 'private-test-person'}
            (root / 'report.json').write_text(json.dumps(value))
            batch = read_batch(root, 0, 0, 2, verify_process=False)
            self.assertEqual(batch['events'], [])
            self.assertEqual(batch['latest_validation']['epoch'], 2)
            self.assertEqual(batch['latest_validation']['val/auc'], .91)
            self.assertNotIn('private-test-person', json.dumps(batch))

    def test_quality_screening_is_separate_from_worker_liveness(self):
        quality = quality_status(report([metrics(), metrics(.01, .01, .01)]))
        self.assertEqual(quality['status'], 'review_recommended')
        self.assertIn('moving_target_shrinkage_risk', quality['issues'])
        run = Mock()
        run.summary = {}
        monitor.heartbeat(run, {'status': 'training', 'worker_alive': True}, True, quality)
        self.assertEqual(run.summary['execution/status'], 'training')
        self.assertEqual(run.summary['quality/status'], 'review_recommended')
        self.assertEqual(run.log.call_args.args[0]['execution/needs_attention'], 0)
        self.assertEqual(run.log.call_args.args[0]['quality/review_recommended'], 1)
        self.assertTrue(run.summary['quality/advisory_only'])

    def test_quality_never_labels_missing_history_or_source_as_healthy(self):
        run = Mock()
        run.summary = {}
        quality = quality_status(report([metrics()]))
        self.assertEqual(quality['status'], 'insufficient_history')
        monitor.heartbeat(run, {'status': 'waiting_for_turn'}, True, quality)
        self.assertEqual(run.log.call_args.args[0]['quality/review_recommended'], -1)
        monitor.heartbeat(run, {}, False, quality)
        self.assertEqual(run.summary['quality/status'], 'source_unavailable')
        self.assertEqual(run.log.call_args.args[0]['quality/observed_epoch'], -1)

    def test_quality_without_flags_is_not_an_acceptance_claim(self):
        value = report([metrics(), metrics()])
        for row in value['history']:
            row['validation'].update(diagnostic_target_subject_dice=.5, diagnostic_foreground_outside_fraction=.01)
        value['test'] = {'id': 'private-subject', 'auc': 1.0}
        quality = quality_status(value)
        self.assertEqual(quality['status'], 'no_flags_in_window')
        self.assertEqual(quality['epoch'], 2)
        self.assertNotIn('private-subject', json.dumps(quality))

    def test_missing_metrics_remain_unknown(self):
        value = report([metrics(), metrics()])
        value['history'][-1]['validation'] = {'auc': .9}
        quality = quality_status(value)
        self.assertEqual(quality['status'], 'insufficient_metrics')
        self.assertIn('segmentation_loss', quality['missing_metrics'])

    def test_invalid_quality_history_does_not_raise_into_telemetry(self):
        value = report([metrics(), metrics()])
        value['history'][1]['epoch'] = 1
        self.assertEqual(quality_status(value)['status'], 'invalid_history')

    def test_standalone_remote_reader_works_without_quality_module(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reader = root / 'reader.py'
            reader.write_bytes((Path(__file__).resolve().parents[1] / 'scripts/wandb_metrics.py').read_bytes())
            folder = root / 'run'
            folder.mkdir()
            process = subprocess.run([sys.executable, str(reader), str(folder), '0', '0', '0'],
                                     cwd=root, capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(process.stdout)['quality']['status'], 'unavailable')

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
