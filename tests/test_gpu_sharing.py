import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from unibrain_agent import gpu_sharing as gpu
from unibrain_agent.worker_lifecycle import GPUUnavailable


class SharingTests(unittest.TestCase):
    def view(self, free=80000, clients=(), total=80000):
        return {'gpu': 'GPU-test', 'total_mib': total, 'free_mib': free,
                'used_mib': total - free, 'utilization': 0, 'clients': list(clients)}

    def test_capacity_reserves_unallocated_startup_and_validation_peaks(self):
        limits = {'max_workers': 4, 'worker_memory_mib': 24000, 'reserve_mib': 8000}
        entries = [{'id': 'a', 'process': {'pid': 10}}]
        owns = lambda pid, root: pid == root['pid']
        self.assertEqual(gpu.capacity(self.view(), [], limits)['additional_slots'], 3)
        self.assertEqual(gpu.capacity(self.view(), entries, limits)['additional_slots'], 2)
        view = self.view(60000, [{'pid': 10, 'memory_mib': 20000}])
        result = gpu.capacity(view, entries, limits, owns)
        self.assertEqual(result['unallocated_reservation_mib'], 4000)
        self.assertEqual(result['additional_slots'], 2)
        self.assertEqual(gpu.capacity(self.view(48000, total=48000), [], limits)['additional_slots'], 1)

    def test_default_is_serial_and_explicit_cap_is_respected(self):
        self.assertEqual(gpu.capacity(self.view(), [], {})['additional_slots'], 1)
        self.assertEqual(gpu.capacity(self.view(), [], {'max_workers': 2})['additional_slots'], 2)
        for value in [0, -1, True, 1.5]:
            with self.assertRaises(ValueError):
                gpu.policy({'max_workers': value})

    def test_foreign_or_same_user_unregistered_process_blocks_launch(self):
        for occupied in (1, 20000):
            view = self.view(80000 - occupied, [{'pid': 55, 'memory_mib': occupied}])
            result = gpu.capacity(view, [], {'max_workers': 3})
            self.assertEqual(result['reason'], 'unowned_compute_process')
            self.assertEqual(result['additional_slots'], 0)

    def test_peak_overrun_blocks_new_admissions(self):
        entries = [{'id': 'a', 'process': {'pid': 10}}]
        view = self.view(50000, [{'pid': 10, 'memory_mib': 30000}])
        result = gpu.capacity(view, entries, {'max_workers': 3}, lambda pid, root: True)
        self.assertEqual(result['reason'], 'worker_exceeded_memory_budget')
        self.assertEqual(result['additional_slots'], 0)

    def test_unknown_memory_and_wrong_device_fail_closed(self):
        for output in ['GPU-test, 80000, N/A, 0, 0', 'GPU-other, 80000, 80000, 0, 0']:
            with patch('subprocess.run', return_value=subprocess.CompletedProcess([], 0, output, '')):
                with self.assertRaises(RuntimeError):
                    gpu.snapshot('GPU-test')

    def test_process_identity_rejects_pid_reuse(self):
        record = gpu.identity(os.getpid())
        self.assertTrue(gpu.belongs(os.getpid(), record))
        self.assertFalse(gpu.belongs(os.getpid(), {**record, 'created': record['created'] - 1}))
        self.assertFalse(gpu.belongs(os.getpid(), {**record, 'user': 'another-user'}))

    def test_worker_requires_live_owner_token_and_reservation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'pool.json'
            owner = gpu.identity(os.getpid())
            state = {'owner': owner, 'host': socket.gethostname(), 'gpu': 'GPU-test', 'token': 'secret',
                     'limits': {'max_workers': 2}, 'workers': [{'id': 'a', 'process': owner}]}
            path.write_text(json.dumps(state))
            environment = {gpu.STATE_KEY: str(path), gpu.TOKEN_KEY: 'secret'}
            with patch.object(gpu, 'snapshot', return_value=self.view()):
                self.assertIsNotNone(gpu.shared_check('GPU-test', environment))
                with self.assertRaises(GPUUnavailable):
                    gpu.shared_check('GPU-test', {**environment, gpu.TOKEN_KEY: 'wrong'})
                with self.assertRaises(GPUUnavailable):
                    gpu.shared_check('GPU-other', environment)
                state['workers'] = []
                path.write_text(json.dumps(state))
                with self.assertRaises(GPUUnavailable):
                    gpu.shared_check('GPU-test', environment)
            self.assertIsNone(gpu.shared_check('GPU-test', {}))

    def test_worker_rechecks_external_clients_and_reserved_headroom(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'pool.json'
            owner = gpu.identity(os.getpid())
            path.write_text(json.dumps({'owner': owner, 'host': socket.gethostname(), 'gpu': 'GPU-test',
                'token': 't', 'limits': {}, 'workers': [{'id': 'a', 'process': owner}]}))
            env = {gpu.STATE_KEY: str(path), gpu.TOKEN_KEY: 't'}
            for view in [self.view(1000), self.view(79000, [{'pid': 99999999, 'memory_mib': 1000}])]:
                with patch.object(gpu, 'snapshot', return_value=view), self.assertRaises(GPUUnavailable):
                    gpu.shared_check('GPU-test', env)

    def test_device_lease_never_takes_over_an_existing_lock(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(Path, 'home', return_value=Path(directory)):
            first = gpu.DeviceLease('GPU-test')
            with first:
                payload = first.path.read_bytes()
                with self.assertRaises(FileExistsError):
                    with gpu.DeviceLease('GPU-test'):
                        pass
                self.assertEqual(first.path.read_bytes(), payload)
            self.assertFalse(first.path.exists())

    def test_device_lease_preserves_a_replaced_owner(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(Path, 'home', return_value=Path(directory)):
            lease = gpu.DeviceLease('GPU-test')
            with lease:
                lease.path.write_text(json.dumps({'token': 'changed'}))
            self.assertTrue(lease.path.exists())


if __name__ == '__main__':
    unittest.main()
