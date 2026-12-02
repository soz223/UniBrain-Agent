import json
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

from scripts import run_shared_campaign as shared
from scripts import run_variant_campaign as variant
from unibrain_agent import gpu_sharing as gpu
from unibrain_agent.shared_job import execute
import test_variant_campaign as fixtures


class SharedCampaignTests(unittest.TestCase):
    setUp = fixtures.VariantCampaignTests.setUp
    write = fixtures.VariantCampaignTests.write
    pair = fixtures.VariantCampaignTests.pair
    manifest = fixtures.VariantCampaignTests.manifest

    def fixture(self, datasets=('hcp',), epochs=1):
        for name in ('old', 'new'):
            (self.root / name / 'unibrain_agent').mkdir()
            (self.root / name / 'unibrain_agent/gpu_sharing.py').touch()
        pairs = [self.pair(name, epochs=epochs) for name in datasets]
        spec = self.manifest([{'name': name, 'pairs': [pair]} for name, pair in zip(datasets, pairs)],
                             gpu_pool={'max_workers': 2, 'worker_memory_mib': 24000, 'reserve_mib': 8000})
        return shared.load(spec['path'])

    def exercise(self, spec, fail_arm=None, foreign_once=False):
        live, observed = [], []
        maximum = [0]

        class FakeChild:
            def __init__(child, command, environment, log):
                task = json.loads(Path(command[-1]).read_text())
                child.task = task
                child.process = child
                child.returncode = None
                child.identity = {'pid': len(observed) + 100, 'created': 1, 'user': 'test'}
                child.pid = child.identity['pid']
                child.ticks = 0
                live.append(child)
                maximum[0] = max(maximum[0], len(live))
                observed.append((task['job']['name'], task['target_steps']))

            def poll(child):
                return child.returncode

            def wait(child, timeout=None):
                child.terminate()
                return child.returncode

            def terminate(child):
                child.returncode = -15

            def finish(child):
                if child in live:
                    live.remove(child)

        def tick(delay):
            for child in live:
                child.ticks += 1
                if child.ticks < 2:
                    continue
                job, target = child.task['job'], child.task['target_steps']
                folder = Path(job['output'])
                if job['name'] == fail_arm and folder.parent.parent.name == 'hcp':
                    child.returncode = 1
                    continue
                self.write(folder / 'report.json', {'status': 'budget_exhausted', 'steps': target,
                    'architecture': {'initial_state_sha256': 'same'},
                    'history': [{'epoch': target // 3, 'validation': {'auc': .7}}]})
                (folder / 'last.pt').touch()
                child.returncode = 0

        def view(device):
            nonlocal foreign_once
            clients = []
            if foreign_once:
                foreign_once = False
                clients = [{'pid': 99999999, 'memory_mib': 100}]
            return {'gpu': device, 'total_mib': 80000, 'free_mib': 80000, 'used_mib': 0, 'utilization': 0, 'clients': clients}

        with patch.object(Path, 'home', return_value=self.root), patch.object(variant, 'verify_job_release', return_value={}):
            result = shared.run(spec, probe=view, launcher=FakeChild, sleep=tick)
        return result, maximum[0], observed

    def test_two_arms_overlap_then_continue_complete_epochs(self):
        spec = self.fixture(epochs=2)
        result, maximum, observed = self.exercise(spec)
        self.assertEqual(maximum, 2)
        self.assertEqual(result['status'], 'complete')
        self.assertEqual(observed, [('original', 3), ('agent', 3), ('original', 6), ('agent', 6)])
        self.assertFalse((spec['state_dir'] / 'controller.lock').exists())
        self.assertFalse(any(variant.lease_path(output).exists() for output in spec['outputs']))

    def test_failed_pair_is_quarantined_and_other_pairs_continue(self):
        spec = self.fixture(datasets=('hcp', 'aomic'))
        result, maximum, _ = self.exercise(spec, fail_arm='agent')
        self.assertEqual(result['status'], 'needs_attention')
        self.assertEqual(len(result['quarantined']), 1)
        self.assertEqual(maximum, 2)
        other = next(group for group in spec['groups'] if group['name'] == 'aomic')['pairs'][0]
        self.assertTrue(variant.pair_progress(other)['complete'])

    def test_foreign_process_wait_and_single_slot_policy(self):
        spec = self.fixture()
        spec['limits']['max_workers'] = 1
        result, maximum, _ = self.exercise(spec, foreign_once=True)
        self.assertEqual(result['status'], 'complete')
        self.assertEqual(maximum, 1)

    def test_live_output_lease_prevents_second_controller(self):
        spec = self.fixture()
        with variant.Leases(spec), self.assertRaises(RuntimeError):
            shared.run(spec)

    def test_old_worker_release_is_rejected(self):
        spec = self.fixture()
        (self.root / 'old/unibrain_agent/gpu_sharing.py').unlink()
        with self.assertRaisesRegex(ValueError, 'shared GPU protocol'):
            shared.load(spec['path'])

    def test_prepare_builds_portable_commands_and_verified_release_bindings(self):
        import numpy as np
        from scripts import run_prepared_campaign as prepared
        cohort = self.root / 'data/hcp'
        indices = cohort / 'rounds/round1'
        indices.mkdir(parents=True)
        np.save(indices / 'train_indices.npy', np.arange(4))
        registry = self.root / 'data/registry.json'
        self.write(registry, {'hcp': {'path': 'hcp', 'training_allowed': True},
                              'retired': {'path': 'retired', 'training_allowed': False}})
        args = SimpleNamespace(registry=registry, output=self.root / 'fresh_campaign', source=self.root / 'source_old',
            gpu='GPU-test', epochs=1000, folds=[1], max_workers=2, worker_memory_mib=24576, reserve_mib=8192)

        def create_release(command, **unused):
            self.assertEqual(command[-1], '--create')
            self.write(Path(command[-2]), {'code': {}, 'upstream_lf': {}, 'packages': {}})

        with patch.object(prepared.subprocess, 'run', side_effect=create_release), redirect_stdout(io.StringIO()):
            shared.prepare(args)
        spec = shared.load(args.output / 'shared_campaign.json')
        self.assertEqual(spec['limits']['max_workers'], 2)
        self.assertEqual(len(spec['groups']), 1)
        pair = spec['groups'][0]['pairs'][0]['spec']
        self.assertEqual(pair['epochs'], 1000)
        self.assertEqual(pair['steps_per_epoch'], 4)
        self.assertEqual({job['environment']['CUDA_VISIBLE_DEVICES'] for job in pair['jobs']}, {'GPU-test'})
        before = sorted(path.relative_to(self.root).as_posix() for path in self.root.rglob('*'))
        shared.plan(spec)
        self.assertEqual(before, sorted(path.relative_to(self.root).as_posix() for path in self.root.rglob('*')))

    def test_real_concurrent_processes_complete_and_release_outputs(self):
        spec = self.fixture(epochs=2)
        worker = self.root / 'cpu_epoch.py'
        worker.write_text('''import json,sys,time
from pathlib import Path
spec=json.loads(Path(sys.argv[1]).read_text())
folder=Path(spec['job']['output'])
folder.mkdir(exist_ok=True)
started=time.time()
time.sleep(.4)
target=spec['target_steps']
(folder/'last.pt').write_text('synthetic checkpoint')
(folder/'report.json').write_text(json.dumps({'status':'budget_exhausted','steps':target,
 'architecture':{'initial_state_sha256':'matched'},
 'history':[{'epoch':target//3,'validation':{'auc':.5}}]}))
with (folder/'cpu_intervals.jsonl').open('a') as log:
 log.write(json.dumps([started,time.time()])+'\\n')
''')
        def launcher(command, environment, log):
            return shared.Child([sys.executable, str(worker), command[-1]], environment, log)

        view = {'gpu': 'GPU-test', 'total_mib': 80000, 'free_mib': 80000,
                'used_mib': 0, 'utilization': 0, 'clients': []}
        with patch.object(Path, 'home', return_value=self.root), patch.object(variant, 'verify_job_release', return_value={}):
            result = shared.run(spec, probe=lambda _: view, launcher=launcher, sleep=lambda _: time.sleep(.02))
        self.assertEqual(result['status'], 'complete')
        intervals = [[json.loads(line) for line in (output / 'cpu_intervals.jsonl').read_text().splitlines()]
                     for output in spec['outputs']]
        self.assertEqual([len(rows) for rows in intervals], [2, 2])
        self.assertLess(max(intervals[0][0][0], intervals[1][0][0]), min(intervals[0][0][1], intervals[1][0][1]))
        self.assertEqual(result['active'], [])
        self.assertFalse(any(variant.lease_path(output).exists() for output in spec['outputs']))


class SharedJobTests(unittest.TestCase):
    def test_real_cpu_worker_warmup_and_checkpoint_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            worker = root / 'worker.py'
            worker.write_text('''import argparse,json
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--output',type=Path)
p.add_argument('--max-steps',type=int)
p.add_argument('--resume')
p.add_argument('--verify-gradients',action='store_true')
a=p.parse_args()
if a.resume:
    assert Path(a.resume).is_file()
else:
    assert not a.output.exists()
a.output.mkdir(exist_ok=True)
(a.output/'last.pt').write_text('synthetic checkpoint')
(a.output/'report.json').write_text(json.dumps({'status':'budget_exhausted','steps':a.max_steps}))
''')
            folder = root / 'experiment'
            job = {'command': [sys.executable, str(worker), '--output', str(folder), '--verify-gradients'],
                   'output': str(folder), 'cwd': str(root), 'environment': {}, 'max_restarts': 0}
            actual_sleep = time.sleep
            with patch('unibrain_agent.shared_job.gpu_available'), patch('unibrain_agent.training_supervisor.gpu_available'), \
                 patch('time.sleep', side_effect=lambda seconds: actual_sleep(min(seconds, .02))):
                result = execute({'job': job, 'target_steps': 6}, root)
            self.assertEqual(result['status'], 'budget_exhausted')
            self.assertEqual(json.loads((folder / 'report.json').read_text())['steps'], 6)
            self.assertFalse((folder / 'supervisor.lock').exists())

    def test_real_owned_child_cleanup_does_not_touch_unrelated_process(self):
        with tempfile.TemporaryDirectory() as directory:
            unrelated = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])
            child = None
            try:
                child = shared.Child([sys.executable, '-c', 'import time; time.sleep(30)'], {}, Path(directory) / 'child.log')
                self.assertTrue(gpu.alive(child.identity))
                child.finish()
                self.assertIsNotNone(child.process.poll())
                self.assertIsNone(unrelated.poll())
            finally:
                unrelated.terminate()
                unrelated.wait()


if __name__ == '__main__':
    unittest.main()
