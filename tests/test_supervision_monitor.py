import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from tests.test_supervision_trends import metrics, report
from unibrain_agent.supervision_monitor import once, output_lock


class SupervisionMonitorTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / 'experiments'
        self.root.mkdir()
        self.output = self.root.parent / 'observer'
        self.campaign = self.root / 'campaign.json'
        self.campaign.write_text(json.dumps({'pairs': ['fixture/round1/paired_manifest.json']}))
        self.pair = self.add_pair('fixture/round1')

    def add_pair(self, relative):
        folder = self.root / relative
        folder.mkdir(parents=True)
        jobs = []
        for arm in ('original', 'agent'):
            run = folder / arm
            run.mkdir()
            (run / 'report.json').write_text(json.dumps(report([metrics()])))
            (run / 'last.pt').write_bytes(b'private checkpoint must never be read')
            jobs.append({'name': arm, 'output': str(run)})
        manifest = folder / 'paired_manifest.json'
        manifest.write_text(json.dumps({'dataset': 'fixture', 'fold': 1, 'jobs': jobs}))
        return manifest

    def update(self, arm, change):
        path = self.pair.parent / arm / 'report.json'
        value = json.loads(path.read_text())
        change(value)
        path.write_text(json.dumps(value))

    def variant(self):
        releases = {}
        for arm in ('original', 'agent'):
            path = self.root / (arm + '_release.json')
            path.write_text(json.dumps({'version': arm}))
            releases[arm] = {'manifest': path.name, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                             'commit': arm + '_commit'}
        spec = {'version': 1, 'releases': releases, 'groups': [{'name': 'candidate', 'pairs': [{
            'manifest': self.pair.relative_to(self.root).as_posix(),
            'sha256': hashlib.sha256(self.pair.read_bytes()).hexdigest(),
            'releases': {'original': 'original', 'agent': 'agent'}}]}]}
        self.campaign.write_text(json.dumps(spec))
        return spec

    def test_variant_campaign_preserves_arm_identity_and_is_idempotent(self):
        self.variant()
        result = once(self.campaign, self.output)
        self.assertEqual(result['errors'], [])
        self.assertEqual(result['total_events'], 3)
        self.assertEqual(once(self.campaign, self.output)['created_events'], [])
        artifacts = [json.loads(p.read_text()) for p in (self.output / 'events').glob('*.json')]
        pair = next(row for row in artifacts if row['stream'] == 'paired')
        self.assertNotEqual(*pair['provenance'])
        self.assertTrue(all(row['never_mutates_training'] for row in artifacts))

    def test_variant_tampered_pair_or_release_is_not_observed(self):
        for target in ('pair', 'release'):
            with self.subTest(target=target):
                self.variant()
                path = self.pair if target == 'pair' else self.root / 'agent_release.json'
                old = path.read_bytes()
                path.write_bytes(old + b' ')
                result = once(self.campaign, self.output)
                self.assertEqual(result['total_events'], 0)
                self.assertEqual(result['errors'][0]['kind'], 'pair_read_or_validation_failed')
                path.write_bytes(old)

    def test_variant_release_escape_is_rejected(self):
        spec = self.variant()
        outside = self.root.parent / 'outside.json'
        outside.write_text('{}')
        spec['releases']['agent'].update(manifest=str(outside), sha256=hashlib.sha256(outside.read_bytes()).hexdigest())
        self.campaign.write_text(json.dumps(spec))
        result = once(self.campaign, self.output)
        self.assertEqual(result['total_events'], 0)
        self.assertEqual(len(result['errors']), 1)

    def test_variant_duplicate_pair_is_reported(self):
        spec = self.variant()
        spec['groups'][0]['pairs'] *= 2
        self.campaign.write_text(json.dumps(spec))
        result = once(self.campaign, self.output)
        self.assertEqual(result['total_events'], 3)
        self.assertEqual(len(result['errors']), 1)

    def test_once_restart_and_runtime_updates_do_not_duplicate_events(self):
        result = once(self.campaign, self.output)
        self.assertEqual(result['total_events'], 3)
        old = {path.name: path.read_bytes() for path in (self.output / 'events').iterdir()}
        self.update('agent', lambda value: value['config'].update(max_steps=100, resume='/private/checkpoint'))
        self.update('agent', lambda value: value['audit'].update(master_integrity={'cache_hits': 100}, template_paths=['/new/location']))
        result = once(self.campaign, self.output)
        self.assertEqual(result['created_events'], [])
        self.assertEqual({path.name: path.read_bytes() for path in (self.output / 'events').iterdir()}, old)
        self.assertEqual(result['backend'], 'rules')
        self.assertTrue(result['never_mutates_training'])
        self.assertEqual(result['llm_calls'], 0)

    def test_new_epoch_and_new_provenance_create_distinct_immutable_records(self):
        once(self.campaign, self.output)
        for arm in ('original', 'agent'):
            self.update(arm, lambda value: value['history'].append({'epoch': 2, 'validation': metrics(.17, .38, .14)}))
        result = once(self.campaign, self.output)
        self.assertEqual(len(result['created_events']), 3)
        for arm in ('original', 'agent'):
            self.update(arm, lambda value: value['audit']['data_hashes'].update(master='b' * 64))
        self.assertEqual(len(once(self.campaign, self.output)['created_events']), 6)

    def test_crash_after_artifact_before_state_recovers_without_rewriting(self):
        once(self.campaign, self.output)
        state_path = self.output / 'state.json'
        state = json.loads(state_path.read_text())
        key, filename = state['processed'].popitem()
        artifact = self.output / 'events' / filename
        before = artifact.read_bytes()
        state_path.write_text(json.dumps(state))
        result = once(self.campaign, self.output)
        self.assertEqual(result['total_events'], 3)
        self.assertEqual(result['created_events'], [])
        self.assertEqual(artifact.read_bytes(), before)
        self.assertIn(key, json.loads(state_path.read_text())['processed'])

    def test_bad_pair_does_not_stop_other_pairs_and_recovers(self):
        self.add_pair('fixture/round2')
        self.campaign.write_text(json.dumps({'pairs': ['fixture/round1/paired_manifest.json', 'fixture/round2/paired_manifest.json']}))
        path = self.pair.parent / 'original/report.json'
        original = path.read_bytes()
        path.write_text('{broken')
        result = once(self.campaign, self.output)
        self.assertEqual(result['total_events'], 4)
        self.assertEqual(len(result['errors']), 1)
        path.write_bytes(original)
        result = once(self.campaign, self.output)
        self.assertEqual(result['total_events'], 6)
        self.assertEqual(result['errors'], [])

    def test_output_root_and_input_escape_are_rejected(self):
        for output in (self.root, self.root / 'monitor', self.root.parent):
            with self.assertRaisesRegex(ValueError, 'disjoint'):
                once(self.campaign, output)
        spec = json.loads(self.pair.read_text())
        spec['jobs'][0]['output'] = str(self.root.parent / 'private_other_run')
        self.pair.write_text(json.dumps(spec))
        result = once(self.campaign, self.output)
        self.assertEqual(result['errors'][0]['kind'], 'run_read_or_validation_failed')
        self.assertNotIn('private_other_run', json.dumps(result))

    def test_lane_requires_explicit_trusted_root(self):
        lane = self.root / 'lanes/small'
        lane.mkdir(parents=True)
        campaign = lane / 'campaign.json'
        campaign.write_text(json.dumps({'pairs': ['../../fixture/round1/paired_manifest.json']}))
        result = once(campaign, self.output)
        self.assertEqual(result['total_events'], 0)
        self.assertEqual(len(result['errors']), 1)
        result = once(campaign, self.output.parent / 'lane_observer', root=self.root)
        self.assertEqual(result['total_events'], 3)

    def test_test_predictions_are_not_decoded_or_exported(self):
        self.update('agent', lambda value: value.update(test={'cases': [{'id': 'private_test_subject'}]}))
        original_loads = json.loads

        def load(value, *args, **kwargs):
            self.assertNotIn('private_test_subject', value)
            return original_loads(value, *args, **kwargs)

        with patch('unibrain_agent.supervision_monitor.json.loads', side_effect=load):
            result = once(self.campaign, self.output)
        self.assertEqual(result['total_events'], 3)
        for path in (self.output / 'events').iterdir():
            self.assertNotIn('private_test_subject', path.read_text())
            self.assertEqual(json.loads(path.read_text())['review']['backend'], 'rules')

    def test_live_duplicate_observer_cannot_acquire_output_lock(self):
        with output_lock(self.output):
            with self.assertRaises(OSError):
                once(self.campaign, self.output)
        self.assertEqual(once(self.campaign, self.output)['total_events'], 3)

    def test_missing_and_malformed_run_does_not_prevent_other_arm_observation(self):
        path = self.pair.parent / 'original/report.json'
        path.unlink()
        result = once(self.campaign, self.output)
        self.assertEqual(result['total_events'], 1)
        self.assertEqual(result['errors'], [])
        path.write_text(json.dumps({'config': None, 'audit': None}))
        result = once(self.campaign, self.output)
        self.assertEqual(result['total_events'], 1)
        self.assertEqual(result['errors'][0]['arm'], 'original')

    def test_cli_once_is_portable_and_has_no_torch_or_provider_import(self):
        script = Path(__file__).resolve().parents[1] / 'scripts/monitor_supervision.py'
        command = [sys.executable, str(script), str(self.campaign), '--output', str(self.output), '--once']
        process = subprocess.run(command, capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(process.stdout)['total_events'], 3)
        command += ['--interval', '1']
        self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)
        code = 'import unibrain_agent.supervision_monitor,sys; assert "torch" not in sys.modules; assert "unibrain_agent.providers" not in sys.modules'
        subprocess.run([sys.executable, '-c', code], check=True)


if __name__ == '__main__':
    unittest.main()
