import json
from pathlib import Path
import statistics
import tempfile
import unittest
from unittest.mock import patch

from scripts.campaign_status import aggregate, latest_update, snapshot


class CampaignStatusTests(unittest.TestCase):
    def fixture(self, root):
        folder = root / 'hcp' / 'round1'
        folder.mkdir(parents=True)
        jobs = [{'name': arm, 'output': str(folder / arm)} for arm in ('original', 'agent')]
        pair = {'dataset': 'hcp', 'fold': 1, 'epochs': 1000, 'steps_per_epoch': 10, 'jobs': jobs}
        (folder / 'paired_manifest.json').write_text(json.dumps(pair))
        campaign = root / 'campaign.json'
        campaign.write_text(json.dumps({'epochs': 1000, 'pairs': ['hcp/round1/paired_manifest.json']}))
        (root / 'campaign_status.json').write_text('{"status":"running"}')
        return campaign, folder

    def test_budget_exhausted_is_waiting_not_finished_and_stale_running_is_inactive(self):
        with tempfile.TemporaryDirectory() as directory:
            campaign, folder = self.fixture(Path(directory))
            run = folder / 'original'
            run.mkdir()
            (run / 'report.json').write_text(json.dumps({'status': 'budget_exhausted', 'steps': 20}))
            (run / 'last.pt').write_bytes(b'not a readable checkpoint')
            with patch('scripts.campaign_status.process_matches', side_effect=lambda pid, script, artifact: script == 'run_prepared_campaign.py'):
                result = snapshot(campaign)
            self.assertEqual([row['status'] for row in result['runs']], ['waiting_for_turn', 'not_started'])
            self.assertFalse(result['runs'][0]['completed_fold'])
            self.assertEqual(result['completed_fold_summary'][0]['n_complete'], 0)
            with patch('scripts.campaign_status.process_matches', return_value=False):
                result = snapshot(campaign)
            self.assertEqual(result['status'], 'inactive')
            self.assertEqual(result['runs'][0]['status'], 'inactive')

    def test_live_update_selected_best_and_highest_auc_are_separate_and_private(self):
        with tempfile.TemporaryDirectory() as directory:
            campaign, folder = self.fixture(Path(directory))
            run = folder / 'agent'
            run.mkdir()
            report = {'status': 'running', 'steps': 10, 'gradient_verification': {'enabled': True, 'verified_steps': 10},
                'history': [{'epoch': 1, 'validation': {'auc': .9, 'classification_loss': .4}},
                            {'epoch': 2, 'validation': {'auc': .8, 'classification_loss': .3}}],
                'selection': {'best_epoch': 2, 'metric': 'classification_loss'},
                'best_validation': {'auc': .8}, 'coordination': {'policy_updates': 2},
                'error': 'Gradient failure for private-subject-123 at /private/data/image.npy'}
            (run / 'report.json').write_text(json.dumps(report))
            (run / 'updates.jsonl').write_text(json.dumps({'step': 25, 'epoch': 3, 'id': 'private-subject-123',
                'gradient_verification': {'enabled': True}, 'gradient_policy': {'policy_updates': 7},
                'losses': {'classification': .2}}) + '\n{"partial":')
            (run / 'health.json').write_text('{"step":999,"phase":"training"}')
            with patch('scripts.campaign_status.process_matches', return_value=True):
                result = snapshot(campaign)
            row = result['runs'][1]
            self.assertEqual(row['status'], 'running')
            self.assertEqual(row['steps'], 25)
            self.assertEqual(row['gradient_verification']['report_verified_steps'], 10)
            self.assertEqual(row['gradient_verification']['latest_verified_update'], 25)
            self.assertEqual(row['policy_updates'], 7)
            self.assertEqual(row['agent_state']['policy_learning'], 'updates_recorded')
            self.assertEqual(row['agent_state']['policy_counter_source'], 'updates.jsonl')
            self.assertIsNone(row['agent_state']['latest_training_probe']['qualified'])
            self.assertEqual(row['latest_validation']['metrics']['auc'], .8)
            self.assertEqual(row['best_validation']['epoch'], 2)
            self.assertEqual(row['highest_observed_validation_auc'], {'epoch': 1, 'auc': .9})
            encoded = json.dumps(result)
            self.assertNotIn('private-subject', encoded)
            self.assertNotIn('/private', encoded)
            self.assertNotIn(str(folder), encoded)

    def test_completed_fold_summary_uses_sample_sd_and_actual_metric_counts(self):
        rows = [{'dataset': 'hcp', 'arm': 'original', 'completed_fold': complete,
                 'best_validation': {'metrics': values}, 'test_metrics': {}}
                for complete, values in ((True, {'auc': .8, 'accuracy': .7}),
                                         (True, {'auc': .9}), (False, {'auc': 1.}))]
        result = aggregate(rows)[0]
        self.assertEqual((result['n_complete'], result['n_planned']), (2, 3))
        self.assertEqual(result['best_validation']['auc']['n'], 2)
        self.assertAlmostEqual(result['best_validation']['auc']['mean'], .85)
        self.assertEqual(result['best_validation']['auc']['sd'], statistics.stdev([.8, .9]))
        self.assertEqual(result['best_validation']['accuracy'], {'n': 1, 'mean': .7, 'sd': None})

    def test_update_tail_ignores_old_records_and_non_objects(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'updates.jsonl'
            path.write_bytes(b'{"step":999}\n' + b'x' * 300000 + b'\n{"step":12}\n7\n[]\n{"step":')
            self.assertEqual(latest_update(path), {'step': 12})

    def test_initial_gpu_wait_and_invalid_report_are_visible(self):
        with tempfile.TemporaryDirectory() as directory:
            campaign, folder = self.fixture(Path(directory))
            (folder / 'queue.json').write_text('{"active":"original","status":"waiting_for_gpu"}')
            with patch('scripts.campaign_status.process_matches', side_effect=lambda pid, script, artifact: script == 'run_prepared_campaign.py'):
                result = snapshot(campaign)
            self.assertEqual(result['runs'][0]['status'], 'waiting_for_gpu')
            run = folder / 'agent'
            run.mkdir()
            (run / 'report.json').write_text('not json')
            with patch('scripts.campaign_status.process_matches', return_value=False):
                result = snapshot(campaign)
            self.assertEqual(result['runs'][1]['status'], 'needs_attention')
            self.assertEqual(result['runs'][1]['errors'][0]['kind'], 'unreadable_or_invalid_json')

    def test_lane_requires_an_explicit_common_root_and_still_rejects_escape(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            campaign, _ = self.fixture(root)
            lane = root / 'lanes' / 'small'
            lane.mkdir(parents=True)
            path = lane / 'campaign.json'
            spec = json.loads(campaign.read_text())
            spec['pairs'] = ['../../hcp/round1/paired_manifest.json']
            path.write_text(json.dumps(spec))
            with self.assertRaisesRegex(ValueError, 'trusted root'):
                snapshot(path)
            with patch('scripts.campaign_status.process_matches', return_value=False):
                self.assertEqual(len(snapshot(path, root)['runs']), 2)
            spec['pairs'] = ['../../../outside.json']
            path.write_text(json.dumps(spec))
            with self.assertRaisesRegex(ValueError, 'trusted root'):
                snapshot(path, root)

    def test_aggregate_manifest_sees_workers_owned_by_another_scheduler(self):
        with tempfile.TemporaryDirectory() as directory:
            campaign, folder = self.fixture(Path(directory))
            (folder / 'original').mkdir()
            (folder / 'original' / 'supervisor.json').write_text('{"worker_pid":123}')
            with patch('scripts.campaign_status.process_matches', side_effect=lambda pid, script, artifact: pid == 123):
                result = snapshot(campaign)
            self.assertFalse(result['scheduler_alive'])
            self.assertEqual(result['active_workers'], 1)
            self.assertEqual(result['status'], 'running')
