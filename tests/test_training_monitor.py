import json
import tempfile
import unittest
from pathlib import Path

from unibrain_agent.training_monitor import TrainingMonitor, MAX_ROWS, snapshot


def check_records_are_bounded_and_exclude_subjects_and_paths(tmp_path):
    (tmp_path / 'report.json').write_text(json.dumps({'status':'running', 'config':{'data':'private/path', 'dataset':'abide', 'fold':1}, 'history':[]}))
    with (tmp_path / 'updates.jsonl').open('w') as stream:
        for step in range(160):
            stream.write(json.dumps({'step':step, 'subject_id':'private_subject', 'losses':{'extraction':.2},
                'gradient_policy':{'reward_terms':None, 'weights':{'extraction':float('nan')}, 'private':'secret'}})+'\n')
        stream.write('{"step":')
    record = snapshot(tmp_path, 'run')
    assert len(record['history']) == MAX_ROWS
    assert record['history'][-1]['step'] == 159
    assert record['history'][-1]['gradient_policy']['weights']['extraction'] is None
    encoded = json.dumps(record, allow_nan=False)
    assert all(text not in encoded for text in ('private/path', 'private_subject', 'secret'))
    assert record['observed_at']


def check_only_server_registered_runs_are_readable(tmp_path):
    monitor = TrainingMonitor({'abide':{'path':'runs/abide', 'label':'ABIDE fold 1'}}, tmp_path)
    assert monitor.listing() == [{'id':'abide', 'label':'ABIDE fold 1'}]
    assert monitor.read('abide')['history'] == []
    for identifier in ('../abide', '/etc/passwd', 'unknown', 'abide%2f..'):
        with unittest.TestCase().assertRaises(ValueError):
            monitor.read(identifier)


def check_mirror_preserves_source_timestamp_and_relative_config(tmp_path):
    folder = tmp_path / 'mirror'
    folder.mkdir()
    packet = {'id':'remote', 'history':[], 'observed_at':'2026-11-12T00:00:00+00:00'}
    (folder / 'snapshot.json').write_text(json.dumps(packet))
    result = TrainingMonitor({'local':{'path':'mirror', 'label':'Remote snapshot'}}, tmp_path).read('local')
    assert result['observed_at'] == packet['observed_at']
    assert result['label'] == 'Remote snapshot'
    assert result['id'] == 'local'


class TrainingMonitorTests(unittest.TestCase):
    def test_stale_bootstrap_does_not_hide_recorded_policy_learning(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            report = {'config': {'coordination': 'taskforce'}, 'steps': 556,
                'coordination': {'mode': 'taskforce', 'policy_updates': 492},
                'stability': {'bootstrap': {'qualified': False}},
                'history': [{'epoch': 1, 'training_probe': {
                    'classification_loss': .356, 'predicted_positive_fraction': .516}}]}
            raw = json.dumps(report)
            (path / 'report.json').write_text(raw)
            (path / 'stable.pt').write_bytes(b'existence is not checkpoint validation')
            state = snapshot(path, 'agent')['agent_state']
            self.assertEqual(state['policy_learning'], 'updates_recorded')
            self.assertEqual(state['policy_updates'], 492)
            self.assertTrue(state['latest_training_probe']['qualified'])
            self.assertTrue(state['stable_checkpoint']['present'])
            self.assertFalse(state['stable_checkpoint']['contents_verified'])
            self.assertEqual(state['current_model_stability'], 'not_established')
            self.assertEqual((path / 'report.json').read_text(), raw)

    def test_later_failed_probe_is_separate_from_retained_recovery_file(self):
        from unibrain_agent.training_monitor import agent_state
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / 'stable.pt').write_bytes(b'earlier checkpoint')
            state = agent_state(path, {'config': {'coordination': 'taskforce'},
                'stability': {'bootstrap': {'qualified': True}},
                'history': [{'epoch': 1, 'training_probe': {
                    'classification_loss': .3, 'predicted_positive_fraction': .5}},
                    {'epoch': 2, 'training_probe': {
                    'classification_loss': .3, 'predicted_positive_fraction': 1.}}]}, [])
            self.assertEqual(state['latest_training_probe']['epoch'], 2)
            self.assertFalse(state['latest_training_probe']['qualified'])
            self.assertTrue(state['stable_checkpoint']['present'])
            self.assertEqual(state['policy_learning'], 'unreported')

    def test_checkpoint_existence_and_null_bootstrap_do_not_establish_qualification(self):
        from unibrain_agent.training_monitor import agent_state
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / 'stable.pt').write_bytes(b'recovery file')
            state = agent_state(path, {'coordination': {'mode': 'taskforce', 'policy_updates': 0},
                                     'stability': {'bootstrap': None}}, [])
            self.assertIsNone(state['latest_training_probe']['qualified'])
            self.assertEqual(state['policy_learning'], 'no_updates_recorded')
            self.assertIsNone(agent_state(path, {'config': {'coordination': 'none'}}, []))

    def test_policy_counter_uses_latest_record_even_after_policy_reset(self):
        from unibrain_agent.training_monitor import agent_state
        with tempfile.TemporaryDirectory() as directory:
            report = {'steps': 10, 'coordination': {'mode': 'taskforce', 'policy_updates': 8}}
            state = agent_state(directory, report, [{'step': 11, 'gradient_policy': {'policy_updates': 0}}])
            self.assertEqual(state['policy_updates'], 0)
            self.assertEqual(state['policy_counter_source'], 'updates.jsonl')
            state = agent_state(directory, report, [{'step': 9, 'gradient_policy': {'policy_updates': 3}}])
            self.assertEqual(state['policy_updates'], 8)
            self.assertEqual(state['policy_counter_source'], 'report.json')

    def test_incomplete_probe_is_unknown_and_does_not_reuse_older_qualification(self):
        from unibrain_agent.training_monitor import agent_state
        with tempfile.TemporaryDirectory() as directory:
            state = agent_state(directory, {'config': {'coordination': 'taskforce'},
                'history': [{'epoch': 1, 'training_probe': {
                    'classification_loss': .3, 'predicted_positive_fraction': .5}},
                    {'epoch': 2, 'training_probe': {'classification_loss': float('nan')}}]}, [])
            self.assertIsNone(state['latest_training_probe']['qualified'])
            self.assertEqual(state['latest_training_probe']['epoch'], 2)
            json.dumps(state, allow_nan=False)

    def test_advantage_reward_preserves_its_reference_without_private_metadata(self):
        from unibrain_agent.training_monitor import policy_record
        record = policy_record({'profile': 'unibrain_anchored',
            'reward_scope': 'other_training_subject_agent_vs_original_classification',
            'reward_terms': {'classification_advantage': 1e-6, 'baseline_classification_loss': .4,
                            'agent_classification_loss': .39999, 'validation_used': False,
                            'reference_subject': 'private-id', 'file': '/private/scan'}})
        self.assertEqual(record['reward_scope'], 'other_training_subject_agent_vs_original_classification')
        self.assertEqual(record['reward_terms']['classification_advantage'], 1e-6)
        self.assertEqual(record['reward_terms']['baseline_classification_loss'], .4)
        self.assertEqual(record['reward_terms']['agent_classification_loss'], .39999)
        self.assertFalse(record['validation_used'])
        self.assertNotIn('private', json.dumps(record))

    def test_curated_cohort_names_survive_telemetry(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            for dataset in ('abcd', 'aomic'):
                (path / 'report.json').write_text(json.dumps({'config': {'dataset': dataset}}))
                self.assertEqual(snapshot(path, 'run')['dataset'], dataset)

    def test_health_exposes_recovery_without_private_details(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / 'health.json').write_text(json.dumps({'phase': 'training', 'step': 12, 'recovery_count': 1,
                'last_recovery': {'step': 11, 'paths': ['feature_net:total', '/private'], 'optimizer_modified': False}}))
            (path / 'supervisor.json').write_text(json.dumps({'status': 'running', 'restarts': 1, 'pid': 123,
                'error': 'private token', 'max_restarts': 2}))
            result = snapshot(path, 'run')['health']
            self.assertEqual(result['recovery_count'], 1)
            self.assertEqual(result['supervisor']['restarts'], 1)
            self.assertNotIn('private', json.dumps(result))
            self.assertNotIn('pid', json.dumps(result))

    def test_training_probe_and_time_budget_are_distinct_from_validation(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            (path / 'report.json').write_text(json.dumps({
                'status': 'budget_exhausted', 'stop_reason': 'wall_time_budget',
                'training_probe': {'size': 64, 'indices': [1, 2]},
                'history': [{'epoch': 1, 'training_probe': {'auc': .8}, 'validation': {'auc': .5}}]}))
            record = snapshot(path, 'run')
        self.assertEqual(record['stop_reason'], 'wall_time_budget')
        self.assertEqual(record['training_probe_size'], 64)
        self.assertEqual(record['validation'][0]['training_probe']['auc'], .8)
        self.assertEqual(record['validation'][0]['validation']['auc'], .5)
        self.assertNotIn('indices', json.dumps(record))

    def test_core_profile_preserves_measurement_and_weight_semantics(self):
        from unibrain_agent.training_monitor import policy_record
        record = policy_record({'profile': 'paper_core', 'gradient_scope': 'all_trainable_parameters',
                                'gradient_normalization': 'l2', 'critic_action_space': 'raw_logits',
                                'weight_rule': 'softmax_div_gradient_scale', 'model_step_completed': True,
                                'gradient_parameter_elements': 300000000, 'gradient_scales': {'extraction': 5.},
                                'private': 'credential'})
        self.assertEqual(record['gradient_scope'], 'all_trainable_parameters')
        self.assertEqual(record['gradient_scales']['extraction'], 5.)
        self.assertTrue(record['model_step_completed'])
        self.assertNotIn('credential', json.dumps(record))

    def test_paper_profile_has_correct_atlas_and_segmentation_routes(self):
        from unibrain_agent.training_monitor import paper_layout
        result = paper_layout({'stages':[{'id':'parcellation','method':'Nearest atlas transfer'}]})
        self.assertIn('trilinear', result['stages'][0]['method'])
        self.assertIn(['input','segmentation'], result['forward_edges'])
        self.assertNotIn(['registration','segmentation'], result['forward_edges'])

    def test_bounded_private_fields(self):
        with tempfile.TemporaryDirectory() as folder:
            check_records_are_bounded_and_exclude_subjects_and_paths(Path(folder))

    def test_registry_boundary(self):
        with tempfile.TemporaryDirectory() as folder:
            check_only_server_registered_runs_are_readable(Path(folder))

    def test_mirror_timestamp(self):
        with tempfile.TemporaryDirectory() as folder:
            check_mirror_preserves_source_timestamp_and_relative_config(Path(folder))
