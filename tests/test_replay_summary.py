import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from scripts.summarize_coordination_replay import summarize


def report(repeats=2):
    rows = []
    for repeat in range(1, repeats + 1):
        for i, branch in enumerate(('null', 'fixed', 'learned')):
            rows.append({'repeat': repeat, 'branch': branch, 'reward': i * 1e-7,
                         'accepted_action_fraction': 1., 'gradient_checks_passed': True,
                         'weights': {'classification': 1. + i * .01},
                         'base_weights': {'classification': 1.},
                         'augmented_inputs_sha256': 'a' * 64,
                         'model_sha256': str(i) * 64, 'optimizer_sha256': str(i) * 64})
    return {'status': 'complete', 'input_checkpoint_unchanged': True, 'device': 'cpu', 'records': rows}


class ReplaySummaryTests(unittest.TestCase):
    def test_accepted_repeatable_updates_do_not_imply_benefit(self):
        result = summarize(report())
        self.assertEqual(result['status'], 'repeatable_on_observed_controls')
        self.assertEqual(result['branches']['learned']['model_differs_from_null'], 2)
        self.assertEqual(result['null_reward_max_abs'], 0.)
        self.assertFalse(result['performance_advantage_established'])

    def test_single_measurement_cannot_establish_repeatability(self):
        self.assertEqual(summarize(report(1))['status'], 'insufficient_repeats')
        data = report(1)
        data['records'][0]['reward'] = 1e-7
        result = summarize(data)
        self.assertEqual(result['status'], 'review_required')
        self.assertIn('nonzero_null_reward', result['issues'])

    def test_changed_inputs_rewards_or_state_require_review(self):
        for field, value in [('augmented_inputs_sha256', 'b' * 64), ('reward', 0.01),
                             ('model_sha256', 'c' * 64), ('gradient_checks_passed', False)]:
            data = report()
            data['records'][-1][field] = value
            with self.subTest(field=field):
                self.assertEqual(summarize(data)['status'], 'review_required')

    def test_incomplete_duplicate_and_invalid_measurements_are_rejected(self):
        missing = report(); missing['records'].pop()
        duplicate = report(); duplicate['records'].append(copy.deepcopy(duplicate['records'][0]))
        nonfinite = report(); nonfinite['records'][0]['reward'] = float('nan')
        unfinished = report(); unfinished['status'] = 'running'
        for data in (missing, duplicate, nonfinite, unfinished):
            with self.assertRaises(ValueError):
                summarize(data)

    def test_private_fields_are_not_copied(self):
        data = report()
        data['subject_id'] = 'private-id'
        data['records'][0]['path'] = '/private/checkpoint'
        result = str(summarize(data))
        self.assertNotIn('private-id', result)
        self.assertNotIn('/private/checkpoint', result)

    def test_cli_preserves_existing_evidence_and_records_source_digest(self):
        with tempfile.TemporaryDirectory() as directory:
            source, output = (Path(directory) / name for name in ('report.json', 'summary.json'))
            source.write_text(json.dumps(report()), encoding='utf-8')
            script = Path(__file__).resolve().parents[1] / 'scripts/summarize_coordination_replay.py'
            command = [sys.executable, str(script), str(source), '--output', str(output)]
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            original = output.read_bytes()
            self.assertEqual(json.loads(original)['source_report_sha256'],
                             hashlib.sha256(source.read_bytes()).hexdigest())
            self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)
            self.assertEqual(output.read_bytes(), original)
