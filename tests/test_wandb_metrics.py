import json
from pathlib import Path
import tempfile
import unittest

from scripts.wandb_metrics import read_batch


class WandbMetricsTests(unittest.TestCase):
    def test_advantage_and_policy_counts_survive_incremental_export(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / 'report.json').write_text(json.dumps({'status': 'running'}))
            row = {'step': 66, 'losses': {'classification': .3}, 'subject_id': 'restricted',
                   'gradient_policy': {'policy_updates': 2, 'actor_optimizer_steps': 8,
                       'critic_optimizer_steps': 8, 'reward': 1e-6,
                       'reward_terms': {'classification_advantage': 1e-6,
                           'baseline_classification_loss': .31, 'agent_classification_loss': .3,
                           'reference_subject': 'restricted'}, 'weights': {'classification': 1.02}}}
            (folder / 'updates.jsonl').write_text(json.dumps(row) + '\n')
            batch = read_batch(folder, 0, 0, 0)
            event = batch['events'][0]
            self.assertEqual(event['agent/policy_updates'], 2)
            self.assertEqual(event['agent/classification_advantage'], 1e-6)
            self.assertEqual(event['agent/baseline_classification_loss'], .31)
            self.assertEqual(event['weight/classification'], 1.02)
            self.assertNotIn('restricted', json.dumps(event))
            self.assertEqual(read_batch(folder, *batch['cursor'])['events'], [])


if __name__ == '__main__':
    unittest.main()
