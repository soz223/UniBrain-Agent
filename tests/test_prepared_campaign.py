import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.run_prepared_campaign import execute


class CampaignTests(unittest.TestCase):
    def test_pairs_rotate_with_unchanged_total_and_preserved_failure(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            pairs = []
            for name in ('hcp', 'aomic'):
                directory = root / name
                directory.mkdir()
                path = directory / 'paired.json'
                path.write_text(json.dumps({'dataset': name, 'fold': 1, 'epochs': 1000}))
                pairs.append(str(path.relative_to(root)))
            campaign = root / 'campaign.json'
            campaign.write_text(json.dumps({'pairs': pairs, 'epochs': 1000, 'source': 'source',
                                            'release': 'release.json', 'excluded': {'abide': 'unavailable'}}))
            seen = []
            def train(pair, directory, epoch_limit):
                seen.append((pair['dataset'], epoch_limit, pair['epochs']))
                (directory / 'queue.json').write_text('{"status":"waiting_for_turn"}')
            with patch('scripts.run_prepared_campaign.subprocess.run'), patch('scripts.run_prepared_campaign.run', train):
                execute(campaign, epoch_limit=2)
            self.assertEqual(seen, [('hcp', 1, 1000), ('aomic', 1, 1000), ('hcp', 2, 1000), ('aomic', 2, 1000)])
            self.assertEqual(json.loads((root / 'campaign_status.json').read_text())['status'], 'paused_at_requested_epoch')
            with patch('scripts.run_prepared_campaign.subprocess.run'), patch('scripts.run_prepared_campaign.run', side_effect=ValueError('gradient failed')):
                with self.assertRaisesRegex(ValueError, 'gradient failed'):
                    execute(campaign)
            self.assertEqual(json.loads((root / 'campaign_status.json').read_text())['status'], 'needs_attention')
            self.assertFalse((root / 'campaign.lock').exists())
