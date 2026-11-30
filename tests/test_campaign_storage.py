import json
import os
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from scripts.audit_campaign_storage import estimate, update_sample


class CampaignStorageTests(unittest.TestCase):
    def test_logical_and_allocated_bytes_are_distinct(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'updates.jsonl'
            path.write_bytes(b'{"step":1,"losses":{}}\n')
            length = path.stat().st_size
            for blocks in (0, 2, None):
                stat = SimpleNamespace(st_size=length)
                if blocks is not None:
                    stat.st_blocks = blocks
                with patch.object(Path, 'stat', return_value=stat):
                    result = update_sample(path)
                self.assertEqual(result['file_bytes'], length)
                self.assertEqual(result['allocated_bytes'], blocks * 512 if blocks is not None else None)
                self.assertEqual(result['sampled_update_records'], 1)

    def test_counts_actual_updates_and_excludes_resume_or_incomplete_records(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'updates.jsonl'
            update = json.dumps({'step': 7, 'losses': {'segmentation': .2}}).encode() + b'\n'
            path.write_bytes(b'{"event":"resume"}\n' + update + b'{"step":8')
            sample = update_sample(path, full_scan=True)
            self.assertEqual(sample['sampled_update_records'], 1)
            self.assertEqual(sample['sampled_update_bytes'], len(update))
            self.assertEqual(sample['latest_logged_step'], 7)
            self.assertEqual(sample['other_records'], 1)
            self.assertTrue(sample['incomplete_last_record'])
            self.assertEqual(sample['bytes_read'], path.stat().st_size)

    def test_projection_uses_logged_step_and_deduplicates_checkpoint_hardlinks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pair = {'dataset': 'fixture', 'fold': 1, 'epochs': 1000, 'steps_per_epoch': 10, 'jobs': []}
            for arm in ('original', 'agent'):
                folder = root / arm
                folder.mkdir()
                (folder / 'report.json').write_text(json.dumps({'steps': 2, 'history': []}))
                (folder / 'updates.jsonl').write_text(json.dumps({'step': 9, 'losses': {'segmentation': .1}}) + '\n')
                (folder / 'last.pt').write_bytes(b'not a valid checkpoint')
                (folder / 'best.pt').write_bytes(b'best')
                if arm == 'agent':
                    (folder / 'stable.pt').write_bytes(b'stable')
                    os.link(folder / 'best.pt', folder / 'stable_best.pt')
                pair['jobs'].append({'name': arm, 'output': str(folder)})
            manifest = root / 'pair.json'
            manifest.write_text(json.dumps(pair))
            campaign = root / 'campaign.json'
            campaign.write_text(json.dumps({'pairs': ['pair.json']}))
            value = estimate(campaign)
            self.assertEqual(value['observed']['unique_checkpoint_inodes'], 5)
            self.assertEqual(value['projection']['planned_updates'], 20000)
            self.assertEqual(value['projection']['runs'][0]['remaining_updates'], 9991)
            self.assertEqual(value['status'], 'estimated')
            pair['jobs'][0]['output'] = str(root.parent / 'outside')
            manifest.write_text(json.dumps(pair))
            with self.assertRaisesRegex(ValueError, 'trusted root'):
                estimate(campaign)

    def test_bounded_tail_samples_complete_records_only(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'updates.jsonl'
            lines = [(json.dumps({'step': i, 'losses': {}, 'padding': 'x' * 90}) + '\n').encode() for i in range(100)]
            path.write_bytes(b''.join(lines))
            sample = update_sample(path, sample_bytes=4096)
            self.assertLess(sample['sampled_update_records'], 100)
            self.assertEqual(sample['latest_logged_step'], 99)
            self.assertEqual(sample['invalid_complete_records'], 0)
            self.assertLessEqual(sample['bytes_read'], 4096)


if __name__ == '__main__':
    unittest.main()
