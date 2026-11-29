import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from unibrain_agent.paired_analysis import compare, paired_cases


class PairedAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.paths = {key: Path(self.folder.name) / (key + ".json") for key in ("a", "b")}
        self.record = {"status": "complete", "steps": 8, "config": {"dataset": "fixture", "fold": 1, "seed": 17, "epochs": 2,
                                                       "method": "original", "setting": "original"},
                       "audit": {"data_hashes": {f"adhd_{split}_sample.npy": "a" * 64 for split in ('train', 'val', 'test')},
                                 "source": [{'repository': 'fixture', 'commit': 'd' * 40, 'verified_clean': True}],
                                 "splits": {'train': 4, 'val': 4, 'test': 4}},
                       "test": {"sample_count": 4, "full_split_count": 4,
                                "checkpoint_sha256": "c" * 64,
                                "cases": [{"id": str(i), "label": i % 2, "probability": .8 if i % 2 else .2} for i in range(4)]}}
        for path in self.paths.values():
            path.write_text(json.dumps(self.record), encoding="utf-8")

    def test_equal_models_have_exact_zero_paired_difference(self):
        report = compare([self.paths], repetitions=100)
        for metric in report["metrics"].values():
            self.assertEqual(metric["difference_a_minus_b"], 0)
            self.assertEqual(metric["paired_subject_ci95"], [0, 0])

    def test_smoke_and_repeated_pairs_fail(self):
        with self.assertRaises(ValueError):
            paired_cases([self.paths, self.paths])
        self.record["config"]["max_steps"] = 2
        self.paths["a"].write_text(json.dumps(self.record), encoding="utf-8")
        with self.assertRaises(ValueError):
            paired_cases([self.paths])

    def test_different_subjects_fail(self):
        self.record["test"]["cases"][0]["id"] = "different"
        self.paths["b"].write_text(json.dumps(self.record), encoding="utf-8")
        with self.assertRaises(ValueError):
            paired_cases([self.paths])

    def additional_pair(self, name, fold=1, seed=29):
        paths = {}
        for branch in ("a", "b"):
            record = json.loads(json.dumps(self.record))
            record["config"].update(fold=fold, seed=seed)
            if fold != 1:
                for case in record['test']['cases']:
                    case['id'] = str(fold) + ':' + case['id']
            path = Path(self.folder.name) / f"{name}_{branch}.json"
            path.write_text(json.dumps(record), encoding="utf-8")
            paths[branch] = path
        return paths

    def test_seed_scores_are_averaged_without_repeating_subjects(self):
        second = self.additional_pair("second")
        for path in second.values():
            record = json.loads(path.read_text(encoding="utf-8"))
            for case in record["test"]["cases"]:
                case["probability"] = .6 if case["label"] else .4
            path.write_text(json.dumps(record), encoding="utf-8")
        labels, scores, _, repeats = paired_cases([self.paths, second])
        self.assertEqual(len(labels), 4)
        self.assertEqual(repeats, [2, 2, 2, 2])
        np.testing.assert_allclose(scores[:, 0], [.3, .7, .3, .7])

    def test_method_mix_within_branch_is_rejected(self):
        second = self.additional_pair("second")
        record = json.loads(second["a"].read_text(encoding="utf-8"))
        record["config"]["method"] = "synthstrip"
        second["a"].write_text(json.dumps(record), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "mix methods"):
            paired_cases([self.paths, second])

    def test_clipping_mix_within_branch_is_rejected(self):
        self.record['config']['model_gradient_clip'] = 1.
        for path in self.paths.values():
            path.write_text(json.dumps(self.record))
        second = self.additional_pair('second', fold=2, seed=17)
        record = json.loads(second['a'].read_text())
        record['config']['model_gradient_clip'] = 0.
        second['a'].write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, 'mix methods'):
            paired_cases([self.paths, second])

    def test_changed_test_data_across_seeds_is_rejected(self):
        second = self.additional_pair("second")
        for path in second.values():
            record = json.loads(path.read_text(encoding="utf-8"))
            record["audit"]["data_hashes"]["adhd_test_sample.npy"] = "b" * 64
            path.write_text(json.dumps(record), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "changed across seeds"):
            paired_cases([self.paths, second])

    def test_missing_fold_seed_combination_is_rejected(self):
        second = self.additional_pair("second")
        third = self.additional_pair("third", fold=2, seed=17)
        with self.assertRaisesRegex(ValueError, "same set of matched seeds"):
            paired_cases([self.paths, second, third])

    def prepared(self):
        self.record['config']['prepared_data'] = True
        self.record['audit']['splits'] = {split: {'count': 4} for split in ('train', 'val', 'test')}
        self.record['audit']['data_hashes'] = {'unibrain_master.npy': 'e' * 64,
            **{f'rounds/round1/{split}_indices.npy': 'f' * 64 for split in ('train', 'val', 'test')}}
        for path in self.paths.values():
            path.write_text(json.dumps(self.record))

    def test_prepared_master_and_fold_indices_are_supported(self):
        self.prepared()
        result = compare([self.paths], repetitions=100)
        self.assertEqual(result['inputs'][0]['test_identity']['layout'], 'prepared_indexed')
        self.assertEqual(result['subjects'], 4)

    def test_prepared_data_and_split_changes_fail(self):
        self.prepared()
        for key in ('unibrain_master.npy', 'rounds/round1/train_indices.npy', 'rounds/round1/test_indices.npy'):
            with self.subTest(key=key):
                changed = json.loads(json.dumps(self.record))
                changed['audit']['data_hashes'][key] = '1' * 64
                self.paths['b'].write_text(json.dumps(changed))
                with self.assertRaisesRegex(ValueError, 'identical data'):
                    paired_cases([self.paths])

    def test_full_budget_max_steps_is_not_misclassified_as_smoke(self):
        self.record['config']['max_steps'] = 8
        for path in self.paths.values():
            path.write_text(json.dumps(self.record))
        self.assertEqual(len(paired_cases([self.paths])[0]), 4)
        self.record['steps'] = 2
        self.paths['a'].write_text(json.dumps(self.record))
        with self.assertRaisesRegex(ValueError, 'Declared completion'):
            paired_cases([self.paths])

    def test_subject_repeated_across_test_folds_is_rejected(self):
        second = self.additional_pair('other_fold', fold=2, seed=17)
        for path in second.values():
            record = json.loads(path.read_text())
            record['test']['cases'] = self.record['test']['cases']
            path.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, 'different folds'):
            paired_cases([self.paths, second])

    def test_unverified_upstream_or_missing_checkpoint_provenance_is_rejected(self):
        for missing in ('source', 'checkpoint'):
            record = json.loads(json.dumps(self.record))
            if missing == 'source':
                record['audit']['source'][0]['verified_clean'] = False
            else:
                record['test']['checkpoint_sha256'] = None
            self.paths['a'].write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, 'Pinned source'):
                paired_cases([self.paths])

    def test_coordinator_settings_cannot_change_across_seeds(self):
        second = self.additional_pair('other_seed')
        record = json.loads(second['a'].read_text())
        record['config']['coordination_reward'] = 'different'
        second['a'].write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, 'mix methods'):
            paired_cases([self.paths, second])

    def test_family_cluster_resampling_is_paired_private_and_reproducible(self):
        metadata = Path(self.folder.name) / 'families.json'
        metadata.write_text(json.dumps({'0': 'private_family_alpha', '1': 'private_family_alpha',
                                        '2': 'private_family_beta', '3': 'private_family_beta'}))
        result = compare([self.paths], repetitions=100, families=metadata)
        self.assertEqual(result, compare([self.paths], repetitions=100, families=metadata))
        self.assertEqual(result['bootstrap_groups'], 2)
        self.assertEqual(result['valid_bootstrap_repetitions'], 100)
        self.assertEqual(result['metrics']['auc']['paired_family_cluster_ci95'], [0., 0.])
        self.assertNotIn('private_family', json.dumps(result))
        self.assertNotIn(str(metadata), json.dumps(result))

    def test_family_metadata_requires_coverage_unique_ids_and_fold_isolation(self):
        metadata = Path(self.folder.name) / 'families.csv'
        metadata.write_text('subject_id,family_group\n0,a\n1,a\n2,b\n')
        with self.assertRaisesRegex(ValueError, 'cover every'):
            compare([self.paths], repetitions=100, families=metadata)
        metadata.write_text('subject_id,family_group\n0,a\n0,a\n1,a\n2,b\n3,b\n')
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            compare([self.paths], repetitions=100, families=metadata)
        second = self.additional_pair('family_leak', fold=2, seed=17)
        metadata.write_text('subject_id,family_group\n0,a\n1,a\n2,b\n3,b\n2:0,a\n2:1,c\n2:2,c\n2:3,d\n')
        with self.assertRaisesRegex(ValueError, 'family spans'):
            compare([self.paths, second], repetitions=100, families=metadata)

    def test_single_class_cluster_draws_are_counted_and_not_silently_scored(self):
        metadata = Path(self.folder.name) / 'families.json'
        metadata.write_text(json.dumps({'0': 'f0', '2': 'f0', '1': 'f1', '3': 'f1'}))
        result = compare([self.paths], repetitions=300, families=metadata)
        self.assertGreater(result['single_class_repetitions_excluded'], 0)
        self.assertEqual(result['single_class_repetitions_excluded'] + result['valid_bootstrap_repetitions'], 300)
        with self.assertRaisesRegex(ValueError, 'Fewer than 100'):
            compare([self.paths], repetitions=100, families=metadata)

    def test_family_cli_writes_only_aggregate_results(self):
        from scripts.compare_predictions import main
        root = Path(self.folder.name)
        manifest, metadata, output = (root / name for name in ('pairs.json', 'private.csv', 'result.json'))
        manifest.write_text(json.dumps({'pairs': [{'a': 'a.json', 'b': 'b.json'}]}))
        metadata.write_text('subject_id,family_group\n0,private_family_a\n1,private_family_a\n2,private_family_b\n3,private_family_b\n')
        args = ['compare_predictions.py', str(manifest), '--family-metadata', str(metadata),
                '--repetitions', '100', '--output', str(output)]
        with patch('sys.argv', args):
            main()
        result = json.loads(output.read_text())
        self.assertEqual(result['bootstrap_unit'], 'family')
        self.assertNotIn('private_family', output.read_text())
        self.assertNotIn(str(root), output.read_text())

    def test_family_draws_keep_members_together_with_unequal_family_sizes(self):
        from unibrain_agent.paired_analysis import measures
        probabilities = [.1, .9, .2, .8, .7]
        self.record['test'].update(sample_count=5, full_split_count=5,
            cases=[{'id': str(i), 'label': int(score > .5), 'probability': score} for i, score in enumerate(probabilities)])
        self.record['audit']['splits']['test'] = 5
        for path in self.paths.values():
            path.write_text(json.dumps(self.record))
        metadata = Path(self.folder.name) / 'families.json'
        metadata.write_text(json.dumps({'0': 'family_a', '1': 'family_a', '2': 'family_b', '3': 'family_b', '4': 'family_b'}))
        captured = []
        def observe(labels, scores):
            captured.append(scores.copy())
            return measures(labels, scores)
        with patch('unibrain_agent.paired_analysis.measures', side_effect=observe):
            compare([self.paths], repetitions=100, families=metadata)
        draws = captured[2:]
        self.assertEqual({len(scores) for scores in draws}, {4, 5, 6})
        for scores in draws:
            counts = [int(np.count_nonzero(scores == probability)) for probability in probabilities]
            self.assertEqual(counts[0], counts[1])
            self.assertEqual(counts[2], counts[3])
            self.assertEqual(counts[3], counts[4])


if __name__ == "__main__":
    unittest.main()
