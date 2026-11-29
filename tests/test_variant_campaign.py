import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts import run_variant_campaign as campaign


class VariantCampaignTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.releases = {}
        for name in ('old', 'new'):
            code = self.root / name
            (code / 'scripts').mkdir(parents=True)
            (code / 'scripts/train_replacement.py').write_text('')
            checker = code / 'scripts/verify_code_release.py'
            checker.write_text('print(\'{"status": "passed"}\')')
            source = self.root / ('source_' + name)
            source.mkdir()
            release = self.root / (name + '.json')
            self.write(release, {'code': {'scripts/verify_code_release.py': campaign.digest(checker)}})
            self.releases[name] = {'code': name, 'source': source.name, 'manifest': release.name,
                                   'sha256': campaign.digest(release), 'commit': name}

    def write(self, path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding='utf-8')

    def pair(self, name, fold=1, epochs=16):
        directory = self.root / name / ('round' + str(fold))
        jobs = []
        for arm, release in (('original', 'old'), ('agent', 'new')):
            output = directory / arm
            code = self.root / release
            source = self.root / ('source_' + release)
            jobs.append({'name': arm, 'cwd': str(code), 'output': str(output),
                         'command': [sys.executable, '-u', str(code / 'scripts/train_replacement.py'),
                                     '--source', str(source), '--output', str(output), '--verify-gradients',
                                     '--epochs', str(epochs), '--fold', str(fold)],
                         'environment': {'CUDA_VISIBLE_DEVICES': 'GPU-test'}})
        path = directory / 'paired.json'
        self.write(path, {'dataset': name, 'fold': fold, 'epochs': epochs, 'steps_per_epoch': 3, 'jobs': jobs})
        return {'manifest': str(path.relative_to(self.root)), 'sha256': campaign.digest(path),
                'releases': {'original': 'old', 'agent': 'new'}}

    def manifest(self, groups, name='campaign.json', **fields):
        path = self.root / name
        self.write(path, {'version': 1, 'state_dir': name + '.state', 'releases': self.releases,
                          'groups': groups, **fields})
        return campaign.load(path)

    def report(self, pair, arm, epoch, steps=None, status='budget_exhausted'):
        spec = campaign.read(self.root / pair['manifest'])
        output = Path(next(job['output'] for job in spec['jobs'] if job['name'] == arm))
        self.write(output / 'report.json', {'status': status, 'steps': epoch * 3 if steps is None else steps,
            'architecture': {'initial_state_sha256': 'matched'},
            'history': [{'epoch': e, 'validation': {'auc': .5}} for e in range(1, epoch + 1)]})
        (output / 'last.pt').touch()

    def runner(self, seen, fail=None):
        def run(spec, directory, epoch_limit):
            seen.append((spec['dataset'], spec['fold'], epoch_limit, copy.deepcopy(spec['jobs'])))
            if spec['dataset'] == fail:
                raise RuntimeError('gradient disconnected')
            for job in spec['jobs']:
                output = Path(job['output'])
                old = campaign.read(output / 'report.json', optional=True)
                if old.get('steps', 0) >= epoch_limit * 3:
                    continue
                self.write(output / 'report.json', {'steps': epoch_limit * 3, 'status': 'budget_exhausted',
                    'architecture': {'initial_state_sha256': 'matched'},
                    'history': [{'epoch': e, 'validation': {'auc': .5}} for e in range(1, epoch_limit + 1)]})
                (output / 'last.pt').touch()
            self.write(directory / 'queue.json', {'status': 'waiting_for_turn'})
        return run

    def test_group_frontiers_rotate_without_stalling_advanced_pair(self):
        hcp, aomic = self.pair('hcp'), self.pair('aomic')
        self.report(hcp, 'original', 15)
        for arm in ('original', 'agent'):
            self.report(aomic, arm, 14)
        spec = self.manifest([{'name': 'hcp_v2', 'pairs': [hcp]}, {'name': 'aomic', 'pairs': [aomic]}])
        original = copy.deepcopy(campaign.read(self.root / hcp['manifest'])['jobs'][0])
        seen = []
        with patch.object(campaign, 'verify_job_release', return_value={'status': 'passed'}):
            result = campaign.run(spec, self.runner(seen))
        self.assertEqual([(r[0], r[2]) for r in seen[:4]], [('hcp', 1), ('aomic', 15), ('hcp', 2), ('aomic', 16)])
        self.assertEqual(result['status'], 'complete')
        self.assertEqual(seen[0][3][0], original)
        self.assertEqual(campaign.read(self.root / hcp['manifest'])['jobs'][0], original)

    def test_plan_is_read_only_and_does_not_count_smoke_as_full_epoch(self):
        pair = self.pair('hcp')
        self.report(pair, 'original', 1, steps=2)
        self.report(pair, 'agent', 1, steps=2)
        spec = self.manifest([{'name': 'hcp', 'pairs': [pair]}])
        before = {str(path.relative_to(self.root)): path.read_bytes() for path in self.root.rglob('*') if path.is_file()}
        result = campaign.plan(spec)
        self.assertEqual(result['groups'][0]['active']['completed_epochs'], 0)
        self.assertEqual(result['groups'][0]['active']['next_epoch'], 1)
        after = {str(path.relative_to(self.root)): path.read_bytes() for path in self.root.rglob('*') if path.is_file()}
        self.assertEqual(before, after)
        self.assertFalse(spec['state_dir'].exists())

    def test_output_lease_blocks_second_controller_with_different_pair_path(self):
        pair = self.pair('hcp')
        first = self.manifest([{'name': 'first', 'pairs': [pair]}])
        alternate = self.root / 'alternate/paired.json'
        self.write(alternate, campaign.read(self.root / pair['manifest']))
        copied = {**pair, 'manifest': str(alternate.relative_to(self.root)), 'sha256': campaign.digest(alternate)}
        second = self.manifest([{'name': 'second', 'pairs': [copied]}], name='other.json')
        with campaign.Leases(first):
            lock = campaign.lease_path(first['outputs'][0])
            content = lock.read_bytes()
            with self.assertRaises(FileExistsError):
                with campaign.Leases(second):
                    self.fail('Duplicate ownership was allowed')
            self.assertEqual(lock.read_bytes(), content)
        self.assertFalse(lock.exists())

    def test_predecessor_lock_and_live_pid_each_block_takeover(self):
        pair = self.pair('hcp')
        spec = self.manifest([{'name': 'hcp', 'pairs': [pair]}], predecessors=[{'lock': 'old.lock', 'pid': 123}])
        lock = self.root / 'old.lock'
        lock.write_text('123')
        with patch.object(campaign, 'process_exists', return_value=False):
            with self.assertRaisesRegex(RuntimeError, 'Predecessor lock'):
                with campaign.Leases(spec):
                    pass
        lock.unlink()
        with patch.object(campaign, 'process_exists', return_value=True):
            with self.assertRaisesRegex(RuntimeError, 'Predecessor PID'):
                with campaign.Leases(spec):
                    pass
        self.assertFalse(spec['state_dir'].exists())

    def test_failed_pair_is_quarantined_while_other_pair_completes(self):
        hcp, aomic = self.pair('hcp', epochs=2), self.pair('aomic', epochs=2)
        self.report(hcp, 'agent', 1, status='failed')
        spec = self.manifest([{'name': 'hcp', 'pairs': [hcp]}, {'name': 'aomic', 'pairs': [aomic]}])
        seen = []
        with patch.object(campaign, 'verify_job_release', return_value={}):
            result = campaign.run(spec, self.runner(seen))
        self.assertEqual([(r[0], r[2]) for r in seen], [('aomic', 1), ('aomic', 2)])
        self.assertEqual(result['status'], 'needs_attention')
        self.assertEqual(len(result['quarantined']), 1)
        self.report(hcp, 'agent', 1)
        seen.clear()
        with patch.object(campaign, 'verify_job_release', return_value={}):
            campaign.run(spec, self.runner(seen))
        self.assertEqual(seen, [])

    def test_runtime_failure_is_recorded_without_outer_retry(self):
        hcp, aomic = self.pair('hcp', epochs=1), self.pair('aomic', epochs=1)
        spec = self.manifest([{'name': 'hcp', 'pairs': [hcp]}, {'name': 'aomic', 'pairs': [aomic]}])
        seen = []
        with patch.object(campaign, 'verify_job_release', return_value={}):
            result = campaign.run(spec, self.runner(seen, fail='hcp'))
        self.assertEqual([(r[0], r[2]) for r in seen], [('hcp', 1), ('aomic', 1)])
        self.assertIn('gradient disconnected', next(iter(result['quarantined'].values()))['reason'])
        self.assertFalse((spec['state_dir'] / 'controller.lock').exists())

    def test_queue_needs_attention_is_not_treated_as_complete(self):
        pair = self.pair('hcp', epochs=1)
        for arm in ('original', 'agent'):
            self.report(pair, arm, 1)
        self.write((self.root / pair['manifest']).parent / 'queue.json', {'status': 'needs_attention'})
        spec = self.manifest([{'name': 'hcp', 'pairs': [pair]}])
        seen = []
        with patch.object(campaign, 'verify_job_release', return_value={}):
            result = campaign.run(spec, self.runner(seen))
        self.assertEqual(result['status'], 'needs_attention')
        self.assertFalse(seen)

    def test_folds_advance_only_after_the_previous_fold_is_complete(self):
        pairs = [self.pair('hcp', fold=fold, epochs=2) for fold in (1, 2)]
        spec = self.manifest([{'name': 'hcp', 'pairs': pairs}])
        seen = []
        with patch.object(campaign, 'verify_job_release', return_value={}):
            campaign.run(spec, self.runner(seen))
        self.assertEqual([(r[1], r[2]) for r in seen], [(1, 1), (1, 2), (2, 1), (2, 2)])

    def test_each_job_uses_its_own_python_code_and_release_verifier(self):
        pair = self.pair('hcp')
        spec = self.manifest([{'name': 'hcp', 'pairs': [pair]}])
        with patch.object(campaign.subprocess, 'run') as execute:
            execute.return_value.stdout = '{"status": "passed"}'
            result = campaign.validate(spec)
        commands = [call.args[0] for call in execute.call_args_list]
        self.assertEqual([Path(command[1]).parts[-3] for command in commands], ['old', 'new'])
        self.assertEqual([Path(command[4]).name for command in commands], ['old.json', 'new.json'])
        self.assertTrue(all(command[0] == sys.executable for command in commands))
        self.assertEqual(len(result['release_verification']), 2)
        self.assertFalse(spec['state_dir'].exists())

    def test_release_hash_drift_prevents_any_training(self):
        pair = self.pair('hcp')
        spec = self.manifest([{'name': 'hcp', 'pairs': [pair]}])
        (self.root / 'new.json').write_text('{}')
        seen = []
        with patch.object(campaign.subprocess, 'run') as execute:
            execute.return_value.stdout = '{"status": "passed"}'
            with self.assertRaisesRegex(ValueError, 'Release manifest hash'):
                campaign.run(spec, self.runner(seen))
        self.assertFalse(seen)
        self.assertFalse(spec['state_dir'].exists())

    def test_pair_manifest_drift_is_rejected(self):
        pair = self.pair('hcp')
        spec = self.manifest([{'name': 'hcp', 'pairs': [pair]}])
        (self.root / pair['manifest']).write_text('{}')
        with self.assertRaisesRegex(ValueError, 'Pair manifest changed'):
            campaign.plan(spec)

    def test_preserved_baseline_requires_the_exact_original_job(self):
        original = self.pair('old_hcp')
        pair = self.pair('hcp')
        original_path = self.root / original['manifest']
        modified_path = self.root / pair['manifest']
        modified = campaign.read(modified_path)
        modified['jobs'][0] = campaign.read(original_path)['jobs'][0]
        self.write(modified_path, modified)
        pair['sha256'] = campaign.digest(modified_path)
        pair['preserved_jobs'] = {'original': {'manifest': original['manifest'],
                                             'sha256': original['sha256'], 'job': 'original'}}
        loaded = self.manifest([{'name': 'hcp', 'pairs': [pair]}])
        self.assertEqual(campaign.plan(loaded)['groups'][0]['name'], 'hcp')
        modified['jobs'][0]['command'].extend(['--model-gradient-clip', '0'])
        self.write(modified_path, modified)
        pair['sha256'] = campaign.digest(modified_path)
        with self.assertRaisesRegex(ValueError, 'Preserved job was modified'):
            self.manifest([{'name': 'hcp', 'pairs': [pair]}])

    def test_resume_rejects_controller_identity_drift(self):
        pair = self.pair('hcp', epochs=1)
        spec = self.manifest([{'name': 'hcp', 'pairs': [pair]}])
        with patch.object(campaign, 'verify_job_release', return_value={}):
            campaign.run(spec, self.runner([]))
        with patch.object(campaign, 'controller_identity', return_value={'different': 'hash'}):
            with self.assertRaisesRegex(ValueError, 'code changed'):
                campaign.plan(spec)

    def test_duplicate_output_is_rejected_even_in_one_controller(self):
        pair = self.pair('hcp')
        second = self.pair('other')
        original = campaign.read(self.root / pair['manifest'])
        altered = campaign.read(self.root / second['manifest'])
        altered['jobs'][0] = original['jobs'][0]
        self.write(self.root / second['manifest'], altered)
        second['sha256'] = campaign.digest(self.root / second['manifest'])
        with self.assertRaisesRegex(ValueError, 'output cannot belong'):
            self.manifest([{'name': 'hcp', 'pairs': [pair]}, {'name': 'other', 'pairs': [second]}])

    def test_lease_cleanup_does_not_remove_changed_owner(self):
        pair = self.pair('hcp')
        spec = self.manifest([{'name': 'hcp', 'pairs': [pair]}])
        lock = campaign.lease_path(spec['outputs'][0])
        with campaign.Leases(spec):
            self.write(lock, {'token': 'different-owner'})
        self.assertEqual(campaign.read(lock)['token'], 'different-owner')


if __name__ == '__main__':
    unittest.main()
