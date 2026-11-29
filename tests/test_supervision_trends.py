import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from unibrain_agent.supervision_trends import analyze


def report(rows):
    return {'config': {'dataset': 'fixture', 'fold': 1, 'seed': 17},
            'audit': {'data_hashes': {'master': 'a' * 64}},
            'history': [{'epoch': i + 1, 'validation': row} for i, row in enumerate(rows)]}


def metrics(loss=.23, dice=.416, volume=.2, determinant=.84, subject_ce=.8):
    return {'segmentation_loss': loss, 'tissue_dice': dice,
            'diagnostic_target_foreground_fraction': volume,
            'diagnostic_affine_determinant': determinant,
            'diagnostic_subject_foreground_ce': subject_ce,
            'diagnostic_tissue_1_dice': dice / 10,
            'diagnostic_tissue_2_dice': dice, 'diagnostic_tissue_3_dice': dice * 1.5}


class SupervisionTrendTests(unittest.TestCase):
    def test_single_epoch_cross_run_observation_is_not_a_trend(self):
        baseline = report([metrics()])
        current = report([metrics(.17, .386, .146, .60, 1.28)])
        original = copy.deepcopy(current)
        result = analyze(current, baseline)['supervision_trends']
        self.assertEqual(result['runs']['current']['status'], 'insufficient_longitudinal_evidence')
        self.assertEqual(result['runs']['current']['issues'], [])
        self.assertEqual(result['issues'], ['cross_run_supervision_discordance'])
        self.assertEqual(current, original)
        self.assertFalse(result['automatic_changes_applied'])

    def test_decreasing_target_and_loss_with_worse_dice_flags_risk(self):
        result = analyze(report([metrics(), metrics(.17, .386, .146, .60, 1.28)]))['supervision_trends']
        self.assertEqual(result['issues'], ['moving_target_shrinkage_risk'])
        change = result['runs']['current']['window_change']
        self.assertGreater(change['diagnostic_subject_foreground_ce']['delta'], 0)
        self.assertLess(change['diagnostic_tissue_1_dice']['delta'], 0)

    def test_shrinkage_with_improved_dice_is_not_called_failure(self):
        result = analyze(report([metrics(), metrics(.17, .48, .146, .60)]))['supervision_trends']
        self.assertEqual(result['issues'], [])

    def test_missing_volume_does_not_establish_shrinkage(self):
        later = metrics(.17, .38)
        del later['diagnostic_target_foreground_fraction']
        result = analyze(report([metrics(), later]))['supervision_trends']
        self.assertEqual(result['issues'], ['segmentation_loss_dice_discordance'])

    def test_correlations_require_three_consecutive_changes_and_varying_values(self):
        rows = [metrics(loss=x, volume=x / 2) for x in (.4, .3, .25, .21)]
        result = analyze(report(rows))['supervision_trends']['runs']['current']['correlations']
        self.assertAlmostEqual(result['diagnostic_target_foreground_fraction']['pearson_r_of_changes'], 1.)
        self.assertIsNone(result['tissue_dice']['pearson_r_of_changes'])
        gap = report(rows)
        gap['history'][-1]['epoch'] = 5
        result = analyze(gap)['supervision_trends']['runs']['current']['correlations']
        self.assertEqual(result['diagnostic_target_foreground_fraction']['consecutive_epoch_changes'], 2)
        self.assertIsNone(result['diagnostic_target_foreground_fraction']['pearson_r_of_changes'])

    def test_mismatched_cohorts_or_duplicate_epochs_fail(self):
        current, baseline = report([metrics()]), report([metrics()])
        baseline['audit']['data_hashes']['master'] = 'b' * 64
        with self.assertRaisesRegex(ValueError, 'fingerprints'):
            analyze(current, baseline)
        current['history'] *= 2
        with self.assertRaisesRegex(ValueError, 'Unique'):
            analyze(current)

    def test_cli_preserves_run_and_exports_only_validation_aggregates(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder) / 'run'
            run.mkdir()
            source = run / 'report.json'
            record = report([metrics(), metrics(.17, .38, .14)])
            record['test'] = {'cases': [{'id': 'private_test_subject'}]}
            record['config']['data'] = '/private/imaging'
            source.write_text(json.dumps(record))
            original = source.read_bytes()
            output = Path(folder) / 'diagnosis.json'
            script = Path(__file__).resolve().parents[1] / 'scripts/diagnose_supervision_trends.py'
            command = [sys.executable, str(script), str(source), '--output', str(output)]
            subprocess.run(command, check=True, capture_output=True)
            self.assertNotIn('private', output.read_text())
            self.assertEqual(source.read_bytes(), original)
            command[-1] = str(run / 'diagnosis.json')
            self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)

    def test_advisory_agent_receives_trend_evidence_and_applies_no_changes(self):
        from unibrain_agent.agents import Agent
        from unibrain_agent.training_diagnosis import diagnostic_context, review
        context = diagnostic_context(analyze(report([metrics(), metrics(.17, .38, .14)])))
        with tempfile.TemporaryDirectory() as folder:
            result = review(Agent('rules', folder, lambda *args, **kwargs: None), context)
        self.assertEqual(result['issues'], ['moving_target_shrinkage_risk'])
        self.assertEqual(result['evidence_ids'], ['supervision_trends'])
        self.assertFalse(result['automatic_changes_applied'])

    def test_actual_transfer_ce_has_target_gradient_and_can_reward_smaller_foreground(self):
        import torch
        from torch.nn import functional as F
        from unibrain_agent.full_connectivity import transfer
        from unibrain_agent.replacement_training import original_losses
        shape = (1, 1, 16, 16, 16)
        labels = torch.zeros(shape)
        labels[:, :, 4:12, 4:12, 4:12] = 1
        logits = torch.zeros((1, 4, *shape[2:]), requires_grad=True)
        with torch.no_grad():
            logits[:, 0] = 5.

        def compute(scale, detached=False):
            affine = torch.eye(3, 4).unsqueeze(0) / scale
            grid = F.affine_grid(affine, shape, align_corners=True)
            target = transfer(labels, torch.arange(4), grid)
            if detached:
                target = target.detach()
            output = (None, [torch.full(shape, .5)], None, None, None, logits,
                      target, None, None, None, torch.ones(1, 2))
            loss = original_losses(output, torch.ones(shape), torch.tensor([0]))['segmentation']
            return loss, target

        scale = torch.tensor(.9, requires_grad=True)
        loss, target = compute(scale)
        gradient = torch.autograd.grad(loss, scale)[0]
        self.assertTrue(torch.isfinite(gradient))
        self.assertGreater(gradient.item(), 0)
        detached, _ = compute(scale, detached=True)
        self.assertIsNone(torch.autograd.grad(detached, scale, allow_unused=True)[0])
        smaller, smaller_target = compute(torch.tensor(.7))
        self.assertLess(smaller.item(), loss.item())
        self.assertLess(smaller_target[:, 1:].sum().item(), target[:, 1:].sum().item())
        self.assertTrue(torch.allclose(target.sum(1), torch.ones_like(target[:, 0])))


if __name__ == '__main__':
    unittest.main()
