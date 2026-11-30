import json
import unittest
from unittest.mock import patch

import torch

from scripts.diagnose_registration_collapse import supervision_paths


class SupervisionPathTests(unittest.TestCase):
    def fixture(self, multiscale=False):
        torch.manual_seed(7)
        shared = torch.randn(1, 4, 4, 4, 4, requires_grad=True)
        predictor = torch.randn(4, requires_grad=True)
        registration = torch.randn(4, requires_grad=True)
        unused = torch.ones(1, requires_grad=True)
        logits = shared * predictor.reshape(1, 4, 1, 1, 1)
        target = (shared * registration.reshape(1, 4, 1, 1, 1)).softmax(1)
        if multiscale:
            logits = [logits, torch.nn.functional.avg_pool3d(logits, 2)]
        brain = torch.ones(1, 1, 4, 4, 4)
        output = (None, [brain * .5], None, None, None, logits, target,
                  None, None, None, torch.ones(1, 2))
        return output, brain, {'shared': [shared], 'prediction': [predictor],
                               'registration': [registration], 'unused': [unused]}

    def check_paths(self, multiscale):
        output, brain, groups = self.fixture(multiscale)
        before = [value.detach().clone() for values in groups.values() for value in values]
        with patch('torch.optim.Adam.step', side_effect=AssertionError('No updates')):
            result = supervision_paths(output, brain, torch.tensor([0]), groups)
        json.dumps(result, allow_nan=False)
        self.assertEqual(len(set(result['losses'].values())), 1)
        paths = result['gradients']
        for name in ('shared', 'prediction', 'registration'):
            self.assertLess(paths[name]['chain_rule_relative_residual'], 1e-6)
        self.assertTrue(paths['shared']['prediction']['nonzero'])
        self.assertTrue(paths['shared']['target']['nonzero'])
        self.assertIsNotNone(paths['shared']['prediction_target_cosine'])
        self.assertEqual(paths['prediction']['target']['observed_tensors'], 0)
        self.assertEqual(paths['registration']['prediction']['observed_tensors'], 0)
        self.assertEqual(paths['unused']['total']['observed_tensors'], 0)
        self.assertIsNone(paths['unused']['chain_rule_relative_residual'])
        for old, value in zip(before, [value for values in groups.values() for value in values]):
            torch.testing.assert_close(old, value, rtol=0, atol=0)
            self.assertIsNone(value.grad)

    def test_shared_and_disjoint_paths_obey_chain_rule(self):
        self.check_paths(False)

    def test_multiscale_production_loss_obeys_chain_rule(self):
        self.check_paths(True)

    def test_detached_target_is_rejected(self):
        output, brain, groups = self.fixture()
        output = list(output)
        output[6] = output[6].detach()
        with self.assertRaisesRegex(ValueError, 'differentiable'):
            supervision_paths(output, brain, torch.tensor([0]), groups)

    def test_nonfinite_loss_is_rejected(self):
        output, brain, groups = self.fixture()
        output = list(output)
        output[5] = output[5] * float('nan')
        with self.assertRaisesRegex(ValueError, 'Nonfinite'):
            supervision_paths(output, brain, torch.tensor([0]), groups)
