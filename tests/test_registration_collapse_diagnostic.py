import copy
import json
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from scripts.diagnose_registration_collapse import inspect_case, sample_positions


class SpatialClassifier(torch.nn.Module):
    def __init__(self, translation=0., saturated=False, detached=False):
        super().__init__()
        self.ext_net = torch.nn.Conv3d(1, 1, 1)
        self.reg_net = torch.nn.Linear(1, 3)
        self.feature_net = torch.nn.Identity()
        self.classifier = torch.nn.Linear(1, 2)
        self.detached = detached
        with torch.no_grad():
            self.ext_net.weight.fill_(.3)
            self.ext_net.bias.zero_()
            self.reg_net.weight.fill_(.05)
            self.reg_net.bias.fill_(translation)
            self.classifier.weight.copy_(torch.tensor([[.2], [-.3]]))
            self.classifier.bias.copy_(torch.tensor([-200., 200.] if saturated else [0., 0.]))

    def forward(self, ref, image, tissue, atlas, if_train):
        shift = self.reg_net(self.ext_net(image).mean().reshape(1, 1))
        theta = torch.cat((torch.eye(3).unsqueeze(0), shift.unsqueeze(-1)), dim=2)
        if self.detached:
            theta = theta.detach()
        self.last_forward_grid = F.affine_grid(theta, image.shape, align_corners=True)
        self.last_inverse_grid = self.last_forward_grid
        foreground = F.grid_sample(atlas, self.last_inverse_grid, padding_mode='border', align_corners=True)
        self.atlas_probabilities = torch.cat((1-foreground, foreground), dim=1)
        features = self.feature_net(foreground * image).mean().reshape(1, 1)
        return None, None, None, [theta], [theta], None, None, None, None, None, self.classifier(features)


class RegistrationCollapseDiagnosticTests(unittest.TestCase):
    def inspect(self, model):
        image = torch.arange(125, dtype=torch.float32).reshape(1, 1, 5, 5, 5) / 125
        atlas = torch.zeros_like(image)
        atlas[:, :, 1:4, 1:4, 1:4] = 1
        before = copy.deepcopy(model.state_dict())
        with patch('torch.optim.Adam.step', side_effect=AssertionError('No optimizer updates')):
            result = inspect_case(model, image, torch.tensor([1]), (image, atlas, atlas))
        for name, value in before.items():
            torch.testing.assert_close(value, model.state_dict()[name], rtol=0, atol=0)
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        json.dumps(result, allow_nan=False)
        return result

    def test_outside_atlas_has_connected_exact_zero_gradients_even_after_scaling(self):
        result = self.inspect(SpatialClassifier(translation=4))
        self.assertEqual(result['inverse_grid']['out_of_bounds_fraction'], 1)
        self.assertEqual(result['atlas']['hard_nonbackground_fraction'], 0)
        self.assertEqual(result['atlas']['regions_with_mass_above_1e_6'], 0)
        self.assertTrue(result['roi']['input']['exact_zero'])
        self.assertAlmostEqual(result['affines'][0]['determinant'], 1)
        for values in result['gradients'].values():
            self.assertTrue(values['raw']['all_connected'])
            self.assertTrue(values['raw']['exact_zero'])
            self.assertTrue(values['scaled']['exact_zero'])

    def test_ce_saturation_retains_normalized_direction_and_differs_from_spatial_collapse(self):
        result = self.inspect(SpatialClassifier(saturated=True))
        self.assertGreater(result['atlas']['mean_nonbackground_probability'], 0)
        self.assertTrue(result['normalized_direction_available'])
        for values in result['gradients'].values():
            self.assertTrue(values['raw']['exact_zero'])
            self.assertTrue(values['scaled']['exact_zero'])
            self.assertTrue(values['normalized_ce_direction']['nonzero'])

    def test_detached_registration_is_reported_as_disconnected_not_connected_zero(self):
        result = self.inspect(SpatialClassifier(detached=True))
        for name in ('ext_net', 'reg_net'):
            self.assertFalse(result['gradients'][name]['raw']['all_connected'])
            self.assertFalse(result['gradients'][name]['raw']['exact_zero'])
            self.assertEqual(result['gradients'][name]['raw']['observed_tensors'], 0)

    def test_sample_selection_matches_saved_training_order(self):
        identity = {'seed': 17}
        progress = {'phase': 0, 'epoch': 14, 'position': 3}
        expected = torch.randperm(10, generator=torch.Generator().manual_seed(31)).tolist()[3:5]
        self.assertEqual(sample_positions(identity, progress, 10, 2, None), expected)
        self.assertEqual(sample_positions(identity, progress, 10, 2, 5), [5, 6])
        with self.assertRaises(ValueError):
            sample_positions(identity, progress, 10, 2, 9)
