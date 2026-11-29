import copy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from unibrain_agent.replacement_training import original_losses
from unibrain_agent.taskforce import TASKS
from unibrain_agent.transfer_reward import step_against_reference


class SpatialFixture(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.extraction = torch.nn.Conv3d(1, 1, 3, padding=1)
        self.affine = torch.nn.Parameter(torch.eye(3, 4).unsqueeze(0))
        self.segmentation = torch.nn.Conv3d(1, 4, 1)
        self.classifier = torch.nn.Linear(2, 2)

    def forward(self, ref, image, tissue, atlas, if_train):
        mask = self.extraction(image).sigmoid()
        grid = F.affine_grid(self.affine, image.shape, align_corners=True)
        warped = F.grid_sample(image * mask, grid, align_corners=True)
        feature = torch.stack((warped.mean(), warped.square().mean())).reshape(1, 2)
        target = F.one_hot(tissue[:, 0].long(), 4).movedim(-1, 1).float()
        return [image * mask], [mask], [warped], None, None, self.segmentation(image), target, None, atlas, None, self.classifier(feature)


class RewardNumericsTests(unittest.TestCase):
    def test_zero_action_cpu_spatial_reference_matches_real_adam_update(self):
        torch.manual_seed(12)
        model = SpatialFixture()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        image = torch.rand(1, 1, 5, 5, 5)
        brain = (image > .5).float()
        tissue = torch.randint(0, 4, image.shape)
        templates = (image, tissue, tissue)
        sample = (image, brain, tissue, tissue, torch.tensor([1]))
        weights = (1., .1, 1., 1.)
        def objective():
            output = model(templates[0], image, templates[1], templates[2], if_train=True)
            losses = original_losses(output, brain, sample[-1])
            losses['registration'] = F.mse_loss(output[2][-1], image)
            return sum(weight * losses[task] for task, weight in zip(TASKS, weights))

        objective().backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        total = objective()
        total.backward(retain_graph=True)
        params = list(model.parameters())
        shadow_grads = torch.autograd.grad(total, params, retain_graph=True)
        for param, grad in zip(params, shadow_grads):
            torch.testing.assert_close(param.grad, grad, rtol=0, atol=0)
        torch.nn.utils.clip_grad_norm_(params, 1.)
        expected, expected_optimizer = copy.deepcopy((model, optimizer))
        for param, clone in zip(params, expected.parameters()):
            clone.grad = param.grad.clone()
        expected_optimizer.step()
        fake = SimpleNamespace(GCC=lambda: F.mse_loss)
        with patch.dict('sys.modules', {'model': fake}), patch('torch.cuda.get_rng_state_all', return_value=[]), \
             patch('torch.cuda.set_rng_state_all'), patch('torch.cuda._lazy_init', side_effect=AssertionError('CPU only')):
            before, after = step_against_reference(model, optimizer, total, sample, templates)
        for task in TASKS:
            torch.testing.assert_close(before[task], after[task], rtol=0, atol=0)
        for param, clone in zip(params, expected.parameters()):
            torch.testing.assert_close(param, clone, rtol=0, atol=0)
            for key in optimizer.state[param]:
                torch.testing.assert_close(optimizer.state[param][key], expected_optimizer.state[clone][key], rtol=0, atol=0)

    def test_shadow_copy_has_distinct_storage_and_keeps_dtype_stride_and_values(self):
        model = torch.nn.Linear(3, 2, bias=False)
        model.weight = torch.nn.Parameter(torch.arange(6, dtype=torch.float64).reshape(3, 2).t())
        optimizer = torch.optim.Adam(model.parameters(), lr=.01)
        model.weight.square().sum().backward()
        optimizer.step()
        trial = copy.deepcopy(optimizer)
        original = optimizer.param_groups[0]['params'][0]
        clone = trial.param_groups[0]['params'][0]
        self.assertNotEqual(original.data_ptr(), clone.data_ptr())
        self.assertEqual(original.dtype, clone.dtype)
        self.assertEqual(original.stride(), clone.stride())
        torch.testing.assert_close(original, clone, rtol=0, atol=0)
        for key, value in optimizer.state[original].items():
            other = trial.state[clone][key]
            self.assertNotEqual(value.data_ptr(), other.data_ptr())
            torch.testing.assert_close(value, other, rtol=0, atol=0)

    def test_reference_exception_restores_parameter_storage_and_optimizer_state(self):
        model = torch.nn.Linear(2, 1)
        optimizer = torch.optim.Adam(model.parameters(), lr=.01)
        initial = sum(param.square().sum() for param in model.parameters())
        initial.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        total = sum(param.square().sum() for param in model.parameters())
        total.backward(retain_graph=True)
        params = list(model.parameters())
        values, pointers = [param.detach().clone() for param in params], [param.data_ptr() for param in params]
        state = copy.deepcopy(optimizer.state_dict())
        with patch('unibrain_agent.transfer_reward.reference_losses', side_effect=RuntimeError('reference failed')):
            with self.assertRaisesRegex(RuntimeError, 'reference failed'):
                step_against_reference(model, optimizer, total, None, None)
        for param, value, pointer in zip(params, values, pointers):
            torch.testing.assert_close(param, value, rtol=0, atol=0)
            self.assertEqual(param.data_ptr(), pointer)
        for key, entry in state['state'].items():
            for name, value in entry.items():
                torch.testing.assert_close(optimizer.state_dict()['state'][key][name], value, rtol=0, atol=0)
