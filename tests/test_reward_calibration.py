import copy
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from scripts.calibrate_reward import calibrate, check_output, checkpoint_clip, clip_gradients, cpu_affine_constants, tensor_difference, tensor_leaves, validate_identity
from tests.test_reward_numerics import SpatialFixture


class RewardCalibrationTests(unittest.TestCase):
    def test_calibration_rejects_an_unmatched_clipping_contract(self):
        for limit in (0., .5, 2.):
            with self.subTest(limit=limit), self.assertRaisesRegex(ValueError, 'matching model clipping'):
                validate_identity({'model_gradient_clip': limit}, Path('unused'), required_clip=1.)

    def test_checkpoint_clip_retains_explicit_zero_and_rejects_invalid_values(self):
        self.assertEqual(checkpoint_clip({}), 1.)
        for limit in (0., .5, 2.):
            self.assertEqual(checkpoint_clip({'model_gradient_clip': limit}), limit)
        for limit in (None, True, -1., float('inf'), float('nan'), '0'):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                checkpoint_clip({'model_gradient_clip': limit})

    def test_unclipped_calibration_keeps_real_gradient_and_restores_state(self):
        model, optimizer, objective, score = self.fixture()
        before = copy.deepcopy((model.state_dict(), optimizer.state_dict()))
        with patch('torch.nn.utils.clip_grad_norm_', side_effect=AssertionError('Clipping disabled')):
            result = calibrate(model, optimizer, objective, score, model_gradient_clip=0.)
        self.assertEqual(result['gradient_clip'], 0.)
        row = result['repetitions'][0]
        for branch in row['branches'].values():
            self.assertEqual(branch['gradient_norm_before_clip'], branch['gradient_norm_after_clip'])
            self.assertEqual(branch['parameter_difference_from_backward']['max_abs'], 0)
        self.assertEqual(row['null_action_reward']['float32'], 0)
        self.assertEqual(tensor_difference(tensor_leaves(before), tensor_leaves(
            (model.state_dict(), optimizer.state_dict())))['max_abs'], 0)

    def test_disabling_clipping_still_rejects_nonfinite_gradients(self):
        p = torch.nn.Parameter(torch.ones(2))
        for value in (float('nan'), float('inf')):
            p.grad = torch.full_like(p, value)
            with self.assertRaisesRegex(ValueError, 'Nonfinite'):
                clip_gradients([p], 0.)

    def test_unclipped_production_primitive_matches_manual_optimizer_step(self):
        from unibrain_agent.transfer_reward import step_against_reference
        model, optimizer, objective, score = self.fixture()
        observed = []
        def reference(*args):
            value = score()
            observed.append(value)
            return {'classification': torch.tensor(value['classification_loss'])}
        def production(total):
            with patch('unibrain_agent.transfer_reward.reference_losses', side_effect=reference):
                step_against_reference(model, optimizer, total, None, None, model_gradient_clip=0.)
            return observed[-2], observed[-1]
        result = calibrate(model, optimizer, objective, score, production_step=production,
                           model_gradient_clip=0.)
        row = result['repetitions'][0]['production_primitive']
        self.assertEqual(row['null_action_reward']['float32'], 0)
        self.assertEqual(row['parameter_difference_from_manual_backward']['max_abs'], 0)
        self.assertEqual(row['adam_difference_from_manual_backward']['max_abs'], 0)

    def fixture(self):
        from unibrain_agent.replacement_training import original_losses
        from unibrain_agent.taskforce import TASKS
        torch.manual_seed(32)
        model = SpatialFixture()
        optimizer = torch.optim.Adam(model.parameters(), lr=.001)
        image = torch.rand(1, 1, 5, 5, 5)
        brain, tissue, label = (image > .5).float(), torch.randint(0, 4, image.shape), torch.tensor([1])
        def objective():
            output = model(image, image, tissue, tissue, True)
            losses = original_losses(output, brain, label)
            losses['registration'] = F.mse_loss(output[2][-1], image)
            return sum(w * losses[t] for t, w in zip(TASKS, (1., .1, 1., 1.)))
        def score():
            with torch.no_grad():
                logits = model(image, image, tissue, tissue, False)[-1]
                return {'classification_loss': float(F.cross_entropy(logits, label)), 'logits': logits.tolist()}
        objective().backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        return model, optimizer, objective, score

    def test_spatial_null_calibration_restores_model_adam_and_random_state(self):
        model, optimizer, objective, score = self.fixture()
        before = copy.deepcopy((model.state_dict(), optimizer.state_dict()))
        rng = torch.get_rng_state()
        with patch('torch.cuda._lazy_init', side_effect=AssertionError('CPU only')):
            result = calibrate(model, optimizer, objective, score, repeats=2)
        for repeat in result['repetitions']:
            self.assertEqual(repeat['raw_gradients']['max_abs'], 0)
            self.assertEqual(set(repeat['raw_gradients_by_module']), {'extraction', 'affine', 'segmentation', 'classifier'})
            self.assertTrue(all(value['max_abs'] == 0 for value in repeat['raw_gradients_by_module'].values()))
            self.assertEqual(repeat['null_action_reward']['float32'], 0)
            self.assertEqual(repeat['stored_gradient_replay_reward']['float32'], 0)
            self.assertEqual(repeat['initial_reference_first'], repeat['initial_reference_second'])
            for branch in repeat['branches'].values():
                self.assertEqual(branch['parameter_difference_from_backward']['max_abs'], 0)
                self.assertEqual(branch['adam_difference_from_backward']['max_abs'], 0)
                self.assertEqual(branch['repeated_forward_reward']['float32'], 0)
                self.assertLessEqual(branch['gradient_norm_after_clip'], 1.000001)
        first, second = result['repetitions']
        self.assertEqual(first['branches'], second['branches'])
        self.assertEqual(first['objective'], second['objective'])
        self.assertEqual(first['raw_gradient_sha256'], second['raw_gradient_sha256'])
        torch.testing.assert_close(rng, torch.get_rng_state(), rtol=0, atol=0)
        for a, b in zip(tensor_leaves(before), tensor_leaves((model.state_dict(), optimizer.state_dict()))):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        json.dumps(result, allow_nan=False)

    def test_reference_failure_also_restores_optimizer_and_parameters(self):
        model, optimizer, objective, score = self.fixture()
        before = copy.deepcopy((model.state_dict(), optimizer.state_dict()))
        pointers = [p.data_ptr() for p in model.parameters()]
        calls = 0
        def fail_after_step():
            nonlocal calls
            calls += 1
            if calls == 5:
                raise RuntimeError('diagnostic fixture failure')
            return score()
        with self.assertRaisesRegex(RuntimeError, 'fixture failure'):
            calibrate(model, optimizer, objective, fail_after_step)
        difference = tensor_difference(tensor_leaves(before), tensor_leaves((model.state_dict(), optimizer.state_dict())))
        self.assertEqual(difference['max_abs'], 0)
        self.assertEqual(pointers, [p.data_ptr() for p in model.parameters()])

    def test_same_gradient_replay_is_a_distinct_step_and_detects_perturbed_shadow(self):
        model, optimizer, objective, score = self.fixture()
        original_grad = torch.autograd.grad
        def perturb(*args, **kwargs):
            return tuple(g + .01 if g is not None else None for g in original_grad(*args, **kwargs))
        with patch('torch.autograd.grad', side_effect=perturb):
            row = calibrate(model, optimizer, objective, score)['repetitions'][0]
        self.assertGreater(row['raw_gradients']['max_abs'], .009)
        self.assertEqual(row['branches']['stored_gradient_replay']['parameter_difference_from_backward']['max_abs'], 0)
        self.assertGreater(row['branches']['autograd']['parameter_difference_from_backward']['max_abs'], 0)
        self.assertGreater(row['branches']['autograd']['adam_difference_from_backward']['max_abs'], 0)

    def test_cpu_affine_adaptation_changes_only_constant_placement_and_restores_functions(self):
        def forbidden(batch_size):
            raise AssertionError('CUDA constructor called')
        module = SimpleNamespace(get_batch_identity_theta_3_4=forbidden, get_batch_identity_theta_4_4=forbidden)
        with cpu_affine_constants(module) as names:
            self.assertEqual(len(names), 2)
            for batch in (1, 3):
                for rows in (3, 4):
                    actual = getattr(module, f'get_batch_identity_theta_{rows}_4')(batch)
                    expected = torch.tensor([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], dtype=torch.float32)
                    expected = expected.reshape(4, 4)[:rows].unsqueeze(0).repeat(batch, 1, 1)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    self.assertEqual(actual.device.type, 'cpu')
        self.assertIs(module.get_batch_identity_theta_3_4, forbidden)
        self.assertIs(module.get_batch_identity_theta_4_4, forbidden)

    def test_direct_reference_primitive_has_zero_cpu_reward_and_restores_caller(self):
        from unibrain_agent.transfer_reward import step_against_reference
        model, optimizer, objective, score = self.fixture()
        before = copy.deepcopy((model.state_dict(), optimizer.state_dict()))
        observed = []
        def reference(*args):
            value = score()
            observed.append(value)
            return {'classification': torch.tensor(value['classification_loss'])}
        def production_step(total):
            with patch('unibrain_agent.transfer_reward.reference_losses', side_effect=reference) as scored:
                baseline, actual = step_against_reference(model, optimizer, total, None, None)
            self.assertEqual(scored.call_count, 2)
            self.assertEqual(float(baseline['classification']), observed[-2]['classification_loss'])
            self.assertEqual(float(actual['classification']), observed[-1]['classification_loss'])
            return observed[-2], observed[-1]
        result = calibrate(model, optimizer, objective, score, production_step=production_step)
        row = result['repetitions'][0]['production_primitive']
        self.assertEqual(row['null_action_reward']['float32'], 0)
        self.assertEqual(row['reference_difference']['logits']['max_abs'], 0)
        self.assertEqual(row['parameter_difference_from_manual_backward']['max_abs'], 0)
        self.assertEqual(row['adam_difference_from_manual_backward']['max_abs'], 0)
        self.assertEqual(tensor_difference(tensor_leaves(before), tensor_leaves(
            (model.state_dict(), optimizer.state_dict())))['max_abs'], 0)

    def test_production_callback_failure_restores_state_after_an_optimizer_step(self):
        model, optimizer, objective, score = self.fixture()
        before = copy.deepcopy((model.state_dict(), optimizer.state_dict()))
        rng = torch.get_rng_state()
        pointers = [p.data_ptr() for p in model.parameters()]
        def failing_step(total):
            optimizer.step()
            torch.rand(3)
            raise RuntimeError('primitive callback failed')
        with self.assertRaisesRegex(RuntimeError, 'primitive callback failed'):
            calibrate(model, optimizer, objective, score, production_step=failing_step)
        self.assertEqual(tensor_difference(tensor_leaves(before), tensor_leaves(
            (model.state_dict(), optimizer.state_dict())))['max_abs'], 0)
        self.assertEqual(pointers, [p.data_ptr() for p in model.parameters()])
        torch.testing.assert_close(rng, torch.get_rng_state(), rtol=0, atol=0)

    def test_output_cannot_replace_inputs_or_write_inside_a_training_run(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = SimpleNamespace(code=root/'code', source=root/'source', data=root/'data',
                                   checkpoint=root/'run/last.pt', output=root/'diagnostic')
            check_output(args)
            for destination in (root, args.code/'new', args.data/'new', args.checkpoint.parent/'new'):
                args.output = destination
                with self.assertRaises(ValueError):
                    check_output(args)
