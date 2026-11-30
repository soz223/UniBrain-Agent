import copy
import json
import random
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts.calibrate_reward import tensor_difference, tensor_leaves
from scripts.replay_coordination_step import augment_on_cpu, controlled_action, replay
from unibrain_agent.anchored_taskforce import AnchoredTaskForce
from unibrain_agent.taskforce import TASKS


class Model(torch.nn.Module):
    candidate_modules = ('ext_net', 'reg_net', 'feature_net', 'gnn_pred')
    paper_original = True

    def __init__(self):
        super().__init__()
        self.ext_net = torch.nn.Conv3d(1, 1, 1)
        self.reg_net = torch.nn.Conv3d(1, 1, 1)
        self.seg_net = torch.nn.Conv3d(1, 4, 1)
        self.feature_net = torch.nn.Linear(1, 2)
        self.gnn_pred = torch.nn.Linear(2, 2)

    def forward(self, ref, image, tissue, atlas, if_train):
        mask = self.ext_net(image).sigmoid()
        warped = self.reg_net(mask * image)
        target = torch.cat((warped, -warped, warped * .2, warped * .3), 1).softmax(1)
        logits = self.gnn_pred(self.feature_net(warped.mean().reshape(1, 1)))
        return None, [mask], [warped], None, None, self.seg_net(image), target, None, None, None, logits


class CoordinationReplayTests(unittest.TestCase):
    def test_controlled_actions_preserve_exploration_draws_and_restore_method(self):
        team = AnchoredTaskForce((1., .1, 1., 1.), batch_size=2)
        initial = copy.deepcopy(team.state_dict())
        outputs = {}
        for branch in ('null', 'fixed', 'learned'):
            team.load_state_dict(initial)
            with controlled_action(team, branch) as record:
                logits = team.action(torch.ones(4, 5))
            self.assertNotIn('action', team.__dict__)
            outputs[branch] = (record, team.generator.get_state().clone(), logits)
        for branch in ('fixed', 'learned'):
            self.assertEqual(outputs['null'][0]['proposed_logits'], outputs[branch][0]['proposed_logits'])
            self.assertTrue(torch.equal(outputs['null'][1], outputs[branch][1]))
        self.assertEqual(outputs['null'][2].count_nonzero(), 0)
        self.assertEqual(float(outputs['fixed'][2][TASKS.index('classification')]), .25)
        with self.assertRaisesRegex(RuntimeError, 'fixture'):
            with controlled_action(team, 'null'):
                raise RuntimeError('fixture')
        self.assertNotIn('action', team.__dict__)

    def test_cpu_augmentation_retains_identity_without_cuda(self):
        module = SimpleNamespace(random_affine_3D=lambda *args: torch.eye(4),
                                 param2theta=lambda *args: np.eye(4)[:3])
        image = torch.rand(1, 1, 4, 4, 4)
        mask = (image > .5).float()
        with patch('torch.cuda._lazy_init', side_effect=AssertionError('CPU only')):
            actual, label = augment_on_cpu(module, image, mask)
        torch.testing.assert_close(actual, image, rtol=0, atol=2e-7)
        torch.testing.assert_close(label, mask, rtol=0, atol=0)

    def fixture(self):
        torch.manual_seed(8)
        model = Model()
        optimizer = torch.optim.Adam(model.parameters(), lr=.001)
        team = AnchoredTaskForce((1., .1, 1., 1.), batch_size=2)
        team.reward_mode = 'classification_advantage'
        for value in range(3):
            team.replay.append((torch.ones(4, 5) * value, torch.zeros(4), .01 * value, torch.ones(4, 5)))
        image = torch.rand(1, 1, 4, 4, 4)
        brain = (image > .2).float()
        sample = (image, brain, brain, brain, torch.tensor([1]))
        reference = (image * .9, brain, brain, brain, torch.tensor([0]))
        config = dict(lambda_ext=1., lambda_reg=.1, lambda_seg=1., lambda_cls=1., if_train_aug=False)
        payload = {'identity': {'loss_scale': 1., 'seed': 17, 'taskforce_action_bound': 1.,
                               'coordination_reward': 'classification_advantage', 'model_gradient_clip': 0.},
                   'coordination': team.state_dict(), 'progress': {'steps': 100}}
        return model, optimizer, sample, reference, (image, brain, brain), config, payload

    def test_all_controls_restore_model_optimizer_rng_and_execute_policy_update(self):
        args = self.fixture()
        model, optimizer = args[:2]
        before = copy.deepcopy((model.state_dict(), optimizer.state_dict()))
        rng = torch.get_rng_state().clone()
        python_rng = random.getstate()
        with patch.dict('sys.modules', {'model': SimpleNamespace(GCC=torch.nn.MSELoss), 'utils': SimpleNamespace()}), \
                patch('torch.cuda.is_available', return_value=False), \
                patch('torch.cuda.device_count', return_value=0), \
                patch('torch.cuda._lazy_init', side_effect=AssertionError('CPU only')):
            result = replay(*args, 2, lambda value: None)
        self.assertEqual(len(result['records']), 6)
        self.assertEqual(len({row['augmented_inputs_sha256'] for row in result['records']}), 1)
        for row in result['records']:
            self.assertTrue(row['gradient_checks_passed'])
            self.assertEqual(row['policy_updates_after'], row['policy_updates_before'] + 1)
            if row['branch'] == 'null':
                self.assertEqual(row['weights'], row['base_weights'])
                self.assertEqual(row['reward'], 0.)
        for first, second in zip(result['records'][:3], result['records'][3:]):
            self.assertEqual(first['model_sha256'], second['model_sha256'])
            self.assertEqual(first['optimizer_sha256'], second['optimizer_sha256'])
        self.assertEqual(tensor_difference(tensor_leaves(before), tensor_leaves((model.state_dict(), optimizer.state_dict())))['max_abs'], 0.)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(python_rng, random.getstate())
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        json.dumps(result, allow_nan=False)

    def test_failed_reference_restores_state(self):
        args = self.fixture()
        model, optimizer = args[:2]
        before = copy.deepcopy((model.state_dict(), optimizer.state_dict()))
        with patch.dict('sys.modules', {'model': SimpleNamespace(GCC=torch.nn.MSELoss), 'utils': SimpleNamespace()}), \
                patch('torch.cuda.is_available', return_value=False), \
                patch('torch.cuda.device_count', return_value=0), \
                patch('unibrain_agent.transfer_reward.reference_losses', side_effect=RuntimeError('fixture reference')):
            with self.assertRaisesRegex(RuntimeError, 'fixture reference'):
                replay(*args, 1, lambda value: None)
        self.assertEqual(tensor_difference(tensor_leaves(before), tensor_leaves((model.state_dict(), optimizer.state_dict())))['max_abs'], 0.)
