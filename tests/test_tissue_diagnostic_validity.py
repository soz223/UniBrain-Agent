import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from unibrain_agent.replacement_training import evaluate


def class_dice(prediction, reference, mode):
    labels = (1, 2, 3) if mode == 'gm' else (1,)
    values = []
    for label in labels:
        left, right = prediction.reshape(-1) == label, reference.reshape(-1) == label
        values.append((2 * (left & right).sum() + 1e-5) / (left.sum() + right.sum() + 1e-5))
    return torch.stack(values).mean()


class TissueDiagnosticTests(unittest.TestCase):
    def test_class_dice_ignores_unannotated_voxels_but_counts_valid_background_errors(self):
        shape = (1, 1, 2, 2, 2)
        tissue = torch.tensor([1, 1, 2, 2, 3, 3, 0, 0]).reshape(shape)
        predicted = torch.tensor([1, 2, 2, 1, 3, 0, 1, 3]).reshape(1, 2, 2, 2)
        valid = np.array([1, 0, 1, 0, 1, 0, 1, 0], dtype=bool).reshape(1, 2, 2, 2)
        image, atlas = torch.ones(shape), torch.ones(shape)
        logits = F.one_hot(predicted, 4).movedim(-1, 1).float() * 3

        class Dataset(list):
            tissue_validity = valid

        class Model(torch.nn.Module):
            paper_original = True

            def forward(self, ref, mov, ref_am, ref_aal, if_train):
                affine = torch.eye(3, 4).unsqueeze(0)
                self.last_inverse_grid = F.affine_grid(affine, shape, align_corners=True)
                target = F.one_hot(tissue[:, 0], 4).movedim(-1, 1).float()
                return ([image], [image * .8], [image], [affine], [affine], logits,
                        target, None, atlas, None, torch.tensor([[1., 0.]]))

        utility = SimpleNamespace(compute_label_dice_v2=class_dice, compute_label_jaccard_v2=class_dice,
            f1_loss=lambda *args: torch.tensor(1.), jaccard_loss=lambda *args: torch.tensor(1.),
            mutual_information=lambda *args: torch.tensor(.5), normalized_cross_correlation=lambda *args: torch.tensor(.9))
        with patch.dict(sys.modules, {'model': SimpleNamespace(GCC=lambda: lambda *args: torch.tensor(.1)), 'utils': utility}), \
             patch('unibrain_agent.replacement_training.sample_tensors',
                   return_value=(image, image, tissue.float(), atlas, torch.tensor([0]))):
            case = evaluate(Model(), Dataset([('case',)]), [image, tissue.float(), atlas])['cases'][0]

        expected = (2 + 1e-5) / (3 + 1e-5)
        self.assertAlmostEqual(case['diagnostic_tissue_1_dice'], expected, places=6)
        self.assertEqual(case['diagnostic_tissue_2_dice'], 1.)
        self.assertEqual(case['diagnostic_tissue_3_dice'], 1.)
        self.assertAlmostEqual(case['tissue_dice'], (expected + 2) / 3, places=6)
