import hashlib
import unittest

import numpy as np

from unibrain_agent.native_resampling import normalize_native, plan_grid


class NativeResamplingTests(unittest.TestCase):
    def test_legacy_float32_bytes_across_intensity_scales(self):
        expected = (
            'ebd42805a4c94b879f74fcf593d7f6932991ad8676254126d21c3c92eac0684f',
            '6e12a3a652399cc18498ca32c63b06c77f0073d15e313ca9b514a11518edfdef',
            '5f572d6e16ab3b10a13017a164bfc0124f7781082af3a857a31cceec83b9db48',
        )
        for i, scale in enumerate((1., 1e-9, 1e9)):
            data = np.arange(13 * 17 * 19, dtype=np.float64).reshape(13, 17, 19)
            data = (data - (100 if i % 2 else 0)) * scale
            data[:3] = 0
            with self.subTest(scale=scale):
                normalized, _ = normalize_native(data)
                self.assertEqual(normalized.dtype, np.float32)
                digest = hashlib.sha256(normalized.astype('<f4').tobytes()).hexdigest()
                self.assertEqual(digest, expected[i])

    def test_rotated_source_is_covered_in_world_coordinates(self):
        data = np.zeros((13, 17, 19))
        data[2:11, 3:16, 4:18] = 1
        affine = np.array([[0., -3., 0., 40.], [2., 0., 0., -50.], [0., 0., -4., 70.], [0., 0., 0., 1.]])
        before = data.copy()
        result = plan_grid(data, affine, target_size=16, voxel_size=1.)
        target = np.array(result['target_affine'])
        native = np.vstack((np.array(np.nonzero(data)), np.ones(int(data.sum()))))
        mapped = np.linalg.inv(target) @ affine @ native
        self.assertTrue(np.all(mapped[:3] >= -.5))
        self.assertTrue(np.all(mapped[:3] <= 15.5))
        self.assertEqual(result['foreground_retained_fraction'], 1.)
        self.assertTrue(result['fov_expanded'])
        self.assertGreater(np.linalg.det(target[:3, :3]), 0)
        np.testing.assert_array_equal(data, before)

    def test_fixed_field_of_view_fails_instead_of_cropping(self):
        data = np.ones((12, 12, 12))
        with self.assertRaisesRegex(ValueError, 'excludes'):
            plan_grid(data, np.eye(4), target_size=4, voxel_size=1., fov_mode='fixed')

    def test_image_center_and_brain_center_have_explicit_different_contracts(self):
        data = np.zeros((12, 12, 12))
        data[1:4, 2:5, 3:6] = 1
        brain = plan_grid(data, np.eye(4))
        image = plan_grid(data, np.eye(4), center_mode='image_center')
        self.assertEqual(brain['center_world_mm'], [2., 3., 4.])
        self.assertEqual(image['center_world_mm'], [5.5, 5.5, 5.5])
        self.assertEqual(brain, plan_grid(data, np.eye(4), center_mode='brain_bbox_center'))

    def test_normalization_preserves_source_and_clips_native_extremes(self):
        data = np.arange(1000, dtype=np.float64).reshape(10, 10, 10)
        original = data.copy()
        normalized, record = normalize_native(data)
        self.assertEqual(normalized.dtype, np.float32)
        self.assertEqual(float(normalized.min()), 0.)
        self.assertEqual(float(normalized.max()), 1.)
        self.assertEqual(record['thresholds'], [9.99, 989.01])
        self.assertEqual(record['order'], 'before_interpolation')
        self.assertEqual(record['domain'], 'all native voxels including background')
        np.testing.assert_array_equal(data, original)

    def test_invalid_images_and_affines_are_rejected(self):
        for data in (np.zeros((3, 3, 3)), np.full((3, 3, 3), np.nan), np.ones((3, 3))):
            with self.subTest(shape=data.shape), self.assertRaises(ValueError):
                plan_grid(data, np.eye(4))
            with self.assertRaises(ValueError):
                normalize_native(data)
        with self.assertRaises(ValueError):
            plan_grid(np.ones((3, 3, 3)), np.zeros((4, 4)))
        with self.assertRaises(ValueError):
            plan_grid(np.ones((3, 3, 3)), np.eye(4), spacing_step=0.)
