import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np

from scripts.audit_hbn_alignment import measure_alignment


class HBNAlignmentTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.paths = {}
        self.image = np.arange(216, dtype=np.float32).reshape(6, 6, 6) + 1
        self.write("raw_t1w", self.image)
        self.write("reference_t1w", self.image)
        self.write("brain_mask", np.ones_like(self.image))
        self.write("tissue_segmentation", self.image % 4)

    def write(self, role, values, affine=None):
        self.paths[role] = self.root / f"{role}.nii.gz"
        nib.save(nib.Nifti1Image(values, np.eye(4) if affine is None else affine), self.paths[role])

    def test_matching_images_remain_unapproved(self):
        result = measure_alignment(self.paths)
        self.assertAlmostEqual(result["raw_reference_brain_cc"], 1)
        self.assertAlmostEqual(result["brain_volume_ratio"], 1)
        self.assertAlmostEqual(result["brain_inside_raw_fov_fraction"], 1)
        self.assertFalse(result["training_allowed"])
        self.assertFalse(result["alignment_approved"])

    def test_same_grid_does_not_hide_low_correlation(self):
        self.write("raw_t1w", self.image[::-1].copy())
        result = measure_alignment(self.paths)
        self.assertTrue(result["raw_reference_grid_match"])
        self.assertIn("low_brain_region_correlation", result["review_reasons"])

    def test_physical_grid_mapping_reports_fov_loss(self):
        affine = np.eye(4)
        affine[0, 3] = 1
        self.write("raw_t1w", self.image, affine)
        result = measure_alignment(self.paths)
        self.assertFalse(result["raw_reference_grid_match"])
        self.assertAlmostEqual(result["brain_inside_raw_fov_fraction"], 5 / 6)
        self.assertAlmostEqual(result["brain_volume_ratio"], 5 / 6)
        self.assertIn("brain_mask_coverage_or_volume_change", result["review_reasons"])

    def test_reference_label_grid_mismatch_is_rejected(self):
        affine = np.eye(4)
        affine[0, 3] = 1
        self.write("brain_mask", np.ones_like(self.image), affine)
        with self.assertRaisesRegex(ValueError, "grids"):
            measure_alignment(self.paths)

    def test_nonfinite_and_unsupported_labels_are_rejected(self):
        self.write("tissue_segmentation", np.full_like(self.image, 4))
        with self.assertRaises(ValueError):
            measure_alignment(self.paths)
        self.write("tissue_segmentation", self.image % 4)
        self.write("raw_t1w", np.full_like(self.image, np.nan))
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            measure_alignment(self.paths)


if __name__ == "__main__":
    unittest.main()
