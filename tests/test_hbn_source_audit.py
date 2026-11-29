import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np

from scripts.audit_hbn_sources import build_manifest, remap_tissue, source_path, transform_contract


class HBNSourceAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "source"
        self.root.mkdir()
        self.manifests = self.root / "manifests"
        self.manifests.mkdir()
        self.sid = "synthetic01"
        self.raw_key = "bids/raw_t1w.nii.gz"
        self.selected = {"subject": self.sid, "sex": "F", "label": "0", "age": "10", "site": "test",
                         "raw_key": self.raw_key, "source_match": "acquisition_reconstruction_and_run", "family_id": ""}
        self.audit = {"subject": self.sid, "raw": {"key": self.raw_key}, "source_names": ["reference_T1w.nii.gz"],
                      "source_match": self.selected["source_match"], "raw_candidates": [{"key": self.raw_key}]}
        image = np.arange(216, dtype=np.float32).reshape(6, 6, 6)
        arrays = {"raw_t1w": image, "reference_t1w": image,
                  "brain_mask": np.ones_like(image), "tissue_segmentation": image % 4}
        self.files, self.receipts = [], []
        for role, values in arrays.items():
            path = self.root / f"{role}.nii.gz"
            nib.save(nib.Nifti1Image(values, np.eye(4)), path)
            self.add_file(role, path)
        for role, name, content in (
            ("raw_sidecar", "raw.json", {}),
            ("synthetic01_desc-brain_mask.json", "brain.json", {"RawSources": ["bids/reference_T1w.nii.gz"]}),
            ("synthetic01_desc-preproc_T1w.json", "reference.json", {"SkullStripped": False}),
        ):
            path = self.root / name
            path.write_text(json.dumps(content))
            self.add_file(role, path)
        path = self.root / "transform.h5"
        path.write_bytes(b"\x89HDF\r\n\x1a\n")
        self.add_file("mni6_to_t1w_transform", path)
        self.write_manifests()

    def add_file(self, role, path):
        stat = path.stat()
        row = {"subject": self.sid, "role": role, "relative_path": path.name, "size": stat.st_size}
        self.files.append(row)
        self.receipts.append({**row, "mtime_ns": stat.st_mtime_ns,
                              "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})

    def write_manifests(self):
        with (self.manifests / "selected_subjects.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(self.selected))
            writer.writeheader()
            writer.writerow(self.selected)
        (self.manifests / "raw_selection_audit.json").write_text(json.dumps([self.audit]))
        for name, rows in (("download_files.jsonl", self.files), ("download_receipts.jsonl", self.receipts)):
            (self.manifests / name).write_text("\n".join(json.dumps(row) for row in rows))

    def test_complete_metadata_never_approves_training(self):
        result = build_manifest(self.root, probe_count=1)
        self.assertFalse(result["training_allowed"])
        self.assertEqual(result["summary"]["subjects_with_metadata_issues"], 0)
        subject = result["subjects"][0]
        self.assertFalse(subject["alignment_approved"])
        self.assertFalse(subject["training_allowed"])
        self.assertAlmostEqual(subject["pixel_probe"]["raw_reference_brain_correlation"], 1)
        self.assertEqual(result["tissue_label_mapping"]["lookup"], [0, 2, 3, 1])

    def test_ambiguous_source_is_retained(self):
        self.selected["source_match"] = self.audit["source_match"] = "curated_source_omits_run"
        self.audit["raw_candidates"].append({"key": "bids/second_run.nii.gz"})
        self.write_manifests()
        result = build_manifest(self.root)
        self.assertEqual(result["summary"]["ambiguous_sources"], 1)
        self.assertEqual(len(result["subjects"][0]["raw_candidates"]), 2)

    def test_sex_encoding_mismatch_is_reported(self):
        self.selected["label"] = "1"
        self.write_manifests()
        result = build_manifest(self.root)
        self.assertEqual(result["summary"]["issue_counts"]["sex_label_mismatch"], 1)

    def test_grid_mismatch_blocks_pixel_probe(self):
        path = self.root / "raw_t1w.nii.gz"
        image = nib.load(path)
        values = image.get_fdata()
        affine = image.affine.copy()
        affine[0, 3] = 5
        nib.save(nib.Nifti1Image(values, affine), path)
        result = build_manifest(self.root, probe_count=1)
        self.assertEqual(result["summary"]["raw_reference_grid_mismatches"], 1)
        self.assertEqual(result["subjects"][0]["pixel_probe"]["status"], "blocked_by_grid_mismatch")
        self.assertIn("receipt_mismatch:raw_t1w", result["subjects"][0]["metadata_issues"])

    def test_missing_file_is_reported(self):
        (self.root / "raw_t1w.nii.gz").unlink()
        result = build_manifest(self.root)
        self.assertIn("missing_file:raw_t1w", result["subjects"][0]["metadata_issues"])

    def test_invalid_tissue_probe_retains_blocked_subject(self):
        path = self.root / "tissue_segmentation.nii.gz"
        nib.save(nib.Nifti1Image(np.full((6, 6, 6), 7, dtype=np.uint8), np.eye(4)), path)
        result = build_manifest(self.root, probe_count=1)
        self.assertEqual(result["summary"]["subjects"], 1)
        self.assertEqual(result["subjects"][0]["pixel_probe"]["status"], "failed")
        self.assertFalse(result["subjects"][0]["training_allowed"])

    def test_selection_and_provenance_disagreements_are_reported(self):
        self.audit["raw"]["key"] = "bids/different.nii.gz"
        self.audit["source_names"] = ["different_reference.nii.gz"]
        self.write_manifests()
        issues = build_manifest(self.root)["subjects"][0]["metadata_issues"]
        self.assertIn("source_selection_mismatch", issues)
        self.assertIn("derivative_provenance_mismatch", issues)

    def test_path_escape_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "escapes"):
            source_path(self.root, "../outside.nii.gz")

    def test_tissue_mapping_and_invalid_values(self):
        np.testing.assert_array_equal(remap_tissue(np.array([0, 1, 2, 3])), [0, 2, 3, 1])
        for values in ([4], [-1], [1.5], [float("nan")]):
            with self.assertRaises(ValueError):
                remap_tissue(values)

    def test_transform_order_requires_explicit_alignment(self):
        result = transform_contract("transform.h5")
        self.assertEqual(result["ants_argument_order"], ["reference_to_raw", "mni6_to_reference"])
        self.assertIsNone(result["reference_to_raw"])
        self.assertFalse(result["reference_to_raw_approved"])


if __name__ == "__main__":
    unittest.main()
