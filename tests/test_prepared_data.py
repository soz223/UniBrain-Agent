import csv
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from unibrain_agent import prepared_data as prepared
from unibrain_agent.reference_validity import validity_for


class PreparedDataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.root = self.base / "cohort"
        self.root.mkdir()
        self.shape = (5, 5, 5)
        self.shape_patch = patch.object(prepared, "SHAPE", self.shape)
        self.shape_patch.start()
        self.addCleanup(self.shape_patch.stop)
        dtype = [("id", "U8"), ("label", "i8")] + [(key, "f4", self.shape) for key in prepared.FIELDS[2:]]
        data = np.zeros(10, dtype=dtype)
        data["id"] = [f"s{i}" for i in range(10)]
        data["label"] = np.arange(10) % 2
        data["raw_img_np"] = .5
        data["raw_img_brain_mask_np"] = 1
        data["raw_img_gm_mask_np"] = 2
        self.master = self.root / "unibrain_master.npy"
        np.save(self.master, data)
        self.rows = [{"index": i, "subject_id": f"s{i}", "label": i % 2, "family_group": f"f{i//2}"} for i in range(10)]
        for fold in range(1, 6):
            directory = self.root / "rounds" / f"round{fold}"
            directory.mkdir(parents=True)
            test = np.array([(fold - 1) * 2, (fold - 1) * 2 + 1])
            val = (test + 2) % 10
            train = np.array(sorted(set(range(10)) - set(test) - set(val)))
            for split, indices in (("train", train), ("val", val), ("test", test)):
                np.save(directory / f"{split}_indices.npy", indices)
                for i in indices:
                    self.rows[int(i)][f"round{fold}"] = split
        self.write_assignments()
        for i in range(10):
            directory = self.root / "subjects" / f"s{i}"
            directory.mkdir(parents=True)
            mask = np.ones(self.shape, bool)
            mask.flat[i] = False
            np.save(directory / "tissue_valid_mask.npy", mask)
        self.write("DATASET_STATUS.json", {"status": "complete", "training_allowed": True, "subjects": 10})
        self.write("dataset.json", {"subjects_expected": 10, "label_field": "sex", "label_encoding": {"female": 0, "male": 1},
                                   "selected_scans_per_subject": 1, "target_shape": list(self.shape), "version": "test"})
        self.write("delivery_check.json", {"status": "passed", "cohort": "hcp", "subjects": 10, "grouping": "family"})
        self.write("validation_report.json", {"status": "complete", "training_allowed": True, "checked": 10, "expected": 10,
                                             "failed": [], "review": [], "master_file_sha256": prepared.file_hash(self.master)})
        self.write("split_audit.json", {"family_information_available": True})
        (self.root / "templates").mkdir()
        atlas = (np.arange(125) % 117).reshape(self.shape).astype("f4")
        for filename, array in zip(prepared.TEMPLATES, (np.ones(self.shape, "f4"), np.ones(self.shape, "f4"), atlas)):
            np.save(self.root / "templates" / filename, array)
        self.write("templates/resample_provenance.json", {"geometry": {"target_shape": list(self.shape), "target_affine": np.eye(4).tolist()}})

    def write(self, name, value):
        (self.root / name).write_text(json.dumps(value), encoding="utf-8")

    def write_assignments(self):
        with (self.root / "split_assignments.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)

    def audit(self, cache=True):
        return prepared.prepared_preflight(self.root, "hcp", 1, self.base / "cache" if cache else None)

    def test_indexed_loader_preserves_order_and_validity(self):
        datasets = prepared.prepared_datasets(self.root, 1)
        data = datasets["val"]
        self.assertIsInstance(data.array.master, np.memmap)
        self.assertEqual(data.array["id"].tolist(), ["s2", "s3"])
        self.assertEqual(data.array["label"].tolist(), [0, 1])
        self.assertEqual(data[0][0], "s2")
        self.assertEqual(len(data[0]), 6)
        self.assertEqual(len(data.array[:1]), 1)
        mask = validity_for(torch.utils.data.Subset(data, [1]), 0, "cpu")
        self.assertFalse(mask.flatten()[3])
        self.assertTrue(mask.flatten()[2])
        with self.assertRaisesRegex(ValueError, "Read imaging rows"):
            data.array["raw_img_np"]

    def test_full_audit_and_relocation_keep_content_identity(self):
        result = self.audit()
        self.assertTrue(result["cohort"]["family_disjoint_verified"])
        self.assertEqual(result["splits"]["train"]["count"], 6)
        original = result["data_hashes"]
        moved = self.base / "moved"
        self.root.rename(moved)
        self.root = moved
        self.assertEqual(original, self.audit()["data_hashes"])

    def test_family_leakage_is_rejected_even_if_old_audit_claims_pass(self):
        self.rows[2]["family_group"] = self.rows[0]["family_group"]
        self.write_assignments()
        with self.assertRaisesRegex(ValueError, "overlaps subjects or related groups"):
            self.audit()

    def test_index_change_cannot_hide_behind_assignment_metadata(self):
        path = self.root / "rounds/round1/train_indices.npy"
        indices = np.load(path)
        indices[0] = 0
        np.save(path, indices)
        with self.assertRaisesRegex(ValueError, "membership disagrees"):
            self.audit()

    def test_cache_rechecks_changed_files_and_retirement(self):
        first = self.audit()
        second = self.audit()
        if os.name != "nt":
            self.assertGreater(second["master_integrity"]["cache_hits"], 0)
        else:
            self.assertEqual(second["master_integrity"]["cache_hits"], 0)
        data = np.load(self.master, mmap_mode="r+")
        data["raw_img_np"][0, 0, 0, 0] = .2
        data.flush()
        del data
        with self.assertRaisesRegex(ValueError, "audited checksum"):
            self.audit()
        self.write("DATASET_RETIRED.json", {})
        with self.assertRaisesRegex(ValueError, "Retired dataset"):
            self.audit()

    def test_declared_checksum_and_empty_tissue_reference_fail(self):
        validation = json.loads((self.root / "validation_report.json").read_text())
        validation["master_file_sha256"] = "0" * 64
        self.write("validation_report.json", validation)
        with self.assertRaisesRegex(ValueError, "audited checksum"):
            self.audit()
        np.save(self.root / "subjects/s2/tissue_valid_mask.npy", np.zeros(self.shape, bool))
        with self.assertRaisesRegex(ValueError, "validity mask"):
            prepared.prepared_datasets(self.root, 1)["val"].tissue_validity[0]

    def test_bad_labels_and_cross_dataset_name_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "dataset name"):
            prepared.prepared_preflight(self.root, "abcd", 1)
        data = np.load(self.master, mmap_mode="r+")
        data["label"][0] = 4
        data.flush()
        del data
        with self.assertRaisesRegex(ValueError, "labels are invalid"):
            self.audit()

    def test_unknown_atlas_value_is_rejected_at_access(self):
        data = np.load(self.master, mmap_mode="r+")
        data["raw_img_aal_mask_np"][2, 0, 0, 0] = 1000
        data.flush()
        del data
        with self.assertRaisesRegex(ValueError, "template vocabulary"):
            prepared.prepared_datasets(self.root, 1)["val"][0]

    def test_cache_must_not_write_into_data(self):
        with self.assertRaisesRegex(ValueError, "outside immutable data"):
            prepared.prepared_preflight(self.root, "hcp", 1, self.root / "cache")

    def test_payload_and_chunk_audits_are_verified(self):
        import hashlib
        validation = json.loads((self.root / "validation_report.json").read_text())
        validation.pop("master_file_sha256")
        data = np.load(self.master, mmap_mode="r")
        validation["master_rows_sha256"] = hashlib.sha256(data.tobytes()).hexdigest()
        self.write("validation_report.json", validation)
        self.assertTrue(self.audit()["master_integrity"]["matches_delivery_row_checksums"])
        validation.pop("master_rows_sha256")
        validation["master_chunk_checksums"] = [{"start": start, "stop": stop, "rows": stop-start,
            "master_rows_sha256": hashlib.sha256(data[start:stop].tobytes()).hexdigest()}
            for start, stop in ((0, 3), (3, 10))]
        self.write("validation_report.json", validation)
        self.assertTrue(self.audit()["master_integrity"]["matches_delivery_row_checksums"])
        validation["master_chunk_checksums"][1]["master_rows_sha256"] = "0" * 64
        self.write("validation_report.json", validation)
        with self.assertRaisesRegex(ValueError, "master rows differ"):
            self.audit()

    def test_master_fingerprint_covers_multiple_read_blocks(self):
        import hashlib
        source = self.base / "large.bin"
        content = bytes(range(256)) * 40000
        source.write_bytes(content)
        ranges = ((100, 5000000), (5000000, len(content)))
        spans = [(start, stop, hashlib.sha256(content[start:stop]).hexdigest()) for start, stop in ranges]
        digest = prepared._Hashes(None).master(source, spans)
        self.assertEqual(digest, hashlib.sha256(content).hexdigest())


if __name__ == "__main__":
    unittest.main()
