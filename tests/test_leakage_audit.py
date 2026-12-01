import csv
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from unibrain_agent.leakage_audit import audit, main


class LeakageAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.root = self.base / "cohort"
        self.root.mkdir()
        self.master = self.root / "unibrain_master.npy"
        data = np.zeros(10, dtype=[("id", "U32"), ("label", "i4"), ("raw_img_np", "f4", (2, 2, 2))])
        data["id"] = [f"private_subject_{i}" for i in range(10)]
        data["label"] = np.arange(10) % 2
        data["raw_img_np"] = np.arange(80, dtype=np.float32).reshape(10, 2, 2, 2)
        np.save(self.master, data)
        self.rows = [{"index": i, "subject_id": str(data[i]["id"]), "label": i % 2,
                      "family_group": f"private_family_{i // 2}"} for i in range(10)]
        for fold in range(1, 6):
            directory = self.root / "rounds" / f"round{fold}"
            directory.mkdir(parents=True)
            test = np.array([(fold - 1) * 2, (fold - 1) * 2 + 1])
            val = (test + 2) % 10
            train = np.array(sorted(set(range(10)) - set(test) - set(val)))
            for split, indices in (("train", train), ("val", val), ("test", test)):
                np.save(directory / f"{split}_indices.npy", indices)
                for index in indices:
                    self.rows[int(index)][f"round{fold}"] = split
        self.write_rows()
        self.write_json("split_audit.json", {"family_information_available": True})
        self.sources = [{"id": row["subject_id"], "label": row["label"], "raw": f"private_source_{i}.nii"}
                        for i, row in enumerate(self.rows)]
        self.write_json("sources.json", self.sources)

    def write_json(self, name, value):
        (self.root / name).write_text(json.dumps(value), encoding="utf-8")

    def write_rows(self):
        with (self.root / "split_assignments.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)

    def change_master(self, mutate):
        data = np.load(self.master)
        mutate(data)
        np.save(self.master, data)

    def test_valid_cohort_hashes_real_bytes_and_redacts_identifiers(self):
        report = audit(self.root, hash_images=True)
        self.assertEqual(report["status"], "passed")
        self.assertEqual(report["family_isolation"], "verified_against_supplied_groups")
        self.assertEqual(report["images"]["hashed"], 10)
        self.assertEqual(report["images"]["bytes_per_image"], 32)
        self.assertNotIn("private_", json.dumps(report))

    def test_overlapping_actual_indices_fail_despite_csv(self):
        path = self.root / "rounds/round1/train_indices.npy"
        np.save(path, np.array([0, 5, 6, 7, 8, 9]))
        report = audit(self.root)
        self.assertEqual(report["status"], "failed")
        self.assertIn("fold_1_train_test_overlap", report["violations"])

    def test_repeated_index_and_invalid_bounds_fail(self):
        path = self.root / "rounds/round1/train_indices.npy"
        np.save(path, np.array([4, 4, 6, 7, 8, 9]))
        self.assertIn("fold_1_train_duplicate_indices", audit(self.root)["violations"])
        np.save(path, np.array([100]))
        self.assertIn("invalid_fold_indices", audit(self.root)["violations"])

    def test_family_overlap_fails_with_disjoint_subjects(self):
        self.rows[4]["family_group"] = self.rows[0]["family_group"]
        self.write_rows()
        report = audit(self.root)
        self.assertEqual(report["family_isolation"], "failed")
        self.assertEqual(report["folds"][0]["overlaps"]["train_test"]["indices"], 0)
        self.assertGreater(report["folds"][0]["overlaps"]["train_test"]["family_group"], 0)

    def test_duplicate_master_identity_fails(self):
        self.change_master(lambda data: data["id"].__setitem__(1, data["id"][0]))
        self.assertIn("invalid_or_duplicate_subject_ids", audit(self.root)["violations"])

    def test_truncated_sources_and_wrong_label_fail(self):
        self.write_json("sources.json", self.sources[:-1])
        self.assertIn("source_count_mismatch", audit(self.root)["violations"])
        self.sources[0]["label"] = 1
        self.write_json("sources.json", self.sources)
        self.assertIn("source_id_label_mismatches", audit(self.root)["violations"])

    def test_duplicate_raw_source_paths_fail(self):
        self.sources[1]["raw"] = self.sources[0]["raw"]
        self.write_json("sources.json", self.sources)
        self.assertIn("source_duplicate_raw_paths", audit(self.root)["violations"])

    def test_actual_duplicate_images_fail_and_locate_cross_partition(self):
        self.change_master(lambda data: data["raw_img_np"].__setitem__(4, data["raw_img_np"][0]))
        report = audit(self.root, hash_images=True)
        self.assertIn("exact_duplicate_images", report["violations"])
        self.assertEqual(report["images"]["duplicate_groups"], 1)
        self.assertEqual(report["images"]["cross_partition_duplicate_groups"][0], 1)

    def test_nonfinite_and_truncated_image_corruption_fail(self):
        self.change_master(lambda data: data["raw_img_np"].__setitem__((0, 0, 0, 0), np.nan))
        self.assertIn("nonfinite_images", audit(self.root, hash_images=True)["violations"])
        with self.master.open("r+b") as handle:
            handle.truncate(self.master.stat().st_size - 4)
        self.assertEqual(audit(self.root, hash_images=True)["status"], "failed")

    def test_absent_family_is_a_limitation(self):
        for row in self.rows:
            row.pop("family_group")
        self.write_rows()
        self.write_json("split_audit.json", {"family_information_available": False})
        report = audit(self.root)
        self.assertEqual(report["status"], "passed")
        self.assertEqual(report["family_isolation"], "not_established")
        self.assertFalse(report["family_groups_checked"])

    def test_module_cli_exit_status_and_read_only_output(self):
        output = self.base / "report.json"
        process = subprocess.run([sys.executable, "-m", "unibrain_agent.leakage_audit", str(self.root),
                                  "--output", str(output), "--hash-images"], capture_output=True, text=True)
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertNotIn("private_", process.stdout)
        self.change_master(lambda data: data["label"].__setitem__(0, 1))
        with redirect_stdout(io.StringIO()):
            self.assertEqual(main([str(self.root), "--output", str(output)]), 1)
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            main([str(self.root), "--output", str(self.root / "report.json")])
        self.assertFalse((self.root / "report.json").exists())


if __name__ == "__main__":
    unittest.main()
