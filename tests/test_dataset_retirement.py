import tempfile
import unittest
from pathlib import Path

from unibrain_agent.data import OriginalDataset, check_dataset_status, load_split, templates
from unibrain_agent.native import check_original_runtime


class DatasetRetirementTests(unittest.TestCase):
    def test_retired_parent_blocks_all_loaders_before_reading(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "DATASET_RETIRED.json").write_text("{}")
            folder = root / "rounds" / "round1"
            for load in (lambda: OriginalDataset(folder / "data.npy"),
                         lambda: load_split(folder, "train"), lambda: templates(folder),
                         lambda: check_original_runtime({"data": str(folder)})):
                with self.assertRaisesRegex(ValueError, "Retired dataset"):
                    load()

    def test_file_marker_does_not_retire_unrelated_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "old.npy.retired.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "Retired dataset"):
                check_dataset_status(root / "old.npy")
            check_dataset_status(root / "new.npy")

    def test_symlink_cannot_bypass_retired_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            retired = root / "retired"
            retired.mkdir()
            (retired / "DATASET_RETIRED.json").write_text("{}")
            (retired / "data.npy").touch()
            alias = root / "alias.npy"
            try:
                alias.symlink_to(retired / "data.npy")
            except OSError:
                self.skipTest("Symlinks are unavailable")
            with self.assertRaisesRegex(ValueError, "Retired dataset"):
                check_dataset_status(alias)

    def test_building_dataset_is_blocked_until_validation_completes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            status = root / "DATASET_STATUS.json"
            status.write_text('{"training_allowed": false}')
            with self.assertRaisesRegex(ValueError, "validation is not complete"):
                check_dataset_status(root / "unibrain_master.npy")
            status.write_text('{"training_allowed": true}')
            check_dataset_status(root / "unibrain_master.npy")
