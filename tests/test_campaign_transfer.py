import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.transfer_campaign import inspect_campaign, restore, snapshot
from unibrain_agent.portable_bundle import checksum, write_json


class CampaignTransferTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.campaign = self.root / "old"
        self.campaign.mkdir()
        self.pairs = []
        for dataset in ("hcp", "aomic", "abcd"):
            for fold in range(1, 6):
                directory = self.campaign / dataset / f"round{fold}"
                directory.mkdir(parents=True)
                jobs = []
                for arm in ("original", "agent"):
                    output = directory / arm
                    output.mkdir()
                    (output / "last.pt").write_bytes(f"{dataset}/{fold}/{arm}".encode())
                    write_json(output / "report.json", {"status": "budget_exhausted", "steps": 2})
                    (output / "updates.jsonl").write_text('{"step": 1}\n{"step": 2}\n')
                    jobs.append({"name": arm, "output": str(output), "cwd": "/old/code", "environment": {
                        "CUDA_VISIBLE_DEVICES": "GPU-old", "UNIBRAIN_SOURCES": "/old/sources", "OMP_NUM_THREADS": "2"},
                        "command": ["/old/python", "-u", "/old/code/scripts/train_replacement.py", "--prepared-data",
                                    "--source", "/old/source", "--data", "/old/data", "--data-cache", "/old/cache",
                                    "--output", str(output), "--gpu", "0", "--method", "original", "--epochs", "1000",
                                    "--seed", "17", "--coordination", "none" if arm == "original" else "taskforce",
                                    "--verify-gradients"]})
                path = directory / "paired_manifest.json"
                write_json(path, {"dataset": dataset, "fold": fold, "epochs": 1000, "jobs": jobs,
                                  "release_manifest": str(self.campaign / "release.json")})
                self.pairs.append(path.relative_to(self.campaign).as_posix())
        write_json(self.campaign / "release.json", {"code": {"trainer": "pinned"}})
        write_json(self.campaign / "campaign.json", {"version": 1, "epochs": 1000, "source": "/old/source",
                                                    "release": "release.json", "pairs": self.pairs, "excluded": {}})
        lane = self.campaign / "lanes" / "small"
        lane.mkdir(parents=True)
        write_json(lane / "campaign.json", {"version": 1, "epochs": 1000, "source": "/old/source",
                    "release": "../../release.json", "pairs": ["../../" + p for p in self.pairs[:10]], "excluded": {}})
        self.args = SimpleNamespace(manifest=self.campaign / "campaign.json", root=self.campaign,
                                    output=self.root / "snapshot", code=self.root / "code",
                                    source=self.root / "source", commit="a" * 40)
        self.registry = self.root / "data" / "registry.json"
        records = {}
        for dataset in ("hcp", "aomic", "abcd"):
            data = self.registry.parent / dataset
            data.mkdir(parents=True)
            write_json(data / "DATASET_STATUS.json", {"training_allowed": True})
            (data / "unibrain_master.npy").write_bytes(b"checked by trainer before use")
            records[dataset] = {"path": dataset, "training_allowed": True}
        write_json(self.registry, records)

    def fake_export(self, run, destination, code, **kwargs):
        destination = Path(destination)
        shutil.copytree(run, destination / "run")
        files = {p.relative_to(destination).as_posix(): {"bytes": p.stat().st_size, "sha256": checksum(p)}
                 for p in (destination / "run").iterdir()}
        write_json(destination / "bundle.json", {"schema": 1, "kind": "private_resume", "files": files})
        return {"manifest_sha256": checksum(destination / "bundle.json")}

    def create_snapshot(self):
        with patch("scripts.transfer_campaign.export_bundle", side_effect=self.fake_export), patch("scripts.transfer_campaign.verify_deployment"):
            return snapshot(self.args)

    def restore_args(self, digest):
        return SimpleNamespace(bundle=self.args.output, output=self.root / "new", registry=self.registry,
                               code=self.root / "code", source=self.root / "source", python=Path("/new/python"),
                               gpu="GPU-one", gpu_for=["abcd=GPU-two"], manifest_sha256=digest)

    def test_plan_handles_lane_parent_paths_under_explicit_root(self):
        plan = inspect_campaign(self.campaign / "lanes/small/campaign.json", self.campaign)
        self.assertEqual(len(plan["pairs"]), 10)
        self.assertEqual(plan["locks"], [])
        self.assertEqual(plan["pairs"][0]["runs"]["original"]["state"], "checkpoint_present")
        with self.assertRaisesRegex(ValueError, "trusted root"):
            inspect_campaign(self.campaign / "lanes/small/campaign.json", self.campaign / "lanes/small")

    def test_live_lane_lock_blocks_snapshot_of_unlocked_master(self):
        lock = self.campaign / "lanes/small/campaign.lock"
        lock.write_text("123")
        with self.assertRaisesRegex(ValueError, "every campaign lane"):
            snapshot(self.args)
        self.assertTrue(lock.exists())
        self.assertFalse(self.args.output.exists())

    def test_variant_and_pair_leases_block_snapshot_between_worker_turns(self):
        for name in ("controller.lock", ".original.controller.lock", "paired.lock"):
            with self.subTest(lock=name):
                lock = self.campaign / "lanes/small" / name
                lock.write_text("owned")
                with self.assertRaisesRegex(ValueError, "every campaign lane"):
                    snapshot(self.args)
                self.assertEqual(lock.read_text(), "owned")
                self.assertFalse(self.args.output.exists())
                lock.unlink()

    def test_variant_manifest_has_explicit_transfer_boundary(self):
        path = self.campaign / "variant.json"
        write_json(path, {"version": 1, "groups": [{"name": "hcp_candidate"}]})
        with self.assertRaisesRegex(ValueError, "per-run bundles"):
            inspect_campaign(path, self.campaign)

    def test_all_folds_restore_with_unchanged_parameters_and_two_lanes(self):
        result = self.create_snapshot()
        self.assertEqual(result["pairs"], 15)
        args = self.restore_args(result["manifest_sha256"])
        with patch("scripts.transfer_campaign.verify_deployment") as verify:
            moved = restore(args)
        verify.assert_called_once()
        self.assertEqual(moved["status"], "prepared_not_started")
        self.assertEqual(len(moved["lanes"]), 2)
        master = json.loads((args.output / "campaign.json").read_text())
        self.assertEqual(len(master["pairs"]), 15)
        self.assertEqual(master["epochs"], 1000)
        for relative in master["pairs"]:
            pair = json.loads((args.output / relative).read_text())
            for job in pair["jobs"]:
                command = job["command"]
                self.assertEqual(command[command.index("--epochs") + 1], "1000")
                self.assertEqual(command[command.index("--seed") + 1], "17")
                self.assertIn("--verify-gradients", command)
                self.assertEqual(command[command.index("--resume") + 1], str(Path(job["output"]) / "last.pt"))
                self.assertEqual(job["environment"]["CUDA_VISIBLE_DEVICES"], "GPU-two" if pair["dataset"] == "abcd" else "GPU-one")
                old = self.campaign / pair["dataset"] / f"round{pair['fold']}" / job["name"] / "last.pt"
                self.assertEqual(checksum(old), checksum(Path(job["output"]) / "last.pt"))

    def test_corrupt_run_never_publishes_partial_campaign(self):
        result = self.create_snapshot()
        (self.args.output / "runs/hcp/round1/original/run/last.pt").write_bytes(b"corrupted")
        args = self.restore_args(result["manifest_sha256"])
        with patch("scripts.transfer_campaign.verify_deployment"), self.assertRaisesRegex(ValueError, "checksum mismatch"):
            restore(args)
        self.assertFalse(args.output.exists())
        self.assertFalse(list(self.root.glob(".unibrain-campaign-restore-*")))

    def test_unstarted_fold_stays_unstarted_and_retired_data_blocks_restore(self):
        for arm in ("original", "agent"):
            shutil.rmtree(self.campaign / "abcd/round5" / arm)
        result = self.create_snapshot()
        args = self.restore_args(result["manifest_sha256"])
        with patch("scripts.transfer_campaign.verify_deployment"):
            restore(args)
        self.assertFalse((args.output / "abcd/round5/original").exists())
        job = json.loads((args.output / "abcd/round5/paired_manifest.json").read_text())["jobs"][0]
        self.assertNotIn("--resume", job["command"])
        args.output = self.root / "other"
        write_json(self.registry.parent / "hcp/DATASET_RETIRED.json", {"status": "retired"})
        with patch("scripts.transfer_campaign.verify_deployment"), self.assertRaisesRegex(ValueError, "Retired"):
            restore(args)
        self.assertFalse(args.output.exists())


if __name__ == "__main__":
    unittest.main()
