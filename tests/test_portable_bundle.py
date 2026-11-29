import json
import importlib.util
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from unibrain_agent.portable_bundle import (
    checksum, code_provenance, download_bundle, export_bundle, restore_bundle, safe_relative,
    upload_bundle, verify_bundle, write_json,
)


class PortableBundleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.run = self.root / "experiment"
        self.run.mkdir()
        (self.root / "unibrain_agent").mkdir()
        code = self.root / "unibrain_agent" / "replacement_training.py"
        code.write_bytes(b"fixture\n")
        self.identity = {"implementation_hashes": {"replacement_training.py": checksum(code)}}
        self.report = {"status": "budget_exhausted", "history": [{"epoch": 1, "validation": {
            "auc": .75, "accuracy": .7, "cases": [{"subject_id": "private"}],
            "file": "/private/data/file.npy", "classification_loss": float("nan")}}],
            "secret": "private-credential", "source": "/private/user"}
        (self.run / "report.json").write_text(json.dumps(self.report), encoding="utf-8")
        (self.run / "backend.env").write_text("secret", encoding="utf-8")
        self.provenance = {"git_commit": "a" * 40, "repository": "https://github.com/soz223/UniBrain-Agent",
                           "source_pins_sha256": "b" * 64, "python": "3.10.11", "packages": {"torch": "2.5.1+cu121"}}
        mock = patch("unibrain_agent.portable_bundle.code_provenance", return_value=self.provenance)
        mock.start()
        self.addCleanup(mock.stop)

    def export(self, **kwargs):
        folder = self.root / "bundle"
        export_bundle(self.run, folder, self.root, **kwargs)
        return folder

    def refresh_checksums(self, bundle):
        manifest = json.loads((bundle / "bundle.json").read_text())
        for name in manifest["files"]:
            manifest["files"][name] = {"bytes": (bundle / name).stat().st_size, "sha256": checksum(bundle / name)}
        write_json(bundle / "bundle.json", manifest)

    def test_export_omits_subjects_paths_credentials_and_nonfinite_values(self):
        bundle = self.export()
        text = (bundle / "metrics.json").read_text()
        for excluded in ("private", "secret", "cases", "NaN"):
            self.assertNotIn(excluded, text)
        self.assertEqual(json.loads(text)["history"][0]["validation"], {"auc": .75, "accuracy": .7})
        self.assertFalse((bundle / "backend.env").exists())
        verify_bundle(bundle)

    def test_upload_defaults_to_offline_plan(self):
        api = Mock()
        result = upload_bundle(self.export(), "owner/model", api=api)
        self.assertFalse(result["executed"])
        api.create_repo.assert_not_called()

    def test_upload_requires_existing_repository_to_be_private(self):
        api = Mock()
        api.repo_info.return_value.private = False
        with self.assertRaisesRegex(ValueError, "must be private"):
            upload_bundle(self.export(), "owner/model", execute=True, api=api)
        api.upload_folder.assert_not_called()

    def test_upload_uses_content_addressed_subfolder_and_fixed_allowlist(self):
        api = Mock()
        api.repo_info.return_value.private = True
        api.upload_folder.return_value = SimpleNamespace(oid="c" * 40)
        bundle = self.export()
        result = upload_bundle(bundle, "owner/model", execute=True, api=api)
        self.assertEqual(result["revision"], "c" * 40)
        self.assertEqual(api.upload_folder.call_args.kwargs["path_in_repo"], "exports/" + checksum(bundle / "bundle.json"))
        self.assertTrue(api.create_repo.call_args.kwargs["private"])

    def test_tampered_or_extra_files_are_rejected(self):
        bundle = self.export()
        (bundle / "credentials.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "unexpected"):
            verify_bundle(bundle)
        (bundle / "credentials.json").unlink()
        (bundle / "metrics.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "checksum"):
            verify_bundle(bundle)

    def test_pinned_manifest_mismatch_is_rejected(self):
        bundle = self.export()
        with self.assertRaisesRegex(ValueError, "manifest checksum"):
            verify_bundle(bundle, "0" * 64)

    def test_upload_revalidates_sanitized_payload(self):
        bundle = self.export()
        metrics = json.loads((bundle / "metrics.json").read_text())
        metrics["subject_id"] = "private"
        write_json(bundle / "metrics.json", metrics)
        self.refresh_checksums(bundle)
        with self.assertRaisesRegex(ValueError, "unsupported fields"):
            upload_bundle(bundle, "owner/model")

    def test_upload_rejects_nested_manifest_metadata(self):
        bundle = self.export()
        manifest = json.loads((bundle / "bundle.json").read_text())
        manifest["files"]["metrics.json"]["private_path"] = "/private/subject"
        write_json(bundle / "bundle.json", manifest)
        with self.assertRaisesRegex(ValueError, "Invalid bundle file metadata"):
            upload_bundle(bundle, "owner/model")

    def test_rejects_live_or_changing_run(self):
        (self.run / "supervisor.lock").write_text("123")
        with self.assertRaisesRegex(ValueError, "Stop the owning"):
            self.export()
        (self.run / "supervisor.lock").unlink()
        with patch("unibrain_agent.portable_bundle.aggregate_history") as aggregate:
            def mutate(report):
                (self.run / "report.json").write_text("{}")
                return []
            aggregate.side_effect = mutate
            with self.assertRaisesRegex(ValueError, "Run changed"):
                self.export()
        self.assertFalse((self.root / "bundle").exists())

    def test_restore_preserves_bytes_and_never_overwrites(self):
        bundle = self.export()
        target = self.root / "restored"
        restore_bundle(bundle, target, checksum(bundle / "bundle.json"))
        self.assertEqual(checksum(bundle / "metrics.json"), checksum(target / "metrics.json"))
        with self.assertRaisesRegex(ValueError, "new destination"):
            restore_bundle(bundle, target)
        with self.assertRaisesRegex(ValueError, "outside the bundle"):
            restore_bundle(bundle, bundle / "restored")

    def test_rejects_unsafe_portable_paths(self):
        for path in ("../secret", "/etc/passwd", "C:/secret", "run\\secret", "run/../secret", "run//secret", "CON", "run/name."):
            with self.subTest(path=path), self.assertRaises(ValueError):
                safe_relative(path)

    def test_rejects_symlink_payload(self):
        bundle = self.export()
        try:
            (bundle / "link").symlink_to(self.run / "backend.env")
        except OSError:
            self.skipTest("Symlink creation is unavailable")
        with self.assertRaisesRegex(ValueError, "symlinks"):
            verify_bundle(bundle)

    @unittest.skipUnless(importlib.util.find_spec("safetensors"), "Optional safetensors dependency")
    def test_weights_export_has_no_checkpoint_metadata(self):
        import torch
        from safetensors import safe_open
        torch.save({"model": {"layer.weight": torch.ones(2)}, "identity": {**self.identity, "data": "/private"},
                    "optimizer": {"private": "credential"}, "progress": {"steps": 3}}, self.run / "last.pt")
        bundle = self.export(checkpoint="last.pt")
        with safe_open(bundle / "model.safetensors", framework="pt", device="cpu") as weights:
            self.assertEqual(list(weights.keys()), ["layer.weight"])
            self.assertFalse(weights.metadata())
        self.assertNotIn("private", (bundle / "bundle.json").read_text().replace("authorized_private_transfer", ""))
        self.assertFalse(verify_bundle(bundle)["resume_ready"])

    def test_private_resume_snapshot_is_exact_and_never_uploads(self):
        import torch
        trace = self.run / "updates.jsonl"
        trace.write_text('{"step": 1}\n')
        saved = {"history": [], "selection": {"metric": "classification_loss"}, "best_validation": None}
        state = {"checkpoint_kind": "resume", "model": {}, "optimizer": {}, "rng": {}, "identity": self.identity, "coordination": None,
                 "progress": {"steps": 1, "selection_metric": "classification_loss", "best_loss": float("inf")},
                 "report_state": {"version": 1, "steps": 1, "updates": {"bytes": trace.stat().st_size, "sha256": checksum(trace)},
                                  "report": saved, "best_checkpoint_sha256": None}}
        torch.save(state, self.run / "last.pt")
        bundle = self.export(private_resume=True)
        self.assertEqual(checksum(self.run / "last.pt"), checksum(bundle / "run" / "last.pt"))
        self.assertFalse((bundle / "run" / "backend.env").exists())
        with self.assertRaisesRegex(ValueError, "cannot be uploaded"):
            upload_bundle(bundle, "owner/model", execute=True, api=Mock())
        target = self.root / "restored"
        restore_bundle(bundle, target)
        self.assertEqual(checksum(self.run / "updates.jsonl"), checksum(target / "updates.jsonl"))

    def test_private_resume_rejects_checkpoint_trace_mismatch(self):
        import torch
        trace = self.run / "updates.jsonl"
        trace.write_text('{"step": 1}\n')
        state = {"checkpoint_kind": "resume", "model": {}, "optimizer": {}, "rng": {}, "identity": self.identity, "coordination": None,
                 "progress": {"steps": 1}, "report_state": {"version": 1, "steps": 1,
                 "updates": {"bytes": trace.stat().st_size, "sha256": "0" * 64}, "report": {}}}
        torch.save(state, self.run / "last.pt")
        with self.assertRaisesRegex(ValueError, "trace disagree"):
            self.export(private_resume=True)

    @unittest.skipUnless(importlib.util.find_spec("huggingface_hub"), "Optional Hub dependency")
    def test_download_pins_revision_and_verifies_exact_manifest(self):
        bundle = self.export()
        digest = checksum(bundle / "bundle.json")
        def download(**kwargs):
            self.assertEqual(kwargs["revision"], "d" * 40)
            self.assertEqual(kwargs["allow_patterns"], ["exports/" + digest + "/*"])
            shutil.copytree(bundle, Path(kwargs["local_dir"]) / "exports" / digest)
        with patch("huggingface_hub.snapshot_download", side_effect=download):
            output = self.root / "downloaded"
            download_bundle("owner/model", "d" * 40, digest, output)
            verify_bundle(output, digest)
            with self.assertRaisesRegex(ValueError, "Pin a full"):
                download_bundle("owner/model", "main", digest, self.root / "other")

    def test_archive_provenance_verifies_release_instead_of_requiring_git(self):
        code = self.root / "snapshot"
        (code / "catalog").mkdir(parents=True)
        (code / "catalog" / "sources.json").write_text("{}")
        release = self.root / "release.json"
        expected = {"code": {"train.py": "abc"}, "upstream_lf": {"model.py": "def"}, "packages": {"torch": "2.5.1"}}
        write_json(release, expected)
        with patch("scripts.verify_code_release.fingerprint", return_value=expected):
            provenance = code_provenance(code, release, self.root / "source", "c" * 40)
            self.assertEqual(provenance["git_commit"], "c" * 40)
            self.assertEqual(provenance["release_manifest_sha256"], checksum(release))
        with patch("scripts.verify_code_release.fingerprint", return_value={**expected, "code": {}}):
            with self.assertRaisesRegex(ValueError, "Release mismatch"):
                code_provenance(code, release, self.root / "source", "c" * 40)

    @unittest.skipUnless(importlib.util.find_spec("safetensors"), "Optional safetensors dependency")
    def test_weights_export_rejects_different_training_code(self):
        import torch
        torch.save({"model": {"layer.weight": torch.ones(1)}, "identity": self.identity}, self.run / "last.pt")
        (self.root / "unibrain_agent" / "replacement_training.py").write_text("changed")
        with self.assertRaisesRegex(ValueError, "training code differs"):
            self.export(checkpoint="last.pt")


if __name__ == "__main__":
    unittest.main()
