import json
import importlib.util
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from unibrain_agent.portable_bundle import (
    checksum, code_provenance, download_bundle, experiment_contract, export_bundle, restore_bundle, safe_relative,
    upload_bundle, validate_experiment, verify_bundle, verify_checkpoint_experiment, write_json,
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

    def configured_report(self, limit=None):
        return {**self.report, "steps": 2, "config": {
            "dataset": "hcp", "fold": 1, "method": "original", "paper_original": True,
            "coordination": "taskforce", "registration_normalization": "per_image",
            "template_normalization": "minmax", "eval_limit": limit, "epochs": 1000, "max_steps": None},
            "reference_semantics": {"task": "sex_classification"},
            "audit": {"cohort": {"prepared_version": "resample_v2_20261123",
                      "split_counts": {"train": 646, "val": 223, "test": 244}}}}

    def test_experiment_contract_marks_limited_smoke_evaluation(self):
        report = self.configured_report(limit=2)
        report["config"]["max_steps"] = 2
        value = experiment_contract(report)
        self.assertEqual(value["scope"], "diagnostic")
        self.assertTrue(value["partial_eval"])
        self.assertTrue(value["bounded_training"])
        self.assertEqual(value["expected_validation_count"], 2)
        self.assertEqual(value["split_counts"]["val"], 223)
        self.assertEqual(value["validation_count_source"], "config_and_audited_split")
        self.assertEqual(value["reference_labels"], "not_verified_as_manual")
        with self.assertRaisesRegex(ValueError, "scope is inconsistent"):
            validate_experiment({**value, "partial_eval": False, "scope": "full_validation_history"})

    def test_full_validation_and_missing_metadata_remain_distinct(self):
        value = experiment_contract(self.configured_report())
        self.assertEqual(value["scope"], "full_validation_history")
        self.assertFalse(value["partial_eval"])
        self.assertEqual(value["expected_validation_count"], 223)
        unknown = experiment_contract(self.report)
        self.assertEqual(unknown["scope"], "unverified_scope")
        self.assertIsNone(unknown["partial_eval"])
        self.assertIsNone(unknown["expected_validation_count"])

    def test_explicit_gradient_clip_is_preserved_without_legacy_inference(self):
        report = self.configured_report()
        self.assertNotIn("model_gradient_clip", experiment_contract(report))
        for clip in (None, 0, 0.5, 1.0):
            with self.subTest(clip=clip):
                report["config"]["model_gradient_clip"] = clip
                self.assertEqual(experiment_contract(report)["model_gradient_clip"], clip)

    def test_gradient_clip_rejects_invalid_or_private_values(self):
        report = self.configured_report()
        for clip in (True, False, -1, float("inf"), float("nan"), "1", "/private/subject", {}):
            with self.subTest(clip=clip), self.assertRaisesRegex(ValueError, "model_gradient_clip"):
                report["config"]["model_gradient_clip"] = clip
                experiment_contract(report)

    def test_checkpoint_clipping_requires_matching_explicit_provenance(self):
        experiment = experiment_contract(self.configured_report())
        identity = {name: experiment[name] for name in (
            "dataset", "fold", "method", "coordination", "paper_original",
            "registration_normalization", "template_normalization")}
        verify_checkpoint_experiment({"identity": identity}, experiment)
        verify_checkpoint_experiment({"identity": {**identity, "model_gradient_clip": 0}},
                                     {**experiment, "model_gradient_clip": 0.0})
        for recorded, saved in ((0, 1), (None, 0), (0, None), (0, False), (1, float("nan"))):
            with self.subTest(recorded=recorded, saved=saved):
                configured = {**experiment, "model_gradient_clip": recorded}
                checkpoint = {"identity": {**identity, "model_gradient_clip": saved}}
                with self.assertRaisesRegex(ValueError, "model_gradient_clip"):
                    verify_checkpoint_experiment(checkpoint, configured)

    def test_export_manifest_retains_disabled_gradient_clip(self):
        report = self.configured_report()
        report["config"]["model_gradient_clip"] = 0.0
        (self.run / "report.json").write_text(json.dumps(report), encoding="utf-8")
        bundle = self.export()
        self.assertEqual(verify_bundle(bundle)["experiment"]["model_gradient_clip"], 0.0)
        self.assertFalse(upload_bundle(bundle, "owner/model")["executed"])
        manifest = json.loads((bundle / "bundle.json").read_text())
        del manifest["experiment"]["model_gradient_clip"]
        write_json(bundle / "bundle.json", manifest)
        self.assertNotIn("model_gradient_clip", verify_bundle(bundle)["experiment"])
        self.assertFalse(upload_bundle(bundle, "owner/model")["executed"])

    @unittest.skipUnless(importlib.util.find_spec("safetensors"), "Optional safetensors dependency")
    def test_weights_export_preserves_checkpoint_clipping_contract(self):
        import torch
        report = self.configured_report()
        report["config"]["model_gradient_clip"] = 0.0
        identity = {name: report["config"][name] for name in (
            "dataset", "fold", "method", "coordination", "paper_original",
            "registration_normalization", "template_normalization", "model_gradient_clip")}
        torch.save({"model": {"layer.weight": torch.ones(2)}, "identity": {**self.identity, **identity}},
                   self.run / "last.pt")
        report["config"]["model_gradient_clip"] = 1.0
        (self.run / "report.json").write_text(json.dumps(report), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "model_gradient_clip"):
            self.export(checkpoint="last.pt")
        self.assertFalse((self.root / "bundle").exists())
        report["config"]["model_gradient_clip"] = 0.0
        (self.run / "report.json").write_text(json.dumps(report), encoding="utf-8")
        bundle = self.export(checkpoint="last.pt")
        self.assertEqual(verify_bundle(bundle)["experiment"]["model_gradient_clip"], 0.0)

    def test_legacy_integer_and_prepared_dict_counts_are_supported(self):
        report = self.configured_report()
        report["audit"]["splits"] = {"train": 646, "val": 223, "test": 244}
        self.assertEqual(experiment_contract(report)["split_counts"]["val"], 223)
        del report["audit"]["cohort"]["split_counts"]
        self.assertEqual(experiment_contract(report)["split_counts"]["val"], 223)
        report["audit"]["splits"] = {name: {"count": count} for name, count in report["audit"]["splits"].items()}
        self.assertEqual(experiment_contract(report)["split_counts"]["val"], 223)

    def test_experiment_rejects_paths_identifiers_and_unbounded_metadata(self):
        value = experiment_contract(self.configured_report())
        for change in ({"data_version": "/private/hcp/subject"}, {"dataset": "private-subject"},
                       {"fold": True}, {"eval_limit": 0}, {"subject_id": "private"}, {"method": "arbitrary/path"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_experiment({**value, **change})

    def test_observed_validation_counts_are_only_retained_when_recorded(self):
        report = self.configured_report(limit=2)
        report["history"][0].update(validation_sample_count=2, validation_full_split_count=223)
        (self.run / "report.json").write_text(json.dumps(report))
        bundle = self.export()
        manifest = verify_bundle(bundle)
        self.assertEqual(manifest["experiment"]["eval_limit"], 2)
        metrics = json.loads((bundle / "metrics.json").read_text())
        self.assertEqual(metrics["history"][0]["validation_sample_count"], 2)
        self.assertNotIn("sample_count", metrics["history"][0]["validation"])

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

    def test_upload_uses_verified_snapshot_when_source_changes_during_network_call(self):
        bundle = self.export()
        original = (bundle / "metrics.json").read_bytes()
        api = Mock()
        api.repo_info.return_value.private = True
        api.create_repo.side_effect = lambda **kwargs: (bundle / "metrics.json").write_text('{"secret":"private"}')
        def upload(**kwargs):
            self.assertEqual((Path(kwargs["folder_path"]) / "metrics.json").read_bytes(), original)
            return SimpleNamespace(oid="c" * 40)
        api.upload_folder.side_effect = upload
        upload_bundle(bundle, "owner/model", execute=True, api=api)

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

    def test_restore_failure_publishes_no_partial_destination(self):
        bundle = self.export()
        target = self.root / "restored"
        copy = shutil.copy2
        def fail(source, destination):
            copy(source, destination)
            raise OSError("Interrupted copy")
        with patch("unibrain_agent.portable_bundle.shutil.copy2", side_effect=fail):
            with self.assertRaisesRegex(OSError, "Interrupted"):
                restore_bundle(bundle, target)
        self.assertFalse(target.exists())
        self.assertFalse(list(self.root.glob(".unibrain-restore-*")))
        verify_bundle(bundle)

    def test_rejects_unsafe_portable_paths(self):
        for path in ("../secret", "/etc/passwd", "C:/secret", "run\\secret", "run/../secret", "run//secret", "CON", "run/name.", "run/a?b", "run/a\nb"):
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

    @unittest.skipUnless(importlib.util.find_spec("huggingface_hub"), "Optional Hub dependency")
    def test_interrupted_download_never_looks_complete_and_can_be_retried(self):
        bundle = self.export()
        digest = checksum(bundle / "bundle.json")
        output = self.root / "downloaded"
        def interrupted(**kwargs):
            (Path(kwargs["local_dir"]) / "partial").write_text("partial")
            raise OSError("Network interruption")
        with patch("huggingface_hub.snapshot_download", side_effect=interrupted):
            with self.assertRaisesRegex(OSError, "Network interruption"):
                download_bundle("owner/model", "d" * 40, digest, output)
        self.assertFalse(output.exists())
        self.assertFalse(list(self.root.glob(".unibrain-download-*")))
        with patch("huggingface_hub.snapshot_download", side_effect=lambda **kwargs:
                   shutil.copytree(bundle, Path(kwargs["local_dir"]) / "exports" / digest)):
            download_bundle("owner/model", "d" * 40, digest, output)
        verify_bundle(output, digest)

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

    @unittest.skipUnless(importlib.util.find_spec("safetensors"), "Optional safetensors dependency")
    def test_weights_export_rejects_mislabeled_experiment(self):
        import torch
        report = self.configured_report()
        identity = {**self.identity, **{name: report["config"][name] for name in (
            "dataset", "fold", "method", "coordination", "paper_original", "registration_normalization", "template_normalization")}}
        identity["fold"] = 2
        torch.save({"model": {"layer.weight": torch.ones(1)}, "identity": identity}, self.run / "last.pt")
        (self.run / "report.json").write_text(json.dumps(report))
        with self.assertRaisesRegex(ValueError, "experiment differ: fold"):
            self.export(checkpoint="last.pt")


if __name__ == "__main__":
    unittest.main()
