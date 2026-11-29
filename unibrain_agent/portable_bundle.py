"""Checksum-verified model exports and private continuation snapshots."""

import hashlib
import importlib.metadata
import json
import math
import platform
import re
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath


METRICS = frozenset((
    "accuracy", "balanced_accuracy", "macro_f1", "auc", "sensitivity", "specificity",
    "brain_dice", "brain_jaccard", "tissue_dice", "tissue_jaccard", "atlas_dice",
    "atlas_jaccard", "registration_dice", "registration_mi", "registration_cc",
    "reference_loss", "extraction_loss", "registration_loss", "segmentation_loss",
    "classification_loss", "sample_count",
))
PRIVATE_FILES = frozenset((
    "last.pt", "best.pt", "stable.pt", "stable_best.pt", "report.json", "updates.jsonl",
    "health.json", "supervisor.json", "supervisor_events.jsonl", "training_diagnosis.json",
    "supervised_worker.log",
))
MODEL_CARD = (
    "# UniBrain experiment export\n\n"
    "Aggregate metrics and optional model tensors from a recorded experiment.\n"
    "Read bundle.json for the exact code commit and file checksums.\n"
    "This export excludes optimizer, coordinator and RNG state and cannot resume training.\n"
    "Metrics are validation history, not a claim of five-fold test performance.\n"
    "Read experiment.scope, partial_eval and sample counts before interpreting smoke or limited evaluations.\n"
    "Reference masks are not certified manual ground truth by this export.\n"
    "Dataset access and permission to distribute trained weights remain the operator's responsibility.\n"
)
EXPERIMENT_ENUMS = {
    "dataset": {"hcp", "abcd", "aomic", "abide", "adhd", "ixi", "sald", "nki", "ukb", "pnc"},
    "method": {"original"}, "coordination": {"none", "taskforce"},
    "registration_normalization": {"stored", "per_image"},
    "template_normalization": {"none", "minmax"},
    "task": {"sex_classification", "diagnosis"},
}


def validate_experiment(value):
    required = set(EXPERIMENT_ENUMS) | {
        "fold", "paper_original", "data_version", "steps", "target_epochs", "max_steps", "eval_limit",
        "evaluation_limit_recorded", "partial_eval", "bounded_training", "scope", "split_counts",
        "expected_validation_count", "validation_count_source", "reference_labels",
    }
    if not required <= set(value) or set(value) - required - {"model_gradient_clip"}:
        raise ValueError("Unsupported experiment metadata fields")
    clip = value.get("model_gradient_clip")
    if clip is not None and (type(clip) not in (int, float) or not math.isfinite(clip) or clip < 0):
        raise ValueError("Invalid experiment model_gradient_clip")
    for name, options in EXPERIMENT_ENUMS.items():
        if value[name] is not None and value[name] not in options:
            raise ValueError("Unsupported experiment " + name)
    for name in ("fold", "steps", "target_epochs", "max_steps", "eval_limit", "expected_validation_count"):
        item = value[name]
        if item is not None and (type(item) is not int or item < (0 if name == "steps" else 1)):
            raise ValueError("Invalid experiment " + name)
    if value["fold"] is not None and value["fold"] > 5:
        raise ValueError("Invalid experiment fold")
    for name in ("paper_original", "partial_eval", "bounded_training"):
        if value[name] is not None and type(value[name]) is not bool:
            raise ValueError("Invalid experiment " + name)
    if type(value["evaluation_limit_recorded"]) is not bool:
        raise ValueError("Invalid evaluation limit provenance")
    version = value["data_version"]
    if version is not None and not re.fullmatch(r"(?:resample_v[1-9]\d*(?:_\d{8})?|delivery_family_v[1-9]\d*_\d{8}|v[1-9]\d*(?:\.\d+)*)", version):
        raise ValueError("Unsupported dataset version label")
    counts = value["split_counts"]
    if (set(counts) != {"train", "val", "test"}
            or any(count is not None and (type(count) is not int or count < 1) for count in counts.values())):
        raise ValueError("Invalid audited split counts")
    known = value["evaluation_limit_recorded"] and counts["val"] is not None
    expected = min(value["eval_limit"] or counts["val"], counts["val"]) if known else None
    partial = expected < counts["val"] if known else True if value["eval_limit"] else None
    budget = value["max_steps"]
    bounded = budget is not None if value["target_epochs"] is not None else None
    small = budget is not None and counts["train"] is not None and budget < counts["train"]
    scope = "diagnostic" if partial or small else "full_validation_history" if known and value["dataset"] and value["fold"] else "unverified_scope"
    source = "config_and_audited_split" if known else "not_recorded"
    if (value["expected_validation_count"] != expected or value["partial_eval"] is not partial
            or value["bounded_training"] is not bounded or value["scope"] != scope
            or value["validation_count_source"] != source or value["reference_labels"] != "not_verified_as_manual"):
        raise ValueError("Experiment evaluation scope is inconsistent")
    return value


def experiment_contract(report):
    config = report.get("config", {})
    audit = report.get("audit", {})
    cohort = audit.get("cohort", {})
    counts = {}
    for split in ("train", "val", "test"):
        value = cohort.get("split_counts", {}).get(split)
        if value is None:
            value = audit.get("splits", {}).get(split)
        counts[split] = value.get("count") if isinstance(value, dict) else value
    limit = config.get("eval_limit")
    known = "eval_limit" in config and counts["val"] is not None
    expected = min(limit or counts["val"], counts["val"]) if known else None
    partial = expected < counts["val"] if known else True if limit else None
    budget = config.get("max_steps")
    small = budget is not None and counts["train"] is not None and budget < counts["train"]
    dataset = config.get("dataset", cohort.get("dataset"))
    task = report.get("reference_semantics", {}).get("task", cohort.get("task"))
    if task is None and dataset in {"abide", "adhd"}:
        task = "diagnosis"
    result = {
        "dataset": dataset, "fold": config.get("fold", cohort.get("fold")),
        "method": config.get("method", report.get("method")), "paper_original": config.get("paper_original"),
        "coordination": config.get("coordination"),
        "registration_normalization": config.get("registration_normalization", report.get("registration_normalization")),
        "template_normalization": config.get("template_normalization"), "task": task,
        "data_version": cohort.get("prepared_version"), "steps": report.get("steps"),
        "target_epochs": config.get("epochs"), "max_steps": budget, "eval_limit": limit,
        "evaluation_limit_recorded": "eval_limit" in config, "partial_eval": partial,
        "bounded_training": budget is not None if config.get("epochs") is not None else None,
        "scope": "diagnostic" if partial or small else "full_validation_history" if known and dataset and config.get("fold", cohort.get("fold")) else "unverified_scope",
        "split_counts": counts, "expected_validation_count": expected,
        "validation_count_source": "config_and_audited_split" if known else "not_recorded",
        "reference_labels": "not_verified_as_manual",
    }
    if "model_gradient_clip" in config:
        result["model_gradient_clip"] = config["model_gradient_clip"]
    return validate_experiment(result)


def checksum(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 ** 2), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def safe_relative(value):
    path = PurePosixPath(value)
    if (not value or path.is_absolute() or path.as_posix() != value or "\\" in value
            or any(part in (".", "..") or re.search(r'[\x00-\x1f<>:"|?*]', part) or part.endswith((" ", "."))
                   or re.fullmatch(r"(?i)(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\..*)?", part)
                   for part in path.parts)):
        raise ValueError("Unsafe bundle path")
    return path


def regular_files(root):
    if Path(root).is_symlink():
        raise ValueError("Bundle root cannot be a symlink")
    result = {}
    for path in sorted(Path(root).rglob("*")):
        if path.is_symlink():
            raise ValueError("Bundle files cannot be symlinks")
        if path.is_file():
            name = path.relative_to(root).as_posix()
            safe_relative(name)
            result[name] = path
    if len({name.casefold() for name in result}) != len(result):
        raise ValueError("Bundle contains case-colliding paths")
    return result


def stable_run(run):
    run = Path(run).resolve()
    if (run / "supervisor.lock").exists():
        raise ValueError("Stop the owning trainer before taking a snapshot")
    report = json.loads((run / "report.json").read_text(encoding="utf-8"))
    if report.get("status") not in ("complete", "budget_exhausted", "failed", "stopped"):
        raise ValueError("A stable stopped run is required")
    return report


def code_provenance(code, release=None, source=None, commit=None):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(code), *args], text=True).strip()
    release_info = {}
    if release is not None:
        from scripts.verify_code_release import fingerprint, verify
        if source is None or not re.fullmatch(r"[0-9a-f]{40}", commit or ""):
            raise ValueError("Release snapshots require the pinned source and full code commit")
        verify(fingerprint(Path(code), Path(source)), json.loads(Path(release).read_text(encoding="utf-8")))
        release_info["release_manifest_sha256"] = checksum(release)
    else:
        if source is not None or commit is not None:
            raise ValueError("Source and commit overrides require a verified release manifest")
        if git("status", "--porcelain", "--untracked-files=no"):
            raise ValueError("Commit tracked code changes before exporting")
        commit = git("rev-parse", "HEAD")
    packages = {}
    for name in ("torch", "torch-geometric", "numpy", "scipy", "scikit-learn", "safetensors", "huggingface-hub"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return {"git_commit": commit, "repository": "https://github.com/soz223/UniBrain-Agent",
            "source_pins_sha256": checksum(Path(code) / "catalog" / "sources.json"),
            "python": platform.python_version(), "packages": packages, **release_info}


def aggregate_history(report):
    rows = []
    for row in report.get("history", []):
        item = {"epoch": row["epoch"]}
        if type(item["epoch"]) is not int:
            raise ValueError("Invalid history epoch")
        for split in ("validation", "training_probe"):
            item[split] = {name: value for name, value in row.get(split, {}).items()
                           if name in METRICS and type(value) in (int, float) and math.isfinite(value)}
        for name in ("validation_sample_count", "validation_full_split_count"):
            if name in row:
                if type(row[name]) is not int or row[name] < 1:
                    raise ValueError("Invalid recorded validation sample count")
                item[name] = row[name]
        rows.append(item)
    return rows


def verify_checkpoint_code(state, code):
    identity = state.get("identity", {})
    expected = dict(identity.get("implementation_hashes", {}))
    if not expected:
        raise ValueError("Checkpoint lacks its training code identity")
    if identity.get("paper_implementation"):
        expected["paper_original.py"] = identity["paper_implementation"]
    for name, digest in expected.items():
        if not re.fullmatch(r"[A-Za-z0-9_]+\.py", name):
            raise ValueError("Invalid checkpoint code identity")
        path = Path(code) / "unibrain_agent" / name
        if hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != digest:
            raise ValueError("Checkpoint training code differs: " + name)


def verify_checkpoint_experiment(state, experiment):
    identity = state["identity"]
    defaults = {"paper_original": False, "registration_normalization": "stored"}
    for name in ("dataset", "fold", "method", "coordination", "paper_original", "registration_normalization", "template_normalization"):
        recorded = experiment[name]
        if recorded is not None and identity.get(name, defaults.get(name)) != recorded:
            raise ValueError("Checkpoint and report experiment differ: " + name)
    clip = identity.get("model_gradient_clip")
    if (clip is not None and (type(clip) not in (int, float) or not math.isfinite(clip) or clip < 0)
            or clip != experiment.get("model_gradient_clip")):
        raise ValueError("Checkpoint and report experiment differ: model_gradient_clip")


def export_weights(checkpoint, destination, code, experiment):
    import torch
    from safetensors.torch import save_file
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    verify_checkpoint_code(state, code)
    verify_checkpoint_experiment(state, experiment)
    weights = state.get("model")
    if not isinstance(weights, dict) or not weights:
        raise ValueError("Expected a UniBrain model state dictionary")
    clean = {}
    for name, value in weights.items():
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]*", name) or not isinstance(value, torch.Tensor):
            raise ValueError("Unexpected model state entry")
        if not torch.isfinite(value).all():
            raise ValueError("Nonfinite model weights")
        clean[name] = value.detach().cpu().contiguous().clone()
    save_file(clean, str(destination))
    progress = state.get("progress", {})
    return {"source_checkpoint_sha256": checksum(checkpoint), "parameter_tensors": len(clean),
            **{name: progress[key] for name, key in (("epoch", "epoch"), ("step", "steps"))
               if type(progress.get(key)) is int}}


def verify_resume_snapshot(folder, code, experiment):
    import torch
    from .replacement_training import committed_update_trace, validate_report_selection
    state = torch.load(Path(folder) / "last.pt", map_location="cpu", weights_only=True, mmap=True)
    verify_checkpoint_code(state, code)
    verify_checkpoint_experiment(state, experiment)
    if state.get("checkpoint_kind") != "resume" or not all(name in state for name in ("model", "optimizer", "rng", "identity", "coordination")):
        raise ValueError("A complete resume checkpoint is required")
    progress, snapshot = state["progress"], state["report_state"]
    if snapshot.get("version") != 1 or snapshot.get("steps") != progress["steps"]:
        raise ValueError("Invalid checkpoint-bound report")
    gradient = snapshot["report"].get("gradient_verification", {})
    if gradient.get("enabled") and gradient.get("verified_steps") != progress["steps"]:
        raise ValueError("Checkpoint gradient verification count differs from its updates")
    trace = committed_update_trace(Path(folder) / "updates.jsonl", progress["steps"], snapshot["updates"]["bytes"])
    if trace != snapshot["updates"]:
        raise ValueError("Checkpoint and update trace disagree")
    validate_report_selection(snapshot["report"], progress)
    best = snapshot.get("best_checkpoint_sha256")
    if best and checksum(Path(folder) / "best.pt") != best:
        raise ValueError("Selected checkpoint changed")


def export_bundle(run, output, code, checkpoint=None, private_resume=False, release=None, source=None, commit=None):
    run, output = Path(run).resolve(), Path(output).resolve()
    report = stable_run(run)
    provenance = code_provenance(code, release, source, commit)
    if output.exists() or run == output or run in output.parents:
        raise ValueError("Use a new bundle directory outside the run")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".unibrain-export-", dir=output.parent))
    try:
        before = {name: (path.stat().st_size, path.stat().st_mtime_ns) for name, path in regular_files(run).items()}
        manifest = {"schema": 2, "kind": "private_resume" if private_resume else "model_export",
                    "created_at": datetime.now(timezone.utc).isoformat(), "code": provenance,
                    "resume_ready": private_resume, "contains_subject_data": private_resume,
                    "distribution": "authorized_private_transfer"}
        manifest["experiment"] = experiment_contract(report)
        if private_resume:
            if checkpoint is not None:
                raise ValueError("Private snapshots include last.pt automatically")
            for name in ("last.pt", "report.json", "updates.jsonl"):
                if name not in before:
                    raise ValueError("Missing continuation file: " + name)
            for name, path in regular_files(run).items():
                parts = PurePosixPath(name).parts
                allowed = path.name in PRIVATE_FILES or re.fullmatch(r"recovery_\d+\.pt", path.name)
                if allowed and (len(parts) == 1 or parts[0] == "resume_archive"):
                    target = staging / "run" / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(path, target)
            verify_resume_snapshot(staging / "run", code, manifest["experiment"])
        else:
            write_json(staging / "metrics.json", {"scope": "aggregate_training_history", "history": aggregate_history(report)})
            if checkpoint is not None:
                if checkpoint not in ("last.pt", "best.pt"):
                    raise ValueError("Choose last.pt or best.pt")
                manifest["weights"] = export_weights(run / checkpoint, staging / "model.safetensors", code, manifest["experiment"])
                manifest["weights"]["source_name"] = checkpoint
            (staging / "README.md").write_text(MODEL_CARD, encoding="utf-8")
        after = {name: (path.stat().st_size, path.stat().st_mtime_ns) for name, path in regular_files(run).items()}
        if before != after or (run / "supervisor.lock").exists():
            raise ValueError("Run changed during export; stop its owner and retry")
        manifest["files"] = {name: {"bytes": path.stat().st_size, "sha256": checksum(path)}
                             for name, path in regular_files(staging).items()}
        write_json(staging / "bundle.json", manifest)
        verify_bundle(staging)
        staging.rename(output)
        return {"files": len(manifest["files"]), "kind": manifest["kind"], "manifest_sha256": checksum(output / "bundle.json")}
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def verify_bundle(root, manifest_sha256=None):
    root = Path(root)
    files = regular_files(root)
    if manifest_sha256 and checksum(root / "bundle.json") != manifest_sha256:
        raise ValueError("Bundle manifest checksum mismatch")
    manifest = json.loads((root / "bundle.json").read_text(encoding="utf-8"))
    if manifest.get("schema") not in (1, 2) or manifest.get("kind") not in ("model_export", "private_resume"):
        raise ValueError("Unsupported bundle schema")
    expected = manifest.get("files", {})
    for name in expected:
        safe_relative(name)
        if manifest["kind"] == "private_resume" and not name.startswith("run/"):
            raise ValueError("Private snapshot files must remain inside run/")
    if set(files) != set(expected) | {"bundle.json"}:
        raise ValueError("Missing or unexpected bundle files")
    for name, info in expected.items():
        if (set(info) != {"bytes", "sha256"} or type(info["bytes"]) is not int or info["bytes"] < 0
                or not re.fullmatch(r"[0-9a-f]{64}", info["sha256"])):
            raise ValueError("Invalid bundle file metadata")
        if files[name].stat().st_size != info["bytes"] or checksum(files[name]) != info["sha256"]:
            raise ValueError("Bundle checksum mismatch: " + name)
    return manifest


def verify_model_export(bundle, manifest):
    allowed = {"README.md", "metrics.json", "model.safetensors"}
    if (manifest.get("schema") != 2 or not set(manifest["files"]) <= allowed
            or manifest.get("resume_ready") or manifest.get("contains_subject_data")):
        raise ValueError("Only sanitized model exports can be uploaded")
    if set(manifest) - {"schema", "kind", "created_at", "code", "resume_ready", "contains_subject_data", "distribution", "files", "weights", "experiment"}:
        raise ValueError("Unsupported export metadata")
    validate_experiment(manifest["experiment"])
    datetime.fromisoformat(manifest["created_at"])
    code = manifest["code"]
    code_fields = {"git_commit", "repository", "source_pins_sha256", "python", "packages"}
    if (set(code) - {"release_manifest_sha256"} != code_fields
            or code["repository"] != "https://github.com/soz223/UniBrain-Agent"
            or not re.fullmatch(r"[0-9a-f]{40}", code["git_commit"])
            or not re.fullmatch(r"[0-9a-f]{64}", code["source_pins_sha256"])
            or not re.fullmatch(r"\d+\.\d+\.\d+", code["python"])
            or manifest["distribution"] != "authorized_private_transfer"):
        raise ValueError("Unsupported code provenance")
    if "release_manifest_sha256" in code and not re.fullmatch(r"[0-9a-f]{64}", code["release_manifest_sha256"]):
        raise ValueError("Invalid release checksum")
    package_names = {"torch", "torch-geometric", "numpy", "scipy", "scikit-learn", "safetensors", "huggingface-hub"}
    if not set(code["packages"]) <= package_names or any(not re.fullmatch(r"[0-9][A-Za-z0-9.+_-]*", version) for version in code["packages"].values()):
        raise ValueError("Unsupported package provenance")
    if "weights" in manifest:
        weights = manifest["weights"]
        if (set(weights) - {"source_checkpoint_sha256", "parameter_tensors", "epoch", "step", "source_name"}
                or not re.fullmatch(r"[0-9a-f]{64}", weights["source_checkpoint_sha256"])
                or weights["source_name"] not in ("last.pt", "best.pt")
                or any(type(weights[key]) is not int for key in ("parameter_tensors", "epoch", "step") if key in weights)):
            raise ValueError("Unsupported weights provenance")
    bundle = Path(bundle)
    if (bundle / "README.md").read_text(encoding="utf-8") != MODEL_CARD:
        raise ValueError("Model card differs from the generated export")
    metrics = json.loads((bundle / "metrics.json").read_text(encoding="utf-8"))
    if metrics != {"scope": "aggregate_training_history", "history": aggregate_history(metrics)}:
        raise ValueError("Metrics contain unsupported fields")
    if (bundle / "model.safetensors").is_file():
        from safetensors import safe_open
        with safe_open(bundle / "model.safetensors", framework="pt", device="cpu") as weights:
            if weights.metadata() or any(not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]*", key) for key in weights.keys()):
                raise ValueError("Weights contain unsupported metadata")


def copy_verified_bundle(bundle, destination, manifest, digest):
    destination.mkdir(parents=True)
    for name in [*manifest["files"], "bundle.json"]:
        path = destination / name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(Path(bundle) / name, path)
    verify_bundle(destination, digest)


def restore_bundle(bundle, destination, manifest_sha256=None):
    digest = manifest_sha256 or checksum(Path(bundle) / "bundle.json")
    manifest = verify_bundle(bundle, digest)
    destination = Path(destination).resolve()
    if destination.exists():
        raise ValueError("Restore requires a new destination")
    if Path(bundle).resolve() in destination.parents:
        raise ValueError("Restore destination must be outside the bundle")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".unibrain-restore-", dir=destination.parent))
    try:
        copy_verified_bundle(bundle, staging / "bundle", manifest, digest)
        source = staging / "bundle" / "run" if manifest["kind"] == "private_resume" else staging / "bundle"
        source.rename(destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return {"kind": manifest["kind"], "resume_requires": "matching code, authorized data and trainer preflight"}


def upload_bundle(bundle, repo_id, execute=False, api=None):
    digest = checksum(Path(bundle) / "bundle.json")
    manifest = verify_bundle(bundle, digest)
    if manifest["kind"] != "model_export":
        raise ValueError("Private continuation snapshots cannot be uploaded by this tool")
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo_id):
        raise ValueError("Expected an owner/repository ID")
    verify_model_export(bundle, manifest)
    plan = {"repo_id": repo_id, "private": True, "files": sorted(manifest["files"]) + ["bundle.json"], "executed": False}
    if not execute:
        return plan
    if api is None:
        from huggingface_hub import HfApi
        api = HfApi()
    with tempfile.TemporaryDirectory(prefix="unibrain-hf-upload-") as temporary:
        snapshot = Path(temporary) / "bundle"
        copy_verified_bundle(bundle, snapshot, manifest, digest)
        verify_model_export(snapshot, manifest)
        api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
        info = api.repo_info(repo_id=repo_id, repo_type="model")
        if not info.private:
            raise ValueError("Existing Hugging Face repository must be private")
        result = api.upload_folder(repo_id=repo_id, repo_type="model", folder_path=str(snapshot),
                                   path_in_repo="exports/" + digest,
                                   allow_patterns=plan["files"], commit_message="Add verified UniBrain model export")
    return {**plan, "executed": True, "revision": result.oid}


def download_bundle(repo_id, revision, manifest_sha256, output):
    from huggingface_hub import snapshot_download
    if not re.fullmatch(r"[0-9a-f]{40}", revision) or not re.fullmatch(r"[0-9a-f]{64}", manifest_sha256):
        raise ValueError("Pin a full Hub commit and manifest checksum")
    output = Path(output).absolute()
    if output.exists():
        raise ValueError("Download requires a new destination")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".unibrain-download-", dir=output.parent) as temporary:
        snapshot_download(repo_id=repo_id, repo_type="model", revision=revision, local_dir=temporary,
                          allow_patterns=["exports/" + manifest_sha256 + "/*"])
        bundle = Path(temporary) / "exports" / manifest_sha256
        manifest = verify_bundle(bundle, manifest_sha256)
        if manifest["kind"] != "model_export":
            raise ValueError("Only model exports are downloaded by this tool")
        verify_model_export(bundle, manifest)
        bundle.rename(output)
    return {"revision": revision, "manifest_sha256": manifest_sha256, "status": "verified"}
