"""Snapshot and relocate all folds of a stopped private training campaign."""

import argparse
import copy
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from unibrain_agent.portable_bundle import checksum, export_bundle, restore_bundle, safe_relative, verify_bundle, write_json
from unibrain_agent.training_supervisor import option


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def within(root, path):
    root, path = Path(root).resolve(), Path(path).resolve()
    if path != root and root not in path.parents:
        raise ValueError("Campaign path leaves the trusted root")
    return path


def inspect_campaign(manifest, root):
    manifest, root = within(root, manifest), Path(root).resolve()
    campaign = read(manifest)
    if "groups" in campaign:
        raise ValueError("Mixed-release variants require per-run bundles; see docs/variant-campaign.md")
    pairs, keys = [], set()
    for relative in campaign["pairs"]:
        path = within(root, manifest.parent / relative)
        pair = read(path)
        key = (pair["dataset"], pair["fold"])
        if (key[0] not in {"hcp", "abcd", "aomic", "abide", "adhd"}
                or type(key[1]) is not int or not 1 <= key[1] <= 5 or key in keys):
            raise ValueError("Invalid or repeated campaign pair")
        keys.add(key)
        if {job["name"] for job in pair["jobs"]} != {"original", "agent"} or len(pair["jobs"]) != 2:
            raise ValueError("A campaign pair requires both arms")
        runs = {}
        for job in pair["jobs"]:
            folder = within(root, job["output"])
            state = "not_started"
            if folder.exists() and any(folder.iterdir()):
                state = "checkpoint_present" if (folder / "last.pt").is_file() else "incomplete"
            if (folder / "supervisor.lock").exists():
                state = "active"
            runs[job["name"]] = {"path": str(folder), "state": state}
        pairs.append({"dataset": key[0], "fold": key[1], "manifest": str(path), "runs": runs})
    patterns = ("campaign.lock", "supervisor.lock", "paired.lock", "controller.lock", ".*.controller.lock")
    locks = {str(path.relative_to(root)) for pattern in patterns for path in root.rglob(pattern)}
    return {"campaign": str(manifest), "root": str(root), "pairs": pairs, "locks": sorted(locks)}


def snapshot(args):
    plan = inspect_campaign(args.manifest, args.root)
    if plan["locks"]:
        raise ValueError("Stop every campaign lane and worker before snapshotting")
    if not re.fullmatch(r"[0-9a-f]{40}", args.commit):
        raise ValueError("Record the full training code commit")
    destination = args.output.resolve()
    root = Path(plan["root"])
    if destination.exists() or destination == root or root in destination.parents:
        raise ValueError("Use a new snapshot destination outside the campaign root")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".unibrain-campaign-snapshot-", dir=destination.parent))
    try:
        campaign_path = Path(plan["campaign"])
        campaign = read(campaign_path)
        release = within(root, campaign_path.parent / campaign["release"])
        verify_deployment(args.code.resolve(), args.source.resolve(), release, sys.executable)
        shutil.copy2(release, staging / "release.json")
        index = {"schema": 1, "kind": "private_campaign", "campaign": campaign,
                 "release_sha256": checksum(release), "code_commit": args.commit, "pairs": []}
        originals = {str(release): checksum(release), str(campaign_path): checksum(campaign_path)}
        for pair in plan["pairs"]:
            relative = f"{pair['dataset']}/round{pair['fold']}"
            target = staging / "pairs" / (relative + ".json")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(pair["manifest"], target)
            originals[pair["manifest"]] = checksum(pair["manifest"])
            item = {"dataset": pair["dataset"], "fold": pair["fold"], "manifest": target.relative_to(staging).as_posix(),
                    "manifest_sha256": checksum(target), "runs": {}}
            for arm, run in pair["runs"].items():
                if run["state"] == "not_started":
                    item["runs"][arm] = None
                    continue
                if run["state"] != "checkpoint_present":
                    raise ValueError("An existing run lacks a complete stopped checkpoint")
                folder = staging / "runs" / relative / arm
                result = export_bundle(run["path"], folder, args.code, private_resume=True,
                                       release=release, source=args.source, commit=args.commit)
                item["runs"][arm] = {"bundle": folder.relative_to(staging).as_posix(),
                                     "manifest_sha256": result["manifest_sha256"]}
                originals[str(Path(run["path"]) / "last.pt")] = checksum(Path(run["path"]) / "last.pt")
                originals[str(Path(run["path"]) / "report.json")] = checksum(Path(run["path"]) / "report.json")
            index["pairs"].append(item)
        if inspect_campaign(args.manifest, args.root)["locks"] or any(checksum(path) != value for path, value in originals.items()):
            raise ValueError("Campaign changed during snapshot")
        write_json(staging / "campaign-bundle.json", index)
        staging.rename(destination)
        return {"kind": "private_campaign", "pairs": len(index["pairs"]),
                "manifest_sha256": checksum(destination / "campaign-bundle.json")}
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def verify_deployment(code, source, release, python):
    subprocess.run([str(python), str(code / "scripts/verify_code_release.py"), str(code), str(source), str(release)], check=True)


def restore(args):
    bundle, destination = args.bundle.resolve(), args.output.resolve()
    if checksum(bundle / "campaign-bundle.json") != args.manifest_sha256:
        raise ValueError("Campaign manifest checksum mismatch")
    index = read(bundle / "campaign-bundle.json")
    if index.get("schema") != 1 or index.get("kind") != "private_campaign":
        raise ValueError("Unsupported campaign bundle")
    if destination.exists() or destination == bundle or bundle in destination.parents:
        raise ValueError("Use a new restore destination outside the bundle")
    if checksum(bundle / "release.json") != index["release_sha256"]:
        raise ValueError("Campaign release changed")
    code, source = args.code.resolve(), args.source.resolve()
    verify_deployment(code, source, bundle / "release.json", args.python)
    registry = read(args.registry)
    mappings = dict(value.split("=", 1) for value in args.gpu_for)
    if len(mappings) != len(args.gpu_for):
        raise ValueError("Repeated dataset GPU mapping")
    if any(not re.fullmatch(r"GPU-[A-Za-z0-9-]+", value) for value in [args.gpu, *mappings.values()]):
        raise ValueError("Specify GPU UUIDs for the destination")
    datasets = {item["dataset"] for item in index["pairs"]}
    if set(mappings) - datasets:
        raise ValueError("GPU mapping names a dataset outside the campaign")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".unibrain-campaign-restore-", dir=destination.parent))
    try:
        shutil.copy2(bundle / "release.json", staging / "release.json")
        pairs, lanes, seen = [], {}, set()
        for item in index["pairs"]:
            dataset, fold = item["dataset"], item["fold"]
            if dataset not in {"hcp", "abcd", "aomic", "abide", "adhd"} or type(fold) is not int or not 1 <= fold <= 5 or (dataset, fold) in seen:
                raise ValueError("Invalid or repeated campaign pair")
            seen.add((dataset, fold))
            relative = f"{dataset}/round{fold}/paired_manifest.json"
            metadata = bundle / safe_relative(item["manifest"])
            if checksum(metadata) != item["manifest_sha256"]:
                raise ValueError("Pair manifest changed")
            pair = copy.deepcopy(read(metadata))
            if pair["dataset"] != dataset or pair["fold"] != fold:
                raise ValueError("Pair identity changed")
            if {job["name"] for job in pair["jobs"]} != {"original", "agent"} or len(pair["jobs"]) != 2:
                raise ValueError("A campaign pair requires both arms")
            record = registry.get(dataset, {})
            if record.get("training_allowed") is not True:
                raise ValueError("Destination dataset is not approved: " + dataset)
            data = (args.registry.resolve().parent / record["path"]).resolve()
            from unibrain_agent.data import check_dataset_status
            check_dataset_status(data)
            if not (data / "unibrain_master.npy").is_file():
                raise ValueError("Destination master array is missing")
            gpu = mappings.get(dataset, args.gpu)
            for job in pair["jobs"]:
                arm = job["name"]
                if arm not in {"original", "agent"}:
                    raise ValueError("Invalid experiment arm")
                command = list(job["command"])
                if (len(command) < 3 or command[1] != "-u" or command[2].replace("\\", "/").rsplit("/", 1)[-1] != "train_replacement.py"
                        or "--prepared-data" not in command or "--method" not in command
                        or command[command.index("--method") + 1] != "original"):
                    raise ValueError("Only prepared full-model commands can be migrated")
                output = destination / dataset / f"round{fold}" / arm
                command[0], command[2] = str(args.python), str(code / "scripts/train_replacement.py")
                for name, value in (("--source", source), ("--data", data), ("--data-cache", destination / "data_cache"), ("--output", output), ("--gpu", 0)):
                    command = option(command, name, value)
                saved = item["runs"][arm]
                if saved is not None:
                    run_bundle = bundle / safe_relative(saved["bundle"])
                    manifest = verify_bundle(run_bundle, saved["manifest_sha256"])
                    if manifest["kind"] != "private_resume":
                        raise ValueError("Campaign continuation requires private resume bundles")
                    experiment = manifest.get("experiment", {})
                    if (experiment.get("dataset") not in (None, dataset) or experiment.get("fold") not in (None, fold)
                            or experiment.get("coordination") not in (None, "none" if arm == "original" else "taskforce")):
                        raise ValueError("Snapshot experiment identity differs from its campaign pair")
                    version = experiment.get("data_version")
                    if version is not None and read(data / "dataset.json").get("version") != version:
                        raise ValueError("Destination dataset version differs from the snapshot")
                    restore_bundle(run_bundle, staging / dataset / f"round{fold}" / arm, saved["manifest_sha256"])
                    command = option(command, "--resume", output / "last.pt")
                elif "--resume" in command:
                    raise ValueError("Missing snapshot for an explicit resume")
                job.update(command=command, cwd=str(code), output=str(output))
                job["environment"].update(CUDA_VISIBLE_DEVICES=gpu, UNIBRAIN_SOURCES=str(source.parent))
            pair["release_manifest"] = str(destination / "release.json")
            (staging / relative).parent.mkdir(parents=True, exist_ok=True)
            write_json(staging / relative, pair)
            pairs.append(relative)
            lanes.setdefault(gpu, []).append("../../" + relative)
        campaign = {**index["campaign"], "source": str(source), "release": "release.json", "pairs": pairs}
        write_json(staging / "campaign.json", campaign)
        commands = []
        for number, (gpu, paths) in enumerate(lanes.items(), 1):
            relative = Path("lanes") / f"lane{number}" / "campaign.json"
            (staging / relative).parent.mkdir(parents=True)
            write_json(staging / relative, {**campaign, "pairs": paths, "release": "../../release.json"})
            commands.append({"gpu": gpu, "command": [str(args.python), str(code / "scripts/run_prepared_campaign.py"), "run", str(destination / relative)]})
        write_json(staging / "migration.json", {"status": "prepared_not_started", "snapshot_sha256": args.manifest_sha256,
                   "lanes": commands, "dataset_content_checked_by_trainer_before_updates": True})
        staging.rename(destination)
        return {"status": "prepared_not_started", "pairs": len(pairs), "lanes": commands}
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("plan", "snapshot"):
        command = sub.add_parser(action)
        command.add_argument("manifest", type=Path)
        command.add_argument("--root", type=Path, required=True)
        if action == "snapshot":
            for name in ("output", "code", "source"):
                command.add_argument("--" + name, type=Path, required=True)
            command.add_argument("--commit", required=True)
    command = sub.add_parser("restore")
    command.add_argument("bundle", type=Path)
    for name in ("output", "registry", "code", "source"):
        command.add_argument("--" + name, type=Path, required=True)
    command.add_argument("--manifest-sha256", required=True)
    command.add_argument("--python", type=Path, default=Path(sys.executable))
    command.add_argument("--gpu", required=True)
    command.add_argument("--gpu-for", action="append", default=[])
    args = parser.parse_args()
    result = inspect_campaign(args.manifest, args.root) if args.action == "plan" else snapshot(args) if args.action == "snapshot" else restore(args)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
