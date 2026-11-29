"""Export, verify, restore or privately upload a UniBrain experiment bundle."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from unibrain_agent.portable_bundle import download_bundle, export_bundle, restore_bundle, upload_bundle, verify_bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    export = sub.add_parser("export")
    export.add_argument("run", type=Path)
    export.add_argument("output", type=Path)
    export.add_argument("--code", type=Path, default=Path(__file__).resolve().parents[1])
    export.add_argument("--checkpoint", choices=("last.pt", "best.pt"))
    export.add_argument("--private-resume", action="store_true")
    export.add_argument("--release", type=Path)
    export.add_argument("--source", type=Path)
    export.add_argument("--commit")
    verify = sub.add_parser("verify")
    verify.add_argument("bundle", type=Path)
    verify.add_argument("--manifest-sha256")
    restore = sub.add_parser("restore")
    restore.add_argument("bundle", type=Path)
    restore.add_argument("destination", type=Path)
    restore.add_argument("--manifest-sha256")
    upload = sub.add_parser("upload")
    upload.add_argument("bundle", type=Path)
    upload.add_argument("--repo", required=True)
    upload.add_argument("--execute", action="store_true")
    download = sub.add_parser("download")
    download.add_argument("output", type=Path)
    download.add_argument("--repo", required=True)
    download.add_argument("--revision", required=True)
    download.add_argument("--manifest-sha256", required=True)
    args = parser.parse_args()
    if args.command == "export":
        result = export_bundle(args.run, args.output, args.code, args.checkpoint, args.private_resume,
                               args.release, args.source, args.commit)
    elif args.command == "verify":
        manifest = verify_bundle(args.bundle, args.manifest_sha256)
        result = {"status": "passed", "kind": manifest["kind"], "files": len(manifest["files"])}
    elif args.command == "restore":
        result = restore_bundle(args.bundle, args.destination, args.manifest_sha256)
    elif args.command == "upload":
        result = upload_bundle(args.bundle, args.repo, args.execute)
    else:
        result = download_bundle(args.repo, args.revision, args.manifest_sha256, args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
