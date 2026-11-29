"""Build a private HBN source manifest without approving or processing the cohort."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import nibabel as nib
import numpy as np


IMAGE_ROLES = ("raw_t1w", "reference_t1w", "brain_mask", "tissue_segmentation")
REQUIRED_ROLES = IMAGE_ROLES + ("raw_sidecar", "brain_sidecar", "reference_sidecar", "mni6_to_t1w_transform")
TISSUE_LUT = np.array([0, 2, 3, 1], dtype=np.uint8)


def remap_tissue(values):
    values = np.asarray(values)
    if not np.isfinite(values).all() or np.any(values != np.rint(values)):
        raise ValueError("Tissue references must contain finite integer labels")
    if np.any((values < 0) | (values > 3)):
        raise ValueError("Unexpected native HBN tissue labels")
    return TISSUE_LUT[values.astype(np.uint8)]


def source_path(root, relative):
    candidate = (root / relative).resolve()
    if not candidate.is_relative_to(root.resolve()):
        raise ValueError("Source path escapes the dataset root")
    return candidate


def role_name(value):
    if value.endswith("desc-brain_mask.json"):
        return "brain_sidecar"
    if value.endswith("desc-preproc_T1w.json"):
        return "reference_sidecar"
    return value


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def geometry(path):
    image = nib.load(path)
    if len(image.shape) != 3 or not np.isfinite(image.affine).all():
        raise ValueError("Invalid 3D image geometry")
    if abs(np.linalg.det(image.affine[:3, :3])) < 1e-10:
        raise ValueError("Singular image affine")
    orientation = nib.orientations.io_orientation(image.affine)
    canonical = image.affine @ nib.orientations.inv_ornt_aff(orientation, image.shape)
    shape = np.array(image.shape)[np.argsort(orientation[:, 0].astype(int))]
    return {"shape": list(image.shape), "affine": image.affine.tolist(),
            "canonical_shape": shape.tolist(), "canonical_affine": canonical.tolist(),
            "dtype": str(image.get_data_dtype())}


def same_grid(left, right, canonical=False):
    prefix = "canonical_" if canonical else ""
    return left[prefix + "shape"] == right[prefix + "shape"] and bool(
        np.allclose(left[prefix + "affine"], right[prefix + "affine"], atol=1e-3, rtol=0))


def probe_pixels(paths, headers):
    if not same_grid(headers["raw_t1w"], headers["reference_t1w"], canonical=True):
        return {"status": "blocked_by_grid_mismatch"}
    if not all(same_grid(headers[role], headers["reference_t1w"]) for role in IMAGE_ROLES[2:]):
        return {"status": "blocked_by_label_grid_mismatch"}
    raw = nib.as_closest_canonical(nib.load(paths["raw_t1w"])).get_fdata(dtype=np.float32)
    ref_image = nib.load(paths["reference_t1w"])
    ref = nib.as_closest_canonical(ref_image).get_fdata(dtype=np.float32)
    brain = nib.as_closest_canonical(nib.load(paths["brain_mask"])).get_fdata(dtype=np.float32)
    tissue = nib.as_closest_canonical(nib.load(paths["tissue_segmentation"])).get_fdata(dtype=np.float32)
    if not all(np.isfinite(x).all() for x in (raw, ref, brain, tissue)):
        raise ValueError("Nonfinite image or reference values")
    if not set(np.unique(brain)).issubset({0, 1}):
        raise ValueError("Brain reference is not binary")
    mapped = remap_tissue(tissue)
    mask = brain > 0
    if mask.sum() < 100:
        raise ValueError("Empty or implausibly small brain reference")
    if not np.any(tissue > 0):
        raise ValueError("Empty tissue reference")
    a, b = raw[mask][::5], ref[mask][::5]
    correlation = float(np.corrcoef(a, b)[0, 1]) if a.std() and b.std() else None
    return {"status": "measured_only", "raw_reference_brain_correlation": correlation,
            "native_tissue_labels": np.unique(tissue).astype(int).tolist(),
            "mapped_tissue_labels": np.unique(mapped).tolist(),
            "tissue_foreground_inside_brain_fraction": float(mask[tissue > 0].mean()),
            "alignment_approved": False}


def transform_contract(transform_path):
    return {"mni6_to_reference": transform_path, "reference_to_raw": None,
            "reference_to_raw_approved": False,
            "ants_argument_order": ["reference_to_raw", "mni6_to_reference"],
            "point_mapping": "T_reference_to_raw(T_MNI6_to_reference(x_MNI6))",
            "label_interpolation": "NearestNeighbor", "target_grid": "audited_raw_space_96_cubed",
            "identity_requires_alignment_approval": True}


def build_manifest(root, probe_count=0):
    root = Path(root).resolve()
    manifest = root / "manifests"
    inputs = {name: manifest / name for name in (
        "selected_subjects.csv", "raw_selection_audit.json", "download_files.jsonl", "download_receipts.jsonl")}
    input_hashes = {name: sha256(path) for name, path in inputs.items()}
    with inputs["selected_subjects.csv"].open(encoding="utf-8-sig") as stream:
        subjects = list(csv.DictReader(stream))
    audits = json.loads(inputs["raw_selection_audit.json"].read_text())
    if len({row["subject"] for row in subjects}) != len(subjects):
        raise ValueError("Duplicate selected subject")
    if len({row["subject"] for row in audits}) != len(audits):
        raise ValueError("Duplicate source-selection audit")
    audited = {row["subject"]: row for row in audits}
    if set(audited) != {row["subject"] for row in subjects}:
        raise ValueError("Selected cohort and source-selection audit disagree")
    files = {}
    for line in inputs["download_files.jsonl"].read_text().splitlines():
        row = json.loads(line)
        role = role_name(row["role"])
        entry = files.setdefault(row["subject"], {})
        if role in entry:
            raise ValueError("Duplicate file role for a subject")
        entry[role] = row
    if set(files) != set(audited):
        raise ValueError("File inventory and selected cohort disagree")
    receipts = {}
    for line in inputs["download_receipts.jsonl"].read_text().splitlines():
        row = json.loads(line)
        receipts[row["relative_path"]] = row
    ambiguous = [row["subject"] for row in subjects if "omits_run" in audited[row["subject"]]["source_match"]]
    candidates = ambiguous[::max(1, len(ambiguous) // 2)] + [row["subject"] for row in subjects if row["subject"] not in ambiguous]
    probe_subjects = set(candidates[:probe_count])
    entries = []
    for selected in subjects:
        sid = selected["subject"]
        audit, inventory = audited[sid], files[sid]
        issues, paths, checks = [], {}, {}
        if selected["sex"] not in ("F", "M") or int(selected["label"]) != {"F": 0, "M": 1}.get(selected["sex"]):
            issues.append("sex_label_mismatch")
        if selected["raw_key"] != audit["raw"]["key"] or selected["source_match"] != audit["source_match"]:
            issues.append("source_selection_mismatch")
        if Path(inventory.get("raw_t1w", {}).get("relative_path", "")).name != Path(selected["raw_key"]).name:
            issues.append("raw_inventory_selection_mismatch")
        for role in REQUIRED_ROLES:
            item = inventory.get(role)
            if item is None:
                issues.append(f"missing_role:{role}")
                continue
            path = source_path(root, item["relative_path"])
            paths[role] = path
            if not path.is_file():
                issues.append(f"missing_file:{role}")
                continue
            stat = path.stat()
            receipt = receipts.get(item["relative_path"], {})
            valid_receipt = (receipt.get("subject") == sid and role_name(receipt.get("role", "")) == role
                             and receipt.get("size") == stat.st_size == item["size"]
                             and receipt.get("mtime_ns") == stat.st_mtime_ns
                             and len(receipt.get("sha256", "")) == 64)
            checks[role] = {"relative_path": item["relative_path"], "size": stat.st_size,
                            "receipt_sha256": receipt.get("sha256"), "receipt_stat_matches": valid_receipt}
            if not valid_receipt:
                issues.append(f"receipt_mismatch:{role}")
        headers = {}
        for role in IMAGE_ROLES:
            if role in paths and paths[role].is_file():
                try:
                    headers[role] = geometry(paths[role])
                except (ValueError, OSError, nib.filebasedimages.ImageFileError):
                    issues.append(f"invalid_header:{role}")
        sidecars = {}
        for role in ("raw_sidecar", "brain_sidecar", "reference_sidecar"):
            if role not in checks:
                continue
            try:
                sidecars[role] = json.loads(paths[role].read_text())
                checks[role]["current_sha256"] = sha256(paths[role])
                if checks[role]["current_sha256"] != checks[role]["receipt_sha256"]:
                    issues.append(f"sidecar_hash_mismatch:{role}")
            except (ValueError, OSError):
                issues.append(f"invalid_sidecar:{role}")
        if "brain_sidecar" in sidecars:
            metadata = sidecars["brain_sidecar"]
            sources = [Path(name).name for name in metadata.get("RawSources", [])]
            if sorted(sources) != sorted(audit["source_names"]):
                issues.append("derivative_provenance_mismatch")
        if "mni6_to_t1w_transform" in checks:
            with paths["mni6_to_t1w_transform"].open("rb") as stream:
                if stream.read(8) != b"\x89HDF\r\n\x1a\n":
                    issues.append("invalid_transform_header")
        grids = {}
        if len(headers) == len(IMAGE_ROLES):
            grids = {"raw_reference_canonical_match": same_grid(headers["raw_t1w"], headers["reference_t1w"], True),
                     "labels_match_reference": all(same_grid(headers[role], headers["reference_t1w"]) for role in IMAGE_ROLES[2:])}
        unresolved = "omits_run" in audit["source_match"]
        entry = {"subject": sid, "label": int(selected["label"]), "sex": selected["sex"],
                 "age": selected["age"], "site": selected["site"], "family_id": selected.get("family_id") or None,
                 "source_match": audit["source_match"], "source_run_ambiguous": unresolved,
                 "raw_candidates": audit["raw_candidates"], "selected_raw_key": audit["raw"]["key"],
                 "files": checks, "geometry": headers, "grid_checks": grids, "metadata_issues": issues,
                 "alignment_approved": False, "training_allowed": False,
                 "transforms": transform_contract(inventory.get("mni6_to_t1w_transform", {}).get("relative_path"))}
        if sid in probe_subjects and len(headers) == len(IMAGE_ROLES):
            try:
                entry["pixel_probe"] = probe_pixels(paths, headers)
            except (ValueError, OSError):
                entry["pixel_probe"] = {"status": "failed", "alignment_approved": False}
                issues.append("pixel_probe_failed")
        entries.append(entry)
    if input_hashes != {name: sha256(path) for name, path in inputs.items()}:
        raise RuntimeError("Source manifests changed during the audit")
    return {"version": 1, "created_utc": datetime.now(timezone.utc).isoformat(), "training_allowed": False,
            "audit_code_sha256": sha256(Path(__file__)),
            "scope": "Source inventory and header QC; pixel probes are sampled and do not approve alignment",
            "input_manifest_sha256": input_hashes,
            "tissue_label_mapping": {"native": {"background": 0, "GM": 1, "WM": 2, "CSF": 3},
                                     "target": {"background": 0, "CSF": 1, "GM": 2, "WM": 3}, "lookup": TISSUE_LUT.tolist()},
            "summary": {"subjects": len(entries), "ambiguous_sources": len(ambiguous),
                        "subjects_with_metadata_issues": sum(bool(row["metadata_issues"]) for row in entries),
                        "issue_counts": dict(Counter(issue for row in entries for issue in row["metadata_issues"])),
                        "raw_reference_grid_mismatches": sum(not row["grid_checks"].get("raw_reference_canonical_match", False) for row in entries),
                        "label_reference_grid_mismatches": sum(not row["grid_checks"].get("labels_match_reference", False) for row in entries),
                        "pixel_probes": sum("pixel_probe" in row for row in entries),
                        "sex_counts": dict(Counter(row["sex"] for row in entries)),
                        "site_counts": dict(Counter(row["site"] for row in entries))},
            "integrity_boundary": "Image payload hashes come from receipts matched to current size and mtime; full payloads were not rehashed",
            "approval_requirements": ["Resolve or document derivative source ambiguity", "Approve raw/reference anatomical alignment",
                                      "Validate composed transforms and 96-cubed references", "Build and audit subject-level folds"],
            "subjects": entries}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--probe-count", type=int, default=0, choices=range(9))
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(args.source.resolve()):
        raise ValueError("Write the audit outside the source dataset")
    if args.output.exists():
        raise FileExistsError("Preserve previous audits; use a new output path")
    report = build_manifest(args.source, args.probe_count)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        args.output.chmod(0o600)
        json.dump(report, stream, indent=2)
    print(json.dumps({"training_allowed": False, **report["summary"]}))


if __name__ == "__main__":
    main()
