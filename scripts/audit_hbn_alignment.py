"""Measure HBN alignment on CPU; keep all subjects unapproved for training."""

import argparse
import hashlib
import json
import math
import os
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

if __name__ == "__main__":
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"):
        os.environ[variable] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import nibabel as nib
import numpy as np
from scipy.ndimage import affine_transform

try:
    from .audit_hbn_sources import IMAGE_ROLES, remap_tissue, source_path
except ImportError:
    from audit_hbn_sources import IMAGE_ROLES, remap_tissue, source_path


def grid_matches(left, right):
    return left.shape == right.shape and np.allclose(left.affine, right.affine, atol=1e-3, rtol=0)


def sample_to_grid(values, source, target, order):
    mapping = np.linalg.inv(source.affine) @ target.affine
    return affine_transform(values, mapping[:3, :3], mapping[:3, 3], output_shape=target.shape,
                            order=order, mode="constant", cval=0, prefilter=False)


def measure_alignment(paths, cc_review_threshold=.8):
    images = {role: nib.as_closest_canonical(nib.load(paths[role])) for role in IMAGE_ROLES}
    raw_image, reference = images["raw_t1w"], images["reference_t1w"]
    if not all(grid_matches(images[role], reference) for role in ("brain_mask", "tissue_segmentation")):
        raise ValueError("Brain and tissue reference grids do not match the reference image")
    raw = raw_image.get_fdata(dtype=np.float32)
    ref = reference.get_fdata(dtype=np.float32)
    brain = images["brain_mask"].get_fdata(dtype=np.float32)
    tissue = images["tissue_segmentation"].get_fdata(dtype=np.float32)
    if not all(np.isfinite(value).all() for value in (raw, ref, brain, tissue)):
        raise ValueError("Nonfinite source values")
    if not set(np.unique(brain)).issubset({0, 1}):
        raise ValueError("Brain mask is not binary")
    mapped = remap_tissue(tissue)
    brain = brain.astype(np.uint8)
    foreground = mapped > 0
    if brain.sum() < 100 or not foreground.any():
        raise ValueError("Empty brain or tissue reference")
    same = bool(grid_matches(raw_image, reference))
    raw_voxel_ml = abs(np.linalg.det(raw_image.affine[:3, :3])) / 1000
    ref_voxel_ml = abs(np.linalg.det(reference.affine[:3, :3])) / 1000
    ref_volume = float(brain.sum() * ref_voxel_ml)
    if same:
        raw_brain, ref_in_raw, coverage = brain, ref, 1.0
    else:
        raw_brain = sample_to_grid(brain, reference, raw_image, order=0)
        ref_in_raw = sample_to_grid(ref, reference, raw_image, order=1)
        raw_field = sample_to_grid(np.ones(raw_image.shape, dtype=np.uint8), raw_image, reference, order=0)
        coverage = float(raw_field[brain > 0].mean())
    mask = raw_brain > 0
    a, b = raw[mask][::5], ref_in_raw[mask][::5]
    correlation = float(np.corrcoef(a, b)[0, 1]) if a.size > 20 and a.std() and b.std() else None
    if correlation is not None and not math.isfinite(correlation):
        correlation = None
    volume_ratio = float(mask.sum() * raw_voxel_ml / ref_volume)
    issues = []
    if not same:
        issues.append("raw_reference_grid_mismatch")
    if correlation is None or correlation < cc_review_threshold:
        issues.append("low_brain_region_correlation")
    if coverage < .99 or not .98 <= volume_ratio <= 1.02:
        issues.append("brain_mask_coverage_or_volume_change")
    return {"status": "review" if issues else "measured", "review_reasons": issues,
            "raw_reference_grid_match": same, "raw_reference_brain_cc": correlation,
            "correlation_stride": 5, "correlation_voxels": int(a.size),
            "reference_brain_volume_ml": ref_volume,
            "brain_volume_in_raw_grid_ml": float(mask.sum() * raw_voxel_ml),
            "brain_volume_ratio": volume_ratio, "brain_inside_raw_fov_fraction": coverage,
            "raw_nonzero_fraction_within_reference_brain": float(np.count_nonzero(raw[mask]) / mask.sum()) if mask.any() else None,
            "tissue_foreground_inside_brain_fraction": float(brain[foreground].mean()),
            "native_tissue_labels": np.unique(tissue).astype(int).tolist(),
            "mapped_tissue_labels": np.unique(mapped).tolist(),
            "alignment_approved": False, "training_allowed": False}


def private_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        temporary.chmod(0o600)
        json.dump(data, stream, indent=2, allow_nan=False)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--batch-pause-seconds", type=float, default=30)
    parser.add_argument("--cc-review-threshold", type=float, default=.8)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(args.source.resolve()):
        raise ValueError("Audit output must be outside the source data")
    if not 1 <= args.batch_size <= 100 or args.batch_pause_seconds < 0:
        raise ValueError("Invalid batching settings")
    if not -1 < args.cc_review_threshold < 1 or (args.limit is not None and args.limit < 1):
        raise ValueError("Invalid review threshold or subject limit")
    manifest_bytes = args.manifest.read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest.get("training_allowed") is not False:
        raise ValueError("Expected the unapproved HBN source audit manifest")
    for name, expected in manifest["input_manifest_sha256"].items():
        current = source_path(args.source, "manifests/" + name)
        if hashlib.sha256(current.read_bytes()).hexdigest() != expected:
            raise ValueError("Source manifests changed after metadata audit")
    receipts = {row["relative_path"]: row for row in (
        json.loads(line) for line in (args.source / "manifests/download_receipts.jsonl").read_text().splitlines())}
    subjects = manifest["subjects"][:args.limit]
    args.output.mkdir(parents=True, exist_ok=False)
    args.output.chmod(0o700)
    result_path = args.output / "subjects.jsonl"
    settings = {"created_utc": datetime.now(timezone.utc).isoformat(), "training_allowed": False,
                "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
                "audit_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "source_audit_code_sha256": manifest.get("audit_code_sha256"),
                "total_subjects": len(subjects), "batch_size": args.batch_size,
                "batch_pause_seconds": args.batch_pause_seconds, "cc_review_threshold": args.cc_review_threshold,
                "review_threshold_is_heuristic": True, "workers": 1, "threads": 1,
                "scope": "Header-based spatial comparison and image similarity; no registration or anatomical approval",
                "overlap_boundary": "No independent raw-space brain mask is available; reported overlap is tissue/reference-mask overlap and grid coverage"}
    private_json(args.output / "settings.json", settings)
    completed, started = [], time.monotonic()
    with result_path.open("x", encoding="utf-8") as stream:
        result_path.chmod(0o600)
        for index, row in enumerate(subjects):
            begin = time.monotonic()
            result = {"index": index, "subject": row["subject"], "site": row["site"],
                      "source_run_ambiguous": row["source_run_ambiguous"],
                      "alignment_approved": False, "training_allowed": False}
            try:
                if row["metadata_issues"]:
                    raise ValueError("Source metadata has unresolved discrepancies")
                paths = {role: source_path(args.source, row["files"][role]["relative_path"]) for role in IMAGE_ROLES}
                for role, path in paths.items():
                    receipt = receipts[row["files"][role]["relative_path"]]
                    stat = path.stat()
                    if (stat.st_size != row["files"][role]["size"] or stat.st_mtime_ns != receipt["mtime_ns"]
                            or receipt["sha256"] != row["files"][role]["receipt_sha256"]):
                        raise ValueError("Source identity changed since metadata audit")
                result.update(measure_alignment(paths, args.cc_review_threshold))
            except Exception as error:
                result.update(status="error", error_type=type(error).__name__,
                              error=str(error), review_reasons=["pixel_qc_error"])
            result["wall_seconds"] = time.monotonic() - begin
            stream.write(json.dumps(result, allow_nan=False) + "\n")
            stream.flush()
            completed.append(result)
            if len(completed) % args.batch_size == 0 or len(completed) == len(subjects):
                summary = {"status": "complete" if len(completed) == len(subjects) else "running",
                           "updated_utc": datetime.now(timezone.utc).isoformat(), "training_allowed": False,
                           "completed": len(completed), "total": len(subjects),
                           "elapsed_seconds": time.monotonic() - started,
                           "status_counts": dict(Counter(x["status"] for x in completed)),
                           "review_reason_counts": dict(Counter(reason for x in completed for reason in x["review_reasons"]))}
                private_json(args.output / "summary.json", summary)
                private_json(args.output / "review_cases.json", [x for x in completed if x["review_reasons"] or x["source_run_ambiguous"]])
                print(json.dumps(summary), flush=True)
                if len(completed) < len(subjects):
                    time.sleep(args.batch_pause_seconds)


if __name__ == "__main__":
    main()
