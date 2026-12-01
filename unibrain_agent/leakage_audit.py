"""Audit prepared cohort boundaries without changing data or importing training code."""

import argparse
import collections
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np


SPLITS = ("train", "val", "test")


class InvalidInput(ValueError):
    pass


def _require(condition, message):
    if not condition:
        raise InvalidInput(message)


def _text(value):
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def _missing(value):
    return value is None or _text(value).strip().lower() in {"", "nan", "none", "na"}


def _stamp(path):
    state = path.stat()
    return state.st_size, state.st_mtime_ns, state.st_ctime_ns, state.st_ino, state.st_dev


def audit(root, hash_images=False):
    root = Path(root).resolve()
    report = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "status": "failed", "violations": [], "folds": [],
        "limitations": ["Supplied metadata does not independently establish genealogy.",
                        "Subject isolation does not establish unseen-site or longitudinal generalization.",
                        "This audit does not inspect historical test use or preprocessing fit provenance."],
    }
    stamps = {}

    def path(name):
        candidate = root / name
        stamps[candidate] = _stamp(candidate)
        return candidate

    def issue(condition, message):
        if condition:
            report["violations"].append(message)

    try:
        master = path("unibrain_master.npy")
        array = np.load(master, mmap_mode="r", allow_pickle=False)
        _require(array.ndim == 1 and len(array) > 0 and array.dtype.names is not None,
                 "invalid_master_structure")
        _require({"id", "label", "raw_img_np"}.issubset(array.dtype.names), "missing_master_fields")
        _require(not array.dtype.hasobject, "object_fields_are_not_supported")
        ids = [_text(value) for value in array["id"]]
        labels = array["label"].tolist()
        n = len(ids)
        _require(np.issubdtype(array.dtype["label"], np.number)
                 and np.isfinite(array["label"]).all(), "invalid_master_labels")
        issue(len(set(ids)) != n or any(_missing(sid) for sid in ids), "invalid_or_duplicate_subject_ids")
        report["subjects"] = n
        report["label_counts"] = dict(collections.Counter(map(str, labels)))
        assignment = path("split_assignments.csv")
        with assignment.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        _require(len(rows) == n, "assignment_count_mismatch")
        rows.sort(key=lambda row: int(row["index"]))
        _require([int(row["index"]) for row in rows] == list(range(n)), "invalid_assignment_indices")
        mismatches = sum(row["subject_id"] != ids[i] or float(row["label"]) != labels[i]
                         for i, row in enumerate(rows))
        report["assignment_mismatches"] = mismatches
        issue(mismatches > 0, "assignment_id_or_label_mismatch")
        report["assignment_sha256"] = hashlib.sha256(assignment.read_bytes()).hexdigest()

        declared = False
        if (root / "split_audit.json").exists():
            declared = json.loads(path("split_audit.json").read_text(encoding="utf-8-sig")).get(
                "family_information_available") is True
        groups = {}
        for name in ("subject_group", "family_group"):
            values = [row.get(name) for row in rows]
            available = sum(not _missing(value) for value in values)
            if available:
                issue(available != n, name + "_metadata_incomplete")
                groups[name] = values
        family_complete = "family_group" in groups and all(not _missing(v) for v in groups["family_group"])
        issue(declared and not family_complete, "declared_family_metadata_missing")
        report["family_metadata_declared"] = declared
        report["family_groups_checked"] = family_complete
        report["family_isolation"] = "pending" if declared and family_complete else "not_established"
        if not declared:
            report["limitations"].append("Family metadata availability is not declared; family isolation is not established.")

        if (root / "sources.json").exists():
            sources = json.loads(path("sources.json").read_text(encoding="utf-8-sig"))
            _require(isinstance(sources, list), "invalid_sources_structure")
            counts = {"records": len(sources), "id_label_mismatches": 0, "duplicate_ids": 0,
                      "duplicate_raw_paths": 0}
            issue(len(sources) != n, "source_count_mismatch")
            source_ids = [_text(row["id"]) for row in sources]
            counts["duplicate_ids"] = len(source_ids) - len(set(source_ids))
            counts["id_label_mismatches"] = sum(i >= n or _text(row["id"]) != ids[i]
                                                 or float(row["label"]) != labels[i]
                                                 for i, row in enumerate(sources))
            raw_paths = [row["raw"] for row in sources if row.get("raw")]
            counts["duplicate_raw_paths"] = len(raw_paths) - len(set(raw_paths))
            for name in ("id_label_mismatches", "duplicate_ids", "duplicate_raw_paths"):
                issue(counts[name] > 0, "source_" + name)
            report["sources"] = counts
        else:
            report["limitations"].append("No sources.json was available for source identity checks.")

        visits = {split: np.zeros(n, dtype=np.int32) for split in SPLITS}
        memberships = []
        for fold in range(1, 6):
            partitions, membership = {}, {}
            result = {"fold": fold, "counts": {}, "overlaps": {}}
            for split in SPLITS:
                indices = np.load(path(f"rounds/round{fold}/{split}_indices.npy"), allow_pickle=False)
                _require(indices.ndim == 1 and len(indices) > 0
                         and np.issubdtype(indices.dtype, np.integer)
                         and bool(np.all((indices >= 0) & (indices < n))), "invalid_fold_indices")
                values = indices.tolist()
                partitions[split] = set(values)
                issue(len(values) != len(partitions[split]), f"fold_{fold}_{split}_duplicate_indices")
                np.add.at(visits[split], indices, 1)
                mismatch = sum(rows[i].get(f"round{fold}") != split for i in values)
                issue(mismatch > 0, f"fold_{fold}_{split}_membership_mismatch")
                membership.update({i: split for i in values})
                result["counts"][split] = len(values)
            for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
                counts = {"indices": len(partitions[left] & partitions[right])}
                for name, values in groups.items():
                    counts[name] = len({values[i] for i in partitions[left] if not _missing(values[i])}
                                       & {values[i] for i in partitions[right] if not _missing(values[i])})
                result["overlaps"][left + "_" + right] = counts
                issue(any(counts.values()), f"fold_{fold}_{left}_{right}_overlap")
            issue(len(set.union(*partitions.values())) != n, f"fold_{fold}_incomplete_coverage")
            memberships.append(membership)
            report["folds"].append(result)
        report["appearance_counts"] = {split: {str(k): int(v) for k, v in collections.Counter(counts.tolist()).items()}
                                       for split, counts in visits.items()}
        for split, expected in (("train", 3), ("val", 1), ("test", 1)):
            issue(not bool(np.all(visits[split] == expected)), split + "_appearance_mismatch")

        if hash_images:
            dtype, field_offset = array.dtype.fields["raw_img_np"][:2]
            _require(dtype.subdtype is not None and np.issubdtype(dtype.base, np.number), "invalid_image_dtype")
            offset, stride = array.offset, array.dtype.itemsize
            hashes, nonfinite = collections.defaultdict(list), 0
            with master.open("rb") as handle:
                for index in range(n):
                    handle.seek(offset + index * stride + field_offset)
                    payload = handle.read(dtype.itemsize)
                    _require(len(payload) == dtype.itemsize, "truncated_image_payload")
                    nonfinite += int(not np.isfinite(np.frombuffer(payload, dtype=dtype.base)).all())
                    hashes[hashlib.sha256(payload).digest()].append(index)
            duplicates = [values for values in hashes.values() if len(values) > 1]
            report["images"] = {"hashed": n, "bytes_per_image": dtype.itemsize,
                                "duplicate_groups": len(duplicates), "nonfinite_images": nonfinite,
                                "cross_partition_duplicate_groups": [sum(len({m.get(i) for i in values}) > 1
                                                                         for values in duplicates) for m in memberships]}
            issue(bool(duplicates), "exact_duplicate_images")
            issue(nonfinite > 0, "nonfinite_images")
            report["limitations"].append("Exact byte hashes do not detect transformed or near duplicate scans.")
        else:
            report["limitations"].append("Image payload duplication and finite values were not checked; enable --hash-images.")
        del array
        issue(any(_stamp(p) != before for p, before in stamps.items()), "inputs_changed_during_audit")
        if declared and family_complete:
            overlapping = any(pair.get("family_group", 0) for fold in report["folds"] for pair in fold["overlaps"].values())
            report["family_isolation"] = "failed" if overlapping else "verified_against_supplied_groups"
    except InvalidInput as error:
        report["violations"].append(str(error))
    except (OSError, ValueError, KeyError, TypeError, UnicodeError) as error:
        report["violations"].append("input_read_or_schema_error:" + type(error).__name__)
    report["status"] = "failed" if report["violations"] else "passed"
    report["finished_utc"] = datetime.now(timezone.utc).isoformat()
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hash-images", action="store_true")
    args = parser.parse_args(argv)
    root, output = args.cohort.resolve(), args.output.resolve()
    if output == root or root in output.parents:
        parser.error("Keep audit reports outside the immutable cohort directory.")
    report = audit(root, args.hash_images)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "violations": report["violations"]}))
    return int(report["status"] != "passed")


if __name__ == "__main__":
    raise SystemExit(main())
