"""Read audited master arrays through their original fold indices."""

import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset

from .cohort_provenance import SPLITS, TEMPLATES, checksum, file_hash
from .data import FIELDS, check_dataset_status


SHAPE = (96, 96, 96)


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _text(value):
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def _inside(root, path):
    resolved = path.resolve()
    if root not in resolved.parents:
        raise ValueError("Prepared data must resolve inside its dataset directory")
    return resolved


def _ready(root):
    root = Path(root)
    check_dataset_status(root)
    root = root.resolve()
    status = _read(root / "DATASET_STATUS.json")
    if status.get("status") != "complete" or status.get("training_allowed") is not True:
        raise ValueError("Prepared dataset is not approved for training")
    return root, status


class _Hashes:
    def __init__(self, directory):
        self.path = Path(directory) / "prepared_hashes.json" if directory else None
        try:
            self.values = _read(self.path) if self.path and self.path.is_file() else {}
        except (ValueError, OSError):
            self.values = {}
        self.hits = 0

    @staticmethod
    def identity(path):
        stat = path.stat()
        return [str(path.resolve()), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino, stat.st_dev]

    def digest(self, path):
        before = self.identity(path)
        key = hashlib.sha256(str(path.resolve()).encode()).hexdigest()
        saved = self.values.get(key, {})
        # Windows memory-mapped writes need not advance file timestamps.
        if os.name != "nt" and saved.get("identity") == before and checksum(saved.get("sha256")):
            self.hits += 1
            return saved["sha256"]
        digest = file_hash(path)
        if before != self.identity(path):
            raise ValueError("Prepared data changed while computing its fingerprint")
        self.values[key] = {"identity": before, "sha256": digest}
        return digest

    def save(self):
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.path.with_name(f"{self.path.name}.{os.getpid()}.tmp")
            temporary.write_text(json.dumps(self.values), encoding="utf-8")
            temporary.replace(self.path)

    def master(self, path, spans):
        before = self.identity(path)
        key = hashlib.sha256(str(path.resolve()).encode()).hexdigest()
        saved = self.values.get(key, {})
        ranges = [[start, stop] for start, stop, _ in spans]
        if (os.name != "nt" and saved.get("identity") == before and checksum(saved.get("sha256"))
                and saved.get("ranges") == ranges and len(saved.get("range_hashes", [])) == len(spans)
                and all(checksum(value) for value in saved["range_hashes"])):
            self.hits += 1
            digest, observed = saved["sha256"], saved["range_hashes"]
        else:
            whole = hashlib.sha256()
            parts = [hashlib.sha256() for _ in spans]
            position, segment = 0, 0
            with path.open("rb") as stream:
                while block := stream.read(4 * 1024 * 1024):
                    whole.update(block)
                    end = position + len(block)
                    while segment < len(spans) and spans[segment][1] <= position:
                        segment += 1
                    current = segment
                    while current < len(spans) and spans[current][0] < end:
                        start, stop, _ = spans[current]
                        parts[current].update(block[max(start - position, 0):min(stop - position, len(block))])
                        current += 1
                    position = end
            if before != self.identity(path):
                raise ValueError("Prepared master changed while computing its fingerprint")
            digest, observed = whole.hexdigest(), [part.hexdigest() for part in parts]
            self.values[key] = {"identity": before, "sha256": digest, "ranges": ranges, "range_hashes": observed}
        if any(value != expected for value, (_, _, expected) in zip(observed, spans)):
            raise ValueError("Prepared master rows differ from their audited checksum")
        return digest


class IndexedArray:
    def __init__(self, master, indices):
        self.master, self.indices = master, indices
        self.dtype = master.dtype

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, key):
        if isinstance(key, str):
            if key not in ("id", "label"):
                raise ValueError("Read imaging rows individually to avoid copying the whole split")
            return self.master[key][self.indices]
        return self.master[self.indices[key]]


class _Validity:
    def __init__(self, root, array):
        self.root, self.array = root, array

    def __getitem__(self, index):
        sid = _text(self.array[index]["id"])
        path = _inside(self.root, self.root / "subjects" / sid / "tissue_valid_mask.npy")
        mask = np.load(path, allow_pickle=False)
        if mask.shape != SHAPE or mask.dtype != np.bool_ or not mask.any():
            raise ValueError("Invalid prepared tissue validity mask")
        return mask


class PreparedDataset(Dataset):
    def __init__(self, root, fold, split, master=None):
        self.root, _ = _ready(root)
        if type(fold) is not int or fold not in range(1, 6) or split not in SPLITS:
            raise ValueError("Expected one of five folds and train, val, or test")
        self.path = str(self.root / "unibrain_master.npy")
        master = _master(self.root) if master is None else master
        indices = _indices(self.root, fold, split, len(master))
        self.array = IndexedArray(master, indices)
        self.tissue_validity = _Validity(self.root, self.array)
        self.atlas_values = np.unique(np.load(self.root / "templates" / TEMPLATES[2], allow_pickle=False))

    def __len__(self):
        return len(self.array)

    def __getitem__(self, index):
        row = self.array[index]
        if row["label"] not in (0, 1) or any(not np.isfinite(row[name]).all() for name in FIELDS[2:]):
            raise ValueError("Invalid prepared label or nonfinite volume")
        for name, maximum in ((FIELDS[3], 1), (FIELDS[4], 3)):
            labels = row[name]
            if labels.min() < 0 or labels.max() > maximum or np.any(labels != np.rint(labels)):
                raise ValueError("Invalid prepared reference labels")
        if not np.isin(np.unique(row[FIELDS[5]]), self.atlas_values).all():
            raise ValueError("Prepared atlas labels differ from the template vocabulary")
        return tuple(np.array(row[name], copy=True) if name in FIELDS[2:] else row[name] for name in FIELDS)


def _master(root):
    path = _inside(root, root / "unibrain_master.npy")
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    if (array.ndim != 1 or not len(array) or array.dtype.names != FIELDS
            or any(array.dtype[name].shape != SHAPE for name in FIELDS[2:])):
        raise ValueError("Prepared master must preserve the UniBrain structured volume interface")
    return array


def _indices(root, fold, split, count):
    path = _inside(root, root / "rounds" / f"round{fold}" / f"{split}_indices.npy")
    indices = np.load(path, allow_pickle=False)
    if (indices.ndim != 1 or not len(indices) or not np.issubdtype(indices.dtype, np.integer)
            or indices.min() < 0 or indices.max() >= count or len(np.unique(indices)) != len(indices)):
        raise ValueError("Prepared indices are empty, repeated, or outside the master")
    return indices


def prepared_datasets(root, fold):
    root, _ = _ready(root)
    master = _master(root)
    return {split: PreparedDataset(root, fold, split, master) for split in SPLITS}


def prepared_preflight(root, dataset, fold, cache_dir=None):
    root, status = _ready(root)
    if type(fold) is not int or fold not in range(1, 6):
        raise ValueError("Expected a prepared fold from one through five")
    if cache_dir and (Path(cache_dir).resolve() == root or root in Path(cache_dir).resolve().parents):
        raise ValueError("Keep the fingerprint cache outside immutable data")
    info, delivery, validation, split_audit = (_read(root / name) for name in
        ("dataset.json", "delivery_check.json", "validation_report.json", "split_audit.json"))
    if delivery.get("cohort") != dataset or delivery.get("status") != "passed":
        raise ValueError("Prepared dataset name or delivery audit is inconsistent")
    if (validation.get("status") != "complete" or validation.get("training_allowed") is not True
            or validation.get("failed") or validation.get("review")):
        raise ValueError("Prepared volume validation has unresolved failures")
    if (info.get("label_field") != "sex" or info.get("label_encoding") != {"female": 0, "male": 1}
            or info.get("selected_scans_per_subject") != 1 or info.get("target_shape") != list(SHAPE)):
        raise ValueError("Prepared task labels, scan selection, or target shape are incompatible")
    master = _master(root)
    count = len(master)
    if any(value != count for value in (status.get("subjects"), info.get("subjects_expected"),
            delivery.get("subjects"), validation.get("checked"), validation.get("expected"))):
        raise ValueError("Prepared subject counts disagree")
    ids = [_text(value) for value in master["id"]]
    labels = np.asarray(master["label"])
    if (len(set(ids)) != count or any(not sid.strip() or Path(sid).name != sid or sid in (".", "..")
            or "/" in sid or "\\" in sid for sid in ids) or not np.isin(labels, (0, 1)).all()):
        raise ValueError("Prepared subject identifiers or labels are invalid")
    with (root / "split_assignments.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != count:
        raise ValueError("Prepared assignments do not cover the master")
    by_index = {int(row["index"]): row for row in rows}
    if sorted(by_index) != list(range(count)):
        raise ValueError("Prepared assignment indices are incomplete or duplicated")
    rows = [by_index[index] for index in range(count)]
    if any(row["subject_id"] != ids[i] or int(row["label"]) != labels[i] for i, row in enumerate(rows)):
        raise ValueError("Prepared assignments differ from actual master subjects or labels")
    family = split_audit.get("family_information_available") is True
    group_key = "family_group" if family else "subject_group"
    groups = [row.get(group_key, "").strip() for row in rows]
    if any(not group for group in groups) or delivery.get("grouping") != ("family" if family else "subject"):
        raise ValueError("Prepared grouping provenance is missing")
    hashes = _Hashes(cache_dir)
    data_hashes, counts = {}, {}
    test_visits, val_visits = np.zeros(count, int), np.zeros(count, int)
    for number in range(1, 6):
        seen, group_sets = [], []
        for split in SPLITS:
            indices = _indices(root, number, split, count)
            if any(rows[int(i)][f"round{number}"] != split for i in indices):
                raise ValueError("Prepared split membership disagrees with its assignment table")
            seen.extend(indices.tolist())
            group_sets.append({groups[int(i)] for i in indices})
            if split == "test":
                test_visits[indices] += 1
            if split == "val":
                val_visits[indices] += 1
            relative = f"rounds/round{number}/{split}_indices.npy"
            data_hashes[relative] = hashes.digest(root / relative)
            if number == fold:
                counts[split] = {"count": len(indices), "class_counts":
                    {str(value): int(np.count_nonzero(labels[indices] == value)) for value in (0, 1)}}
                if set(labels[indices].tolist()) != {0, 1}:
                    raise ValueError("Every prepared split must include both classes")
        if sorted(seen) != list(range(count)) or any(group_sets[i] & group_sets[j] for i, j in ((0, 1), (0, 2), (1, 2))):
            raise ValueError("Prepared fold overlaps subjects or related groups")
    if not np.all(test_visits == 1) or not np.all(val_visits == 1):
        raise ValueError("Each prepared subject must appear once in test and validation")
    template_paths = {key: str(_inside(root, root / "templates" / filename))
                      for key, filename in zip(("image", "tissue", "atlas"), TEMPLATES)}
    provenance = _read(root / "templates" / "resample_provenance.json")
    geometry = provenance.get("geometry", {})
    affine = np.asarray(geometry.get("target_affine"), dtype=float)
    if (geometry.get("target_shape") != list(SHAPE) or affine.shape != (4, 4)
            or not np.isfinite(affine).all() or abs(np.linalg.det(affine[:3, :3])) < 1e-12):
        raise ValueError("Prepared template geometry is missing or invalid")
    for key, path in template_paths.items():
        array = np.load(path, allow_pickle=False)
        if array.shape != SHAPE or not np.isfinite(array).all():
            raise ValueError("Invalid prepared template volume")
        if key != "image" and (array.min() < 0 or np.any(array != np.rint(array))):
            raise ValueError("Prepared template labels must be nonnegative integers")
        if key == "tissue" and array.max() > 3:
            raise ValueError("Prepared tissue template has unexpected classes")
        if key == "atlas" and (len(np.unique(array)) != 117 or array.min() != 0):
            raise ValueError("Prepared atlas must contain background and 116 regions")
        data_hashes[str(Path(path).relative_to(root))] = hashes.digest(Path(path))
    validity_digest = hashlib.sha256()
    for sid in ids:
        path = _inside(root, root / "subjects" / sid / "tissue_valid_mask.npy")
        mask = np.load(path, mmap_mode="r", allow_pickle=False)
        if mask.dtype != np.bool_ or mask.shape != SHAPE:
            raise ValueError("Prepared tissue validity has incompatible shape or dtype")
        validity_digest.update(json.dumps([sid, hashes.digest(path)], separators=(",", ":")).encode())
    data_hashes["tissue_validity_manifest"] = validity_digest.hexdigest()
    for name in ("DATASET_STATUS.json", "dataset.json", "delivery_check.json", "validation_report.json",
                 "split_audit.json", "split_assignments.csv", "templates/resample_provenance.json"):
        data_hashes[name] = hashes.digest(_inside(root, root / name))
    expected = validation.get("master_file_sha256")
    spans = []
    if validation.get("master_rows_sha256") is not None:
        spans = [(master.offset, master.offset + master.nbytes, validation["master_rows_sha256"])]
    elif validation.get("master_chunk_checksums") is not None:
        position = 0
        for chunk in validation["master_chunk_checksums"]:
            start, stop = chunk.get("start"), chunk.get("stop")
            if (type(start) is not int or type(stop) is not int or start != position or stop <= start or stop > count
                    or chunk.get("rows") != stop - start):
                raise ValueError("Prepared chunk checksums do not partition the master")
            spans.append((master.offset + start * master.dtype.itemsize,
                          master.offset + stop * master.dtype.itemsize, chunk.get("master_rows_sha256")))
            position = stop
        if position != count:
            raise ValueError("Prepared chunk checksums omit master rows")
    if any(not checksum(value) for _, _, value in spans):
        raise ValueError("Prepared row checksum is missing or invalid")
    if expected is None and not spans:
        raise ValueError("Prepared data needs an audited file, row, or chunk checksum")
    data_hashes["unibrain_master.npy"] = hashes.master(root / "unibrain_master.npy", spans)
    if expected is not None and (not checksum(expected) or data_hashes["unibrain_master.npy"] != expected):
        raise ValueError("Prepared master differs from its audited checksum")
    hashes.save()
    return {"data_hashes": data_hashes, "splits": counts, "template_paths": template_paths,
            "cohort": {"status": "verified", "scope": "full_fold", "dataset": dataset, "fold": fold,
                       "task": "sex_classification", "master_count": count,
                       "master_sha256": data_hashes["unibrain_master.npy"], "family_disjoint_verified": family,
                       "subject_disjoint_verified": True, "split_counts": {k: v["count"] for k, v in counts.items()},
                       "prepared_version": info.get("version"), "array_hashes_verified": True},
            "master_integrity": {"file_sha256": data_hashes["unibrain_master.npy"],
                                 "matches_delivery_file_checksum": expected is not None,
                                 "matches_delivery_row_checksums": bool(spans),
                                 "cache_hits": hashes.hits, "cache_enabled": os.name != "nt",
                                 "cache_identity": "path,size,mtime_ns,ctime_ns,inode,device"},
            "warnings": ["Brain-centered input preparation uses a source brain mask.",
                         "Tissue and atlas references are derived annotations, not manual ground truth.",
                         "Family isolation is verified against supplied groups, not independently acquired genealogy."
                         if family else "Family metadata is unavailable; only subject isolation is established."]}
