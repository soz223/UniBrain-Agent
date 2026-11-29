"""Paired classification comparisons for matched, complete held-out predictions."""

import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

from .data import digest
from .cohort_provenance import checksum


SETTINGS = ("method", "setting", "initialization", "trainable", "cut_extraction", "connect_paths",
            "cut_boundary", "repair_strategy", "undo_repair", "loss_scale", "regularization", "epochs",
            "pretrain_epochs", "patience", "composition_mode", "prepared_data", "paper_original",
            "paper_registration_weight", "registration_normalization", "template_normalization", "selection_metric",
            "coordination", "coordination_batch_size", "taskforce_profile", "taskforce_action_bound",
            "taskforce_gradient_normalization", "coordination_reward", "coordination_bootstrap_epochs", "weights_origin",
            "probe_budget", "probe_modules", "split_id", "model_gradient_clip")


def split_count(record, split):
    value = record.get("audit", {}).get("splits", {}).get(split)
    return value.get("count") if isinstance(value, dict) else value


def test_identity(record):
    config = record["config"]
    hashes = record.get("audit", {}).get("data_hashes", {})
    if not hashes or any(not checksum(value) for value in hashes.values()):
        raise ValueError("Complete valid data fingerprints are required")
    if config.get("prepared_data"):
        fold = config["fold"]
        required = ["unibrain_master.npy"] + [f"rounds/round{fold}/{split}_indices.npy" for split in ("train", "val", "test")]
        result = {"layout": "prepared_indexed", "master_sha256": hashes.get(required[0]),
                  "test_indices_sha256": hashes.get(required[-1])}
    else:
        required = [f"adhd_{split}_sample.npy" for split in ("train", "val", "test")]
        result = {"layout": "exported_splits", "test_sha256": hashes.get(required[-1])}
    if any(name not in hashes for name in required):
        raise ValueError("Test identity requires master and fold indices, or exported train, val and test hashes")
    result["all_data_fingerprints_sha256"] = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    return result


def validate_report(record):
    config = record.get("config", {})
    if record.get("status") != "complete" or not record.get("test"):
        raise ValueError("Each input must be a complete trainer report with held-out test predictions")
    count = split_count(record, "train")
    epochs = config.get("epochs")
    if type(count) is not int or count < 1 or type(epochs) is not int or epochs < 1 or type(record.get('steps')) is not int or record['steps'] < 1:
        raise ValueError('Training budget and observed update provenance are required')
    full_budget = count * (epochs + ((config.get("pretrain_epochs") or 0) if config.get("setting") == "independent_finetuned" else 0))
    if config.get("eval_limit") or config.get("max_steps") and config["max_steps"] < full_budget:
        raise ValueError("Bounded smoke runs cannot enter scientific comparisons")
    early_stop = record.get('stop_reason') == 'validation_patience' and (config.get('patience') or 0) > 0
    if record['steps'] < full_budget and not early_stop:
        raise ValueError('Declared completion did not reach its training budget or a configured validation stop')
    test = record["test"]
    if test["sample_count"] != test["full_split_count"] or split_count(record, "test") != test["sample_count"]:
        raise ValueError("Test evaluation must cover the complete audited held-out split")
    if (not config.get("dataset") or type(config.get("fold")) is not int or config["fold"] < 1
            or type(config.get("seed")) is not int):
        raise ValueError("Reports must declare dataset, fold and seed")
    sources = record.get("audit", {}).get("source")
    if (not isinstance(sources, list) or not sources or any(
            not isinstance(source, dict) or not source.get('repository') or source.get('verified_clean') is not True
            or re.fullmatch(r'[a-f0-9]{40}', str(source.get('commit', ''))) is None for source in sources)
            or not checksum(test.get("checkpoint_sha256"))):
        raise ValueError("Pinned source and evaluated checkpoint provenance are required")


def _paired_cases(pairs):
    observed, provenance, keys, signatures, fold_hashes = {}, [], set(), None, {}
    fold_subjects, prepared_masters = {}, set()
    for pair in pairs:
        records = [json.loads(Path(pair[key]).read_text(encoding="utf-8")) for key in ("a", "b")]
        for record in records:
            validate_report(record)
        identity = tuple(records[0]["config"][key] for key in ("dataset", "fold", "seed"))
        current = [{**{key: record["config"].get(key) for key in SETTINGS},
                    'upstream_source': record['audit']['source'],
                    'candidate_sources': record['audit'].get('candidate_sources', [])} for record in records]
        if any(not row["method"] or not row["setting"] for row in current):
            raise ValueError("Reports must identify the method and setting")
        if signatures is not None and current != signatures:
            raise ValueError("A comparison branch cannot mix methods, budgets or interventions across runs")
        signatures = current
        if identity in keys or any(records[0]["config"][key] != records[1]["config"][key] for key in ("dataset", "fold", "seed")):
            raise ValueError("Each dataset, fold and seed needs exactly one matched pair")
        keys.add(identity)
        hashes = [test_identity(record) for record in records]
        if hashes[0] != hashes[1] or records[0]["audit"]["source"] != records[1]["audit"]["source"]:
            raise ValueError("Compared runs must have identical data, split and upstream source provenance")
        if hashes[0]["layout"] == "prepared_indexed":
            prepared_masters.add(hashes[0]["master_sha256"])
            if len(prepared_masters) > 1:
                raise ValueError("Prepared folds must share one immutable master")
        previous = fold_hashes.setdefault(identity[:2], hashes[0])
        if previous != hashes[0]:
            raise ValueError("Test data changed across seeds within one fold")
        indexed = [{str(case["id"]): case for case in record["test"]["cases"]} for record in records]
        if any(len(indexed[i]) != records[i]["test"]["sample_count"] for i in range(2)) or indexed[0].keys() != indexed[1].keys():
            raise ValueError("Test subjects must be unique and exactly matched")
        subjects = set(indexed[0])
        if any(not subject.strip() for subject in subjects):
            raise ValueError("Test subject identifiers must be nonempty")
        if fold_subjects.setdefault(identity[:2], subjects) != subjects:
            raise ValueError("Test subjects changed across seeds within one fold")
        for subject, a in indexed[0].items():
            b = indexed[1][subject]
            if a["label"] != b["label"] or any(type(case['label']) is not int for case in (a, b)) or a["label"] not in (0, 1):
                raise ValueError("Matched diagnosis labels disagree")
            scores = [a["probability"], b["probability"]]
            if any(not isinstance(value, (int, float)) or isinstance(value, bool) or not np.isfinite(value) or not 0 <= value <= 1 for value in scores):
                raise ValueError("Finite class one probabilities in [0, 1] are required")
            key = (identity[0], subject)
            row = observed.setdefault(key, {"label": a["label"], "scores": [], "fold": identity[1]})
            if row["fold"] != identity[1]:
                raise ValueError("A subject cannot appear in test across different folds in one comparison")
            if row["label"] != a["label"]:
                raise ValueError("A subject has inconsistent labels across runs")
            row["scores"].append(scores)
        provenance.append({"dataset": identity[0], "fold": identity[1], "seed": identity[2],
                           "a_sha256": digest(Path(pair["a"])), "b_sha256": digest(Path(pair["b"])),
                           "test_identity": hashes[0],
                           "a_checkpoint_sha256": records[0]["test"]["checkpoint_sha256"],
                           "b_checkpoint_sha256": records[1]["test"]["checkpoint_sha256"],
                           "family_split_verified": all(record.get('audit', {}).get('cohort', {}).get('family_disjoint_verified') is True for record in records)})
    if len({key[0] for key in observed}) != 1:
        raise ValueError("Analyze each dataset separately")
    seed_sets = [{key[2] for key in keys if key[:2] == fold} for fold in fold_hashes]
    if any(values != seed_sets[0] for values in seed_sets):
        raise ValueError("All included folds must have the same set of matched seeds")
    labels, scores, repeats = [], [], []
    for key in sorted(observed):
        row = observed[key]
        labels.append(row["label"])
        scores.append(np.mean(row["scores"], axis=0))
        repeats.append(len(row["scores"]))
    if len(set(labels)) != 2:
        raise ValueError("Both diagnosis classes are required")
    return (np.asarray(labels), np.asarray(scores), provenance, repeats,
            [key[1] for key in sorted(observed)], [observed[key]["fold"] for key in sorted(observed)], signatures)


def paired_cases(pairs):
    return _paired_cases(pairs)[:4]


def family_groups(path, subjects, folds):
    path = Path(path)
    if path.suffix.lower() == '.csv':
        with path.open(encoding='utf-8-sig', newline='') as stream:
            rows = list(csv.DictReader(stream))
        entries = [(row.get('subject_id'), row.get('family_group')) for row in rows]
    else:
        entries = json.loads(path.read_text(encoding='utf-8-sig'), object_pairs_hook=lambda values: values)
        if not isinstance(entries, list) or any(not isinstance(row, tuple) or len(row) != 2 for row in entries):
            raise ValueError('Family JSON must map subject identifiers to family groups')
    mapping = {}
    for subject, group in entries:
        if (not isinstance(subject, str) or not subject.strip() or not isinstance(group, str)
                or not group.strip() or subject in mapping):
            raise ValueError('Family metadata contains duplicate, empty or invalid entries')
        mapping[subject] = group
    if any(subject not in mapping for subject in subjects):
        raise ValueError('Family metadata must cover every analyzed subject')
    grouped = {}
    for index, subject in enumerate(subjects):
        grouped.setdefault(mapping[subject], []).append(index)
    if any(len({folds[index] for index in indices}) != 1 for indices in grouped.values()):
        raise ValueError('A family spans different held-out folds; family isolation is not established')
    if len(grouped) < 2:
        raise ValueError('At least two independent family groups are required')
    return [np.asarray(indices) for indices in grouped.values()], digest(path)


def measures(labels, scores):
    predictions = scores > .5
    return np.asarray([roc_auc_score(labels, scores), np.mean(predictions == labels),
                       balanced_accuracy_score(labels, predictions), f1_score(labels, predictions, average="macro", zero_division=0)])


def compare(pairs, repetitions=2000, seed=17, families=None):
    if type(repetitions) is not int or repetitions < 100:
        raise ValueError("At least 100 paired bootstrap samples are required")
    labels, scores, provenance, repeats, subjects, folds, protocols = _paired_cases(pairs)
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(labels == value) for value in (0, 1)]
    clusters, metadata_hash = family_groups(families, subjects, folds) if families else (None, None)
    point = [measures(labels, scores[:, column]) for column in (0, 1)]
    differences = []
    for _ in range(repetitions):
        indices = (np.concatenate([clusters[index] for index in rng.integers(0, len(clusters), len(clusters))])
                   if clusters is not None else np.concatenate([rng.choice(group, len(group), replace=True) for group in groups]))
        if len(np.unique(labels[indices])) < 2:
            continue
        differences.append(measures(labels[indices], scores[indices, 0]) - measures(labels[indices], scores[indices, 1]))
    if len(differences) < 100:
        raise ValueError('Fewer than 100 valid bootstrap replicates contain both classes; increase repetitions or review the cluster count')
    bounds = np.percentile(differences, [2.5, 97.5], axis=0)
    return {"status": "complete", "subjects": len(labels), "matched_run_pairs": len(pairs), "seed": seed,
            "included_folds": sorted({row["fold"] for row in provenance}, key=str),
            "included_seeds": sorted({row["seed"] for row in provenance}),
            "bootstrap_repetitions": repetitions, "repeat_range_per_subject": [min(repeats), max(repeats)],
            "bootstrap_unit": "family" if clusters is not None else "subject",
            "bootstrap_groups": len(clusters) if clusters is not None else len(labels),
            "valid_bootstrap_repetitions": len(differences), "single_class_repetitions_excluded": repetitions - len(differences),
            "family_metadata_sha256": metadata_hash,
            "metrics": {name: {"a": float(point[0][i]), "b": float(point[1][i]),
                                "difference_a_minus_b": float(point[0][i] - point[1][i]),
                                ("paired_family_cluster_ci95" if clusters is not None else "paired_subject_ci95"): bounds[:, i].tolist()}
                        for i, name in enumerate(("auc", "accuracy", "balanced_accuracy", "macro_f1"))},
            "inputs": provenance,
            "branch_protocols": dict(zip(('a', 'b'), protocols)),
            "estimand": "Pooled held-out subject scores, averaging matched seeds within one test fold per subject before scoring",
            "uncertainty": ("Paired family cluster bootstrap, retaining all members of each sampled family; intervals condition on replicates containing both classes. "
                            if clusters is not None else "Class-stratified paired subject bootstrap; family dependence is not modeled. ")
                           + "Conditional on fitted models and supplied test predictions; not uncertainty over model retraining.",
            "boundary": "This pooled estimand differs from the mean of fold metrics. Cluster resampling cannot repair training leakage. Family groups are supplied metadata, not independently verified genealogy. Site clustering and multiplicity are not modeled. No automatic significance claim."}
