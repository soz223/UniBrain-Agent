"""Reproducible full model comparisons with separate validation and test."""

import argparse
import copy
import hashlib
import json
import math
import os
import random
import shutil
import time
import uuid
from pathlib import Path

METHODS = {"original": None, "synthstrip": "ext_net", "voxelmorph": "reg_net", "lapirn": "reg_net", "nnunet": "seg_net"}
from .full_extended import TARGETS, REPOSITORIES
METHODS.update(TARGETS)

SETTINGS = ("original", "original_completed", "original_frozen_stages", "joint", "independent_official", "independent_pretrained", "independent_finetuned")
LEGACY_REFERENCE_TRAINER = "4977739c34f4b8cbb7326052e23a9cc77199a40297db8e28bfe95bee2bd60904"
PRE_UNDERFLOW_AUDIT_TRAINER = "b3e429b125c4a12f534e1722d550c001e761e22e7451272d13e25824b65d3425"
CLASSIFICATION_AUDIT_TRAINER = "483efeef78a70a14ef8ff6daa4b628bf3f40ba20d2944ec19978087b92521b6c"
TOTAL_AUDIT_TRAINER = "cf3c691313dfc45824bba2f937e793c9004e9c8a691dab41341f63a681064ab0"
SATURATION_AUDIT_TRAINER = "209c1e88d5aadabf55a61a36e132d2c862e8dc84244979a62b6f474f00463cd4"
BOUNDED_TRAINING_CONTROL = "84ee53065fc03eb0bc6cb34e8ca02913b3b02b07eb811da1ea1b5ccf313d6d71"


def fingerprint(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def save_json(path, value):
    temporary = Path(path).with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def host_checkpoint_spec(args):
    from .full_model import VerifiedHostCheckpoint
    return (VerifiedHostCheckpoint(args.host_checkpoint, args.dataset, args.fold, args.host_sha256, args.host_report)
            if args.host_checkpoint else None)


def resume_identity_matches(previous, current, allow_gradient_audit_upgrade=False):
    if previous == current:
        return False
    if allow_gradient_audit_upgrade:
        upgraded = copy.deepcopy(previous)
        hashes = upgraded.get("implementation_hashes", {})
        if hashes.get("replacement_training.py") in (PRE_UNDERFLOW_AUDIT_TRAINER, CLASSIFICATION_AUDIT_TRAINER, TOTAL_AUDIT_TRAINER, SATURATION_AUDIT_TRAINER):
            hashes["replacement_training.py"] = current.get("implementation_hashes", {}).get("replacement_training.py")
            if hashes.get("training_control.py") == BOUNDED_TRAINING_CONTROL:
                hashes["training_control.py"] = current.get("implementation_hashes", {}).get("training_control.py")
            if upgraded == current:
                return False
    migrated = copy.deepcopy(previous)
    hashes = migrated.get("implementation_hashes", {})
    if ("selection_metric" not in previous and current.get("selection_metric") == "reference_loss"
            and hashes.get("replacement_training.py") == LEGACY_REFERENCE_TRAINER):
        migrated["selection_metric"] = "reference_loss"
        hashes["replacement_training.py"] = current.get("implementation_hashes", {}).get("replacement_training.py")
        if migrated == current:
            return True
    raise ValueError("Resume configuration, sources or data differ from the checkpoint; legacy selection requires explicit reference_loss and a verified compatible trainer")


def selection_value(metrics, name):
    value = metrics.get(name)
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("Validation selection metric must be present and finite: " + name)
    return value


def resolve_model_gradient_clip(args):
    value = getattr(args, 'model_gradient_clip', None)
    if value is None:
        return 1. if args.coordination == 'taskforce' and args.taskforce_gradient_normalization in ('bounded_l2', 'anchored') else 0.
    if not math.isfinite(value) or value < 0:
        raise ValueError('Model gradient clip must be finite and nonnegative')
    return float(value)


def finalize_pipeline(model, architecture, args):
    if args.connect_paths or args.setting == "original_completed":
        from .full_connectivity import connect_model
        model = connect_model(model, cut=args.cut_boundary, repair=args.repair_strategy, undo=args.undo_repair)
    if args.adapter is not None and args.method not in ("original", "synthstrip"):
        from .candidate_integration import bind_adapter, bind_extended_adapters
        if args.method in TARGETS:
            bind_extended_adapters(model, args.method, args.adapter)
        else:
            bind_adapter(model, args.method, args.adapter)
        architecture["generated_adapter_sha256"] = fingerprint(args.adapter)
        architecture["generated_adapter_active_in_training"] = True
    return model


def trained_host_evidence(args):
    from .full_model import load_host_checkpoint
    _, evidence = load_host_checkpoint(host_checkpoint_spec(args))
    return evidence


def preflight(args):
    resolve_model_gradient_clip(args)
    if getattr(args, 'resume_normalization_upgrade', False) and (
            not args.resume or args.registration_normalization != 'per_image'
            or args.resume_reward_upgrade or args.resume_coordination_upgrade or args.resume_stability_upgrade):
        raise ValueError('Normalization migration requires a dedicated per-image resume')
    import numpy as np
    from .native import verify_original
    from .data import OriginalDataset
    from .full_replacement import check_code
    from .sources import verify
    from .site_training import validate_site_options

    validate_site_options(args)
    if args.coordination == "pcgrad" and not args.paper_original:
        raise ValueError("PCGrad requires the four original paper objectives")
    paper_weight = getattr(args, "paper_registration_weight", .1)
    if not math.isfinite(paper_weight) or paper_weight <= 0 or (paper_weight != .1 and not getattr(args, "paper_original", False)):
        raise ValueError("A positive finite paper registration weight requires the paper profile")

    if getattr(args, "paper_original", False) and (args.method != "original" or args.setting != "original"
            or args.connect_paths or args.host_checkpoint or args.regularization
            or args.loss_scale != 1):
        raise ValueError("Paper original requires original modules, fixed losses and no intervention")
    if getattr(args, "paper_original", False) and args.coordination == "taskforce" and paper_weight != .1:
        raise ValueError("Paper gradient coordination uses the original base coefficients")

    if args.method in TARGETS and args.setting != "joint":
        raise ValueError("Extended candidates currently support joint training only")
    if args.method in TARGETS and args.initialization != "random":
        raise ValueError("Extended candidate pretrained wrapper checkpoints require separate round trip validation; use explicit random initialization")
    if args.epochs < 1 or args.pretrain_epochs < 0 or args.max_steps is not None and args.max_steps < 1:
        raise ValueError("Epoch and update budgets must be positive")
    if args.loss_scale <= 0 or args.regularization < 0:
        raise ValueError("Loss scales must be positive and regularization nonnegative")
    if (args.setting in ("original", "original_completed", "original_frozen_stages")) != (args.method == "original"):
        raise ValueError("Original setting and original method must be selected together")
    if args.setting == "independent_official" and args.initialization != "official":
        raise ValueError("The official independent comparator requires official weights")
    if args.initialization != "random" and args.weights is None:
        raise ValueError("Pretrained initialization requires a checkpoint and its provenance")
    if args.weights is not None and args.initialization == "random":
        raise ValueError("Use an explicit pretrained initialization when supplying weights")
    if args.setting == "independent_pretrained" and args.initialization != "training_fold":
        raise ValueError("The pretrained comparator requires training fold weights")
    if args.initialization == "training_fold" and (not args.dataset or args.fold is None or args.weights_dataset != args.dataset or args.weights_fold != args.fold):
        raise ValueError("Pretrained weights must declare the same dataset and training fold")
    if args.method == "original" and (args.weights or args.trainable != "all" or args.cut_extraction):
        raise ValueError("The original comparator cannot carry replacement ablations")
    if args.setting in ("original", "original_frozen_stages") and (args.connect_paths or args.cut_boundary != "none" or args.undo_repair != "none" or args.repair_strategy != "soft"):
        raise ValueError("Use original_completed for connection changes to an unchanged module set")
    if not (args.connect_paths or args.setting == "original_completed") and (args.cut_boundary != "none" or args.undo_repair != "none" or args.repair_strategy != "soft"):
        raise ValueError("Connection ablations require --connect-paths")
    if args.setting.startswith("independent") and args.trainable != "all":
        raise ValueError("Independent settings train the host after freezing the candidate")
    if args.method == "synthstrip" and args.trainable == "new" and not args.host_checkpoint:
        raise ValueError("SynthStrip new-only training requires a shared trained host; a frozen random affine head blocks diagnosis gradients")
    if args.setting == "original_frozen_stages" and (not args.host_checkpoint or args.coordination != "none"):
        raise ValueError("Frozen original stages require a trained host checkpoint and coordination none")
    if args.probe_budget < 1 or args.coordination_batch_size < 1:
        raise ValueError("Coordinator replay and probe budgets must be positive")
    if args.probe_modules is not None and args.coordination == "none":
        raise ValueError("Explicit gradient probes require taskforce coordination")
    if args.coordination == "taskforce" and args.taskforce_profile == "paper" and args.probe_modules is not None:
        raise ValueError("The paper core profile observes every trainable parameter; use legacy for sampled probes")
    from .training_control import TrainingBudget
    TrainingBudget(args.wall_seconds)
    if args.resume_gradient_audit_upgrade and (not args.resume or not args.verify_gradients):
        raise ValueError("Gradient audit upgrade requires a resumable checkpoint and gradient verification")
    if args.train_probe_size < 0:
        raise ValueError("Training probe size must be nonnegative")
    if args.taskforce_action_bound is not None:
        if args.coordination != "taskforce" or args.taskforce_profile != "paper":
            raise ValueError("Bounded actions require TaskForce paper core coordination")
        if not math.isfinite(args.taskforce_action_bound) or args.taskforce_action_bound <= 0:
            raise ValueError("Action bound must be finite and positive")
    if args.secondary_extraction:
        if args.setting != "joint" or args.trainable != "all":
            raise ValueError("Multi stage composition currently requires joint training of all modules")
        from .full_composition import composition_preflight
        composition_preflight(args)
    if args.setting == "independent_finetuned" and args.pretrain_epochs < 1:
        raise ValueError("The fine tuned comparator needs explicit standalone epochs")
    if args.method in ("voxelmorph", "lapirn") and args.setting == "independent_official" and args.host_checkpoint is None:
        raise ValueError("Dense official comparator requires a trained shared host checkpoint; random frozen affine stages are not a valid control")
    if args.host_checkpoint:
        if (not args.dataset or args.fold is None or args.host_dataset != args.dataset or args.host_fold != args.fold
                or not args.host_origin or not args.host_sha256):
            raise ValueError("Host checkpoint needs origin, hash and matching training dataset/fold")
    if args.method == "synthstrip":
        if args.adapter is None:
            raise ValueError("SynthStrip requires a validated generated adapter")
        check_code(args.adapter.read_text(encoding="utf-8"))
    elif args.adapter is not None:
        from .candidate_integration import check_adapter
        check_adapter(args.adapter.read_text(encoding='utf-8'), args.method)
    if args.method == "nnunet" and args.plans is None:
        raise ValueError("nnU-Net requires a real plans file")
    if args.eval_limit is not None and args.eval_limit < 1 or args.threads < 1:
        raise ValueError("Evaluation limit and thread count must be positive")
    if args.patience < 0:
        raise ValueError("Early stopping patience cannot be negative")
    if args.resume and args.resume.resolve().parent != args.output.resolve():
        raise ValueError("Resume in the same output directory to retain validation selection and history")
    if args.resume and args.resume.name != "last.pt":
        raise ValueError("Resume from last.pt; best.pt is reserved for validation selected evaluation")
    if args.resume and args.checkpoint_mode != "resume":
        raise ValueError("Weights only checkpoints cannot resume training; select checkpoint mode resume")
    for name in ("adapter", "weights", "plans", "resume", "host_checkpoint", "host_report", "secondary_extraction", "previous_checkpoint", "previous_report", "extraction_weights"):
        value = getattr(args, name)
        if value is not None and not value.is_file():
            raise ValueError("Missing file: " + name)
    if args.weights and (not args.weights_origin or not args.weights_sha256):
        raise ValueError("Official weights require origin and expected SHA256")
    if args.weights and fingerprint(args.weights) != args.weights_sha256:
        raise ValueError("Official checkpoint hash mismatch")
    if args.extraction_weights and (not args.extraction_weights_origin or not args.extraction_weights_sha256 or fingerprint(args.extraction_weights) != args.extraction_weights_sha256):
        raise ValueError("Composition extraction weights require origin and matching SHA256")
    if args.host_report and not args.host_checkpoint:
        raise ValueError("A host training report requires its checkpoint")
    host_evidence = trained_host_evidence(args) if args.host_checkpoint else None
    source = verify_original(args.source)
    repositories = {"synthstrip": "freesurfer_synthstrip", "voxelmorph": "reg_voxelmorph_master", "lapirn": "reg_lapirn", "nnunet": "dynamic-network-architectures"}
    repositories.update(REPOSITORIES)
    required = [repositories[args.method]] if args.method in repositories else []
    if args.secondary_extraction:
        required.append("freesurfer_synthstrip")
    candidate_sources = verify(sorted(set(required))) if required else []
    if getattr(args, 'prepared_data', False):
        if not args.paper_original or args.split_id or args.plans:
            raise ValueError('Prepared cohorts currently require the original paper pipeline and a numbered fold')
        from .prepared_data import prepared_preflight
        prepared = prepared_preflight(args.data, args.dataset, args.fold, cache_dir=args.data_cache)
        if any(args.output.resolve() == p.resolve() or p.resolve() in args.output.resolve().parents
               for p in (args.source, args.data)):
            raise ValueError('Output must be separate from source and data')
        return {**prepared, 'status': 'ready', 'source': source, 'candidate_sources': candidate_sources,
                'plan_provenance': None, 'host_training_evidence': host_evidence,
                'scope': 'Prepared cohort validation; not CUDA execution validation'}
    datasets = {split: OriginalDataset(args.data / f"adhd_{split}_sample.npy") for split in ("train", "val", "test")}
    ids = {split: set(str(v) for v in dataset.array["id"]) for split, dataset in datasets.items()}
    if any(len(ids[s]) != len(datasets[s]) for s in ids):
        raise ValueError("Duplicate subject ID within a split")
    if ids["train"] & ids["val"] or ids["train"] & ids["test"] or ids["val"] & ids["test"]:
        raise ValueError("Subject IDs overlap across splits")
    templates = ["template_img_orig_96.npy", "template_img_gm_mask_orig_96.npy", "template_img_aal_mask_orig_96.npy"]
    if any(not (args.data / name).is_file() for name in templates):
        raise ValueError("Required templates are missing")
    for name in templates:
        value = np.load(args.data / name, mmap_mode="r", allow_pickle=False)
        if value.shape != (96, 96, 96) or not np.isfinite(value).all():
            raise ValueError("Template must contain finite 96 cubed values: " + name)
    root = args.output.resolve()
    if any(root == p.resolve() or p.resolve() in root.parents for p in (args.source, args.data)):
        raise ValueError("Output must be separate from source and data")
    files = [args.data / f"adhd_{split}_sample.npy" for split in datasets] + [args.data / name for name in templates]
    if args.dataset == 'hcp':
        files += [args.data / f'tissue_valid_{split}.npy' for split in datasets]
    data_hashes = {path.name: fingerprint(path) for path in files}
    from .cohort_provenance import validate_cohort, validate_site
    cohort = (validate_site(args.data, args.dataset, args.split_id, data_hashes) if args.split_id else
              validate_cohort(args.data, args.dataset, args.fold, data_hashes))
    plan_provenance = None
    if args.method == "nnunet":
        from .nnunet_prepare import validate_plan_provenance
        plan_provenance = validate_plan_provenance(args.plans, data_hashes["adhd_train_sample.npy"], args.dataset, args.fold)
    return {"status": "ready", "scope": "Static resource checks; not CUDA execution validation", "source": source, "candidate_sources": candidate_sources,
            "splits": {key: len(value) for key, value in datasets.items()},
            "data_hashes": data_hashes, "plan_provenance": plan_provenance, "host_training_evidence": host_evidence, "cohort": cohort}


def configure_trainable(model, method, setting, trained_part, standalone=False):
    if not hasattr(model, '_native_frozen_names'):
        model._native_frozen_names = {name for name, parameter in model.named_parameters() if not parameter.requires_grad}
    candidate = METHODS[method]
    names = getattr(model, "candidate_modules", ()) or ((candidate,) if candidate else ())
    for name, parameter in model.named_parameters():
        is_new = any(name.startswith(prefix + ".") for prefix in names)
        enabled = is_new if standalone or trained_part == "new" else not is_new if trained_part == "host" or setting.startswith("independent") else True
        if setting == "original_frozen_stages":
            enabled = name.startswith("gnn_pred.")
        parameter.requires_grad_(enabled and name not in model._native_frozen_names)
    if not any(p.requires_grad for p in model.parameters()):
        raise ValueError("No trainable parameters in this configuration")


def detached_tree(value):
    import torch
    if isinstance(value, torch.Tensor):
        return value.detach()
    if isinstance(value, list):
        return [detached_tree(v) for v in value]
    if isinstance(value, tuple):
        return tuple(detached_tree(v) for v in value)
    return value


def train_mode(model):
    model.train()
    for module in model.children():
        if not any(parameter.requires_grad for parameter in module.parameters()):
            module.eval()


def configure_boundaries(model, method, setting, cut_extraction):
    handles = []
    def detach_candidate(module, inputs, output):
        for key in ("forward_grid", "inverse_grid", "velocity"):
            if hasattr(module, key):
                setattr(module, key, detached_tree(getattr(module, key)))
        return detached_tree(output)
    if setting.startswith("independent"):
        handles.append(getattr(model, METHODS[method]).register_forward_hook(detach_candidate))
    if setting == "original_frozen_stages":
        handles.extend(module.register_forward_hook(detach_candidate) for name, module in model.named_children() if name != "gnn_pred")
    if cut_extraction:
        handles.append(model.ext_net.register_forward_hook(lambda module, inputs, output: (detached_tree(output[0]), output[1])))
    return handles


def metrics_from_cases(cases):
    import numpy as np
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score
    labels, predictions, scores = ([row[key] for row in cases] for key in ("label", "prediction", "probability"))
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    result = {"accuracy": float(accuracy_score(labels, predictions)), "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
              "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
              "auc": float(roc_auc_score(labels, scores)) if len(set(labels)) == 2 else None,
              "sensitivity": float(tp / (tp + fn)) if tp + fn else None,
              "specificity": float(tn / (tn + fp)) if tn + fp else None}
    result.update(probability_mean=float(np.mean(scores)), probability_std=float(np.std(scores)),
                  predicted_positive_fraction=float(np.mean(predictions)), label_positive_fraction=float(np.mean(labels)))
    for key in ("brain_dice", "tissue_dice", "atlas_dice", "registration_dice", "reference_loss",
                "brain_jaccard", "tissue_jaccard", "atlas_jaccard", "registration_mi", "registration_cc"):
        if not all(key in row for row in cases):
            continue
        result[key] = float(np.mean([row[key] for row in cases]))
    for key in ("extraction_loss", "registration_loss", "segmentation_loss", "classification_loss"):
        if all(key in row for row in cases):
            result[key] = float(np.mean([row[key] for row in cases]))
        elif any(key in row for row in cases):
            raise ValueError("Incomplete validation component measurements: " + key)
    for key in cases[0]:
        if key.startswith("diagnostic_"):
            result[key] = float(np.mean([row[key] for row in cases]))
    return result


def original_losses(output, brain, label):
    from torch.nn import functional as F
    tissue = output[5] if isinstance(output[5], list) else [output[5]]
    target = output[6] if output[6].shape[1] == 4 else F.one_hot(output[6][:, 0].long(), num_classes=4).movedim(-1, 1)
    factors = [2. ** -index for index in range(len(tissue))]
    segmentation = sum(weight * F.cross_entropy(logits, F.interpolate(target.float(), size=logits.shape[2:], mode="nearest"))
                       for weight, logits in zip(factors, tissue)) / sum(factors)
    return {"extraction": F.binary_cross_entropy(output[1][-1], brain),
            "segmentation": segmentation,
            "classification": F.cross_entropy(output[-1], label)}


def atlas_class_indices(target, template):
    import torch
    if not torch.isfinite(target).all() or not torch.equal(target, target.round()):
        raise ValueError("AAL targets must contain finite integer labels")
    vocabulary = torch.unique(template, sorted=True)
    if len(vocabulary) != 117 or not torch.equal(vocabulary, vocabulary.round()):
        raise ValueError("The adaptive AAL head requires exactly 117 template labels")
    indices = torch.searchsorted(vocabulary, target.contiguous())
    valid = (indices < len(vocabulary)) & (vocabulary[indices.clamp_max(len(vocabulary) - 1)] == target)
    if not valid.all():
        raise ValueError("Subject AAL target contains labels outside the template vocabulary")
    return indices.squeeze(1)


def sample_tensors(row):
    import torch
    image, brain, tissue, atlas = [torch.tensor(row[i], dtype=torch.float32, device="cuda").reshape(1, 1, 96, 96, 96) for i in range(2, 6)]
    return image, brain, tissue, atlas, torch.tensor([int(row[1])], device="cuda")


def evaluate(model, dataset, templates, limit=None, output_dir=None, progress_callback=None):
    import numpy as np
    import torch
    from torch.nn import functional as F
    from model import GCC
    from utils import compute_label_dice_v2, f1_loss, jaccard_loss, compute_label_jaccard_v2, mutual_information, normalized_cross_correlation
    model.eval()
    cases = []
    with torch.no_grad():
        for index in range(min(len(dataset), limit or len(dataset))):
            row = dataset[index]
            image, brain, tissue, atlas, label = sample_tensors(row)
            output = model(templates[0], image, templates[1], templates[2], if_train=False)
            mask = torch.prod(torch.cat(output[1]), 0).unsqueeze(0)
            grid = getattr(model, "last_forward_grid", None)
            if grid is None:
                grid = F.affine_grid(output[3][-1], tissue.shape, align_corners=True)
            registered = F.grid_sample(tissue, grid, mode="nearest", align_corners=True)
            losses = original_losses(output, brain, label)
            tissue_logits = output[5][0] if isinstance(output[5], list) else output[5]
            from .reference_validity import validity_for
            valid = validity_for(dataset, index, tissue.device)
            tissue_prediction, tissue_reference = tissue_logits.argmax(1), tissue
            registration_reference = templates[1]
            if valid is not None:
                tissue_prediction = tissue_prediction * valid[:, 0]
                tissue_reference = tissue * valid
                registered_valid = F.grid_sample(valid.float(), grid, mode='nearest', align_corners=True) > .5
                registration_reference = templates[1] * registered_valid
                registered = registered * registered_valid
            registration_loss = GCC()(output[2][-1], templates[0])
            reference = losses["extraction"] + losses["segmentation"] + losses["classification"] + getattr(model, "paper_registration_weight", .1) * registration_loss
            case = {"id": str(row[0]), "label": int(label.item()), "prediction": int(output[-1].argmax(1).item()),
                    "probability": float(output[-1].softmax(1)[0, 1]), "reference_loss": float(reference),
                    "brain_dice": float(f1_loss(mask, brain)), "tissue_dice": float(compute_label_dice_v2(tissue_prediction, tissue_reference, "gm")),
                    "atlas_dice": float(compute_label_dice_v2(output[8], atlas, "aal")),
                    "registration_dice": float(compute_label_dice_v2(registration_reference, registered, "gm"))}
            case.update({name + "_loss": float(loss) for name, loss in losses.items()})
            case.update(brain_jaccard=float(jaccard_loss(mask, brain)),
                        tissue_jaccard=float(compute_label_jaccard_v2(tissue_prediction, tissue_reference, "gm")),
                        atlas_jaccard=float(compute_label_jaccard_v2(output[8], atlas, "aal")),
                        registration_mi=float(mutual_information(output[2][-1], templates[0])),
                        registration_cc=float(normalized_cross_correlation(output[2][-1], templates[0])))
            case["registration_loss"] = float(registration_loss)
            if getattr(model, "paper_original", False):
                target_labels = output[6].argmax(1)
                if valid is not None:
                    target_labels = target_labels * valid[:, 0]
                foreground = tissue[:, 0] > 0
                subject_ce = F.cross_entropy(tissue_logits, tissue[:, 0].long(), reduction="none")
                outside = (model.last_inverse_grid.abs() > 1).any(-1)
                case.update(diagnostic_target_subject_dice=float(compute_label_dice_v2(target_labels, tissue_reference, "gm")),
                            diagnostic_target_foreground_fraction=float((target_labels > 0).float().mean()),
                            diagnostic_subject_foreground_ce=float(subject_ce[foreground].mean()),
                            diagnostic_foreground_outside_fraction=float(outside[foreground].float().mean()),
                            diagnostic_affine_determinant=float(torch.det(output[3][-1][:, :, :3]).mean()))
                for label_index in range(1, 4):
                    prediction = tissue_prediction == label_index
                    reference_mask = tissue_reference[:, 0] == label_index
                    intersection = (prediction & reference_mask).sum()
                    case[f"diagnostic_tissue_{label_index}_dice"] = float((2 * intersection + 1e-5) / (prediction.sum() + reference_mask.sum() + 1e-5))
            if any(not torch.isfinite(torch.tensor(v)) for k, v in case.items() if k != "id"):
                raise ValueError("Nonfinite evaluation metrics")
            if output_dir is not None:
                destination = Path(output_dir) / f"case_{index:05d}"
                destination.mkdir(parents=True, exist_ok=True)
                for name, prediction, reference in (("brain", mask[0, 0] >= .5, brain[0, 0]),
                                                     ("tissue", tissue_logits.argmax(1)[0], tissue[0, 0]),
                                                     ("atlas", output[8][0, 0], atlas[0, 0])):
                    np.save(destination / f"{name}_prediction.npy", prediction.cpu().numpy())
                    np.save(destination / f"{name}_reference.npy", reference.cpu().numpy())
                case["prediction_directory"] = str(destination.resolve())
            cases.append(case)
            if progress_callback is not None and ((index + 1) % 8 == 0 or index + 1 == min(len(dataset), limit or len(dataset))):
                progress_callback(index + 1, min(len(dataset), limit or len(dataset)))
    return {"sample_count": len(cases), "full_split_count": len(dataset), "metrics": metrics_from_cases(cases), "cases": cases}


def rng_state():
    import numpy as np
    import torch
    numpy = np.random.get_state()
    return {"python": random.getstate(), "numpy": [numpy[0], numpy[1].tolist(), numpy[2], numpy[3], numpy[4]],
            "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()}


def restore_rng(value):
    import numpy as np
    import torch
    random.setstate(value["python"])
    numpy = value["numpy"]
    np.random.set_state((numpy[0], np.array(numpy[1], dtype=np.uint32), *numpy[2:]))
    torch.set_rng_state(value["torch"])
    torch.cuda.set_rng_state_all(value["cuda"])


def task_weights(config, method, scale):
    weights = {"extraction": config["lambda_ext"], "registration": config["lambda_reg"],
               "segmentation": config["lambda_seg"], "classification": config["lambda_cls"]}
    task = {"synthstrip": "extraction", "voxelmorph": "registration", "lapirn": "registration", "nnunet": "segmentation"}.get(method)
    if task:
        weights[task] *= scale
    return weights


def checkpoint_state(model, optimizer, progress, identity, team=None, evaluation_only=False, weights_only=False):
    state = {"model": model.state_dict(), "progress": copy.deepcopy(progress), "identity": identity,
             "checkpoint_kind": "evaluation_weights_only" if weights_only else "evaluation" if evaluation_only else "resume"}
    if not (evaluation_only or weights_only):
        state.update(optimizer=optimizer.state_dict(), rng=rng_state(), coordination=team.state_dict() if team else None)
    return state


def committed_update_trace(path, steps, size=None):
    path = Path(path)
    available = path.stat().st_size if path.is_file() else 0
    size = available if size is None else size
    if type(size) is not int or not 0 <= size <= available:
        raise ValueError("Committed update trace is missing or truncated")
    checksum, observed, remaining = hashlib.sha256(), 0, size
    if size:
        with path.open("rb") as stream:
            while remaining:
                line = stream.readline(min(remaining, 8 * 1024 ** 2 + 1))
                if not line or len(line) > 8 * 1024 ** 2:
                    raise ValueError("Invalid update trace line")
                remaining -= len(line)
                checksum.update(line)
                event = json.loads(line)
                if not isinstance(event, dict):
                    raise ValueError("Update trace entries must be objects")
                if "step" in event:
                    observed += 1
                    if type(event["step"]) is not int or event["step"] != observed:
                        raise ValueError("The committed update trace does not match checkpoint progress")
    if observed != steps:
        raise ValueError("The committed update trace does not match checkpoint progress")
    return {"bytes": size, "sha256": checksum.hexdigest()}


def validate_report_selection(report, progress):
    metric = progress["selection_metric"]
    selection, history = report["selection"], report["history"]
    if selection.get("metric") != metric or [row.get("epoch") for row in history] != list(range(1, len(history) + 1)):
        raise ValueError("Checkpoint validation history or selection metric is inconsistent")
    if math.isfinite(progress["best_loss"]):
        if not history:
            raise ValueError("Selected checkpoint lacks committed validation history")
        chosen = min(history, key=lambda row: selection_value(row["validation"], metric))
        if (selection_value(chosen["validation"], metric) != progress["best_loss"]
                or chosen["epoch"] != progress["best_epoch"] or selection.get("best_epoch") != progress["best_epoch"]
                or selection.get("best_value") != progress["best_loss"] or report.get("best_validation") != chosen["validation"]):
            raise ValueError("Checkpoint validation selection disagrees with committed history")
    elif history or report.get("best_validation") is not None or selection.get("best_epoch") is not None or selection.get("best_value") is not None:
        raise ValueError("Unselected checkpoint cannot retain validation results from later attempts")


def capture_report_state(report, folder, progress, seconds):
    path = Path(folder) / "updates.jsonl"
    trace = committed_update_trace(path, progress["steps"])
    validate_report_selection(report, progress)
    gradient = report["gradient_verification"]
    if gradient["enabled"] and gradient["verified_steps"] != progress["steps"]:
        raise ValueError("Gradient verification count differs from checkpoint updates")
    selected = math.isfinite(progress["best_loss"])
    best = Path(folder) / "best.pt"
    if selected and not best.is_file():
        raise ValueError("The selected checkpoint is missing while saving resume state")
    fields = {key: copy.deepcopy(report[key]) for key in ("history", "best_validation", "selection", "gradient_verification") if key in report}
    return {"version": 1, "steps": progress["steps"], "pretrain_steps": progress["pretrain_steps"], "report": fields,
            "train_seconds": seconds, "updates": trace,
            "best_checkpoint_sha256": fingerprint(best) if selected else None}


def restore_report_state(checkpoint, report, folder):
    folder = Path(folder)
    snapshot = checkpoint.get("report_state")
    progress = checkpoint["progress"]
    if (not isinstance(snapshot, dict) or snapshot.get("version") != 1 or snapshot.get("steps") != progress["steps"]
            or snapshot.get("pretrain_steps") != progress["pretrain_steps"]):
        raise ValueError("Resume requires checkpoint-bound report and update trace state; an unbound historical report is insufficient")
    path = folder / "updates.jsonl"
    available = path.stat().st_size if path.is_file() else 0
    size = snapshot["updates"]["bytes"]
    if committed_update_trace(path, progress["steps"], size) != snapshot["updates"]:
        raise ValueError("Committed update trace changed or is missing")
    saved = snapshot["report"]
    validate_report_selection(saved, progress)
    if type(snapshot["train_seconds"]) not in (int, float) or not math.isfinite(snapshot["train_seconds"]) or snapshot["train_seconds"] < 0:
        raise ValueError("Saved training time is invalid")
    gradient = saved["gradient_verification"]
    if gradient["enabled"] and gradient["verified_steps"] != progress["steps"]:
        raise ValueError("Saved gradient verification count differs from checkpoint progress")
    best = folder / "best.pt"
    checksum = snapshot.get("best_checkpoint_sha256")
    if math.isfinite(progress["best_loss"]):
        if not checksum or not best.is_file() or fingerprint(best) != checksum:
            raise ValueError("The validation selected checkpoint changed after last.pt; restore its retained original before resuming")
    elif checksum is not None:
        raise ValueError("Resume snapshot has a selected model without a validation selection")
    archive = folder / "resume_archive" / uuid.uuid4().hex
    archive.mkdir(parents=True)
    recorded_seconds = snapshot["train_seconds"]
    if (folder / "report.json").is_file():
        shutil.copy2(folder / "report.json", archive / "report.json")
        try:
            previous = json.loads((folder / "report.json").read_text(encoding="utf-8"))
            seconds = previous.get("train_seconds")
            if type(seconds) in (int, float) and math.isfinite(seconds):
                recorded_seconds = max(recorded_seconds, seconds)
        except (ValueError, TypeError):
            pass
    if available != size:
        shutil.copy2(path, archive / "updates.jsonl")
        temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
        with path.open("rb") as source, temporary.open("wb") as target:
            remaining = size
            while remaining:
                chunk = source.read(min(remaining, 1024 ** 2))
                if not chunk:
                    raise ValueError("Update trace changed during prefix restoration")
                target.write(chunk)
                remaining -= len(chunk)
        temporary.replace(path)
    if checksum is None and best.is_file():
        best.replace(archive / "best.pt")
    if (folder / "test.json").is_file():
        (folder / "test.json").replace(archive / "test.json")
    for key in ("history", "best_validation", "selection", "gradient_verification"):
        report.pop(key, None)
    report.update(copy.deepcopy(saved))
    report["resume"] = {"checkpoint_step": progress["steps"], "committed_updates_restored": progress["steps"],
                        "archived_uncommitted_bytes": available - size, "archive": str(archive),
                        "checkpoint_train_seconds": snapshot["train_seconds"],
                        "retained_attempt_seconds": recorded_seconds - snapshot["train_seconds"]}
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"event": "resume", "checkpoint_step": progress["steps"],
                                 "note": "Checkpoint-bound history restored; later attempts retained in resume_archive"}) + "\n")
    return recorded_seconds


def check_checkpoint_space(folder, state):
    import torch
    def tensor_bytes(value):
        if isinstance(value, torch.Tensor):
            return value.numel() * value.element_size()
        if isinstance(value, dict):
            return sum(tensor_bytes(item) for item in value.values())
        if isinstance(value, (tuple, list)):
            return sum(tensor_bytes(item) for item in value)
        return 0
    required = int(1.1 * tensor_bytes(state)) + 64 * 1024 ** 2
    available = shutil.disk_usage(folder).free
    if available < required + 1024 ** 3:
        raise OSError(f"Checkpoint requires approximately {required / 1024 ** 3:.2f} GiB plus a 1 GiB reserve; {available / 1024 ** 3:.2f} GiB free. Existing results were retained.")


def write_checkpoint(path, state, previous=None):
    import torch
    path = Path(path)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    weights = state["checkpoint_kind"] == "evaluation_weights_only"
    same = (weights and previous and previous["path"] != path and previous["path"].is_file()
            and previous["progress"] == state["progress"] and previous["identity"] == state["identity"])
    if same:
        try:
            os.link(previous["path"], temporary)
        except OSError:
            pass
        else:
            temporary.replace(path)
            return "hardlink"
    check_checkpoint_space(path.parent, state)
    torch.save(state, temporary)
    temporary.replace(path)
    return "serialized"


def gradient_statistics(gradients):
    import torch
    gradients = list(gradients)
    present = [value.detach() for value in gradients if value is not None]
    finite = all(bool(torch.isfinite(value).all()) for value in present)
    count = sum(int(torch.count_nonzero(value)) for value in present)
    return {"tensor_count": len(gradients), "observed_tensors": len(present), "nonzero_elements": count,
            "finite": finite, "nonzero": count > 0, "l1": sum(float(value.abs().sum()) for value in present) if finite else None}


def parameter_probe(parameter, limit=1024):
    import torch
    count = min(limit, parameter.numel())
    indices = torch.arange(count, dtype=torch.long, device=parameter.device) * (parameter.numel() - 1) // max(count - 1, 1)
    gradient = parameter.grad.detach().reshape(-1)
    indices = indices[gradient[indices] != 0]
    if not len(indices):
        indices = gradient.abs().argmax().reshape(1)
    return indices, parameter.detach().reshape(-1)[indices].clone()


def normalized_ce_probe(loss, logits, label, inputs):
    """Measure the exact CE gradient direction when its magnitude underflows."""
    import torch
    if logits is None or label is None or logits.ndim != 2 or logits.shape[0] != 1 or logits.shape[1] < 2:
        return None
    if not logits.requires_grad or not torch.isfinite(logits).all() or not 0 <= float(loss.detach()) <= 1e-7:
        return None
    node = loss.grad_fn
    if node is None or not type(node).__name__.startswith("NllLossBackward"):
        return None
    logsoftmax = node.next_functions[0][0]
    if (not type(logsoftmax).__name__.startswith("LogSoftmaxBackward")
            or logsoftmax.next_functions[0][0] is not torch.autograd.graph.get_gradient_edge(logits).node):
        return None
    target = int(label.reshape(-1)[0])
    if not 0 <= target < logits.shape[1] or int(logits.detach().argmax(1)[0]) != target:
        return None
    values = logits.detach().double()[0]
    mask = torch.arange(len(values), device=values.device) != target
    log_ratio = torch.logsumexp(values[mask], 0) - values[target]
    log_probability = -torch.nn.functional.softplus(-log_ratio)
    if float(log_probability) > math.log(1e-12):
        return None
    native = torch.autograd.grad(loss, logits, retain_graph=True, allow_unused=True)[0]
    if native is None or not torch.isfinite(native).all() or float(native.abs().max()) > 1e-12:
        return None
    seed = torch.zeros_like(logits)
    seed[0, mask] = torch.softmax(values[mask], 0).to(logits.dtype)
    seed[0, target] = -1
    gradients = torch.autograd.grad(logits, inputs, grad_outputs=seed, retain_graph=True, allow_unused=True)
    return gradients, {"method": "normalized_ce_vjp", "kind": "classification", "loss_value": float(loss.detach()),
                       "log_error_probability": float(log_probability), "direct_ce_graph": True,
                       "scope": "diagnostic_only; optimizer gradients unchanged"}


def classification_gradient_paths(model, loss, method, required, image=None, logits=None, label=None):
    import torch
    names = getattr(model, "candidate_modules", ()) or ((METHODS[method],) if METHODS[method] else ())
    groups = {name: [parameter for parameter in getattr(model, name).parameters() if parameter.requires_grad] for name in names}
    parameters = [parameter for group in groups.values() for parameter in group]
    inputs = parameters + ([image] if image is not None and image.requires_grad else [])
    gradients = torch.autograd.grad(loss, inputs, retain_graph=True, allow_unused=True) if inputs and loss.requires_grad else [None] * len(inputs)
    result, offset = {}, 0
    for name in names:
        count = len(groups[name])
        auxiliary = method == "nnunet" and name == "seg_net"
        result[name] = {**gradient_statistics(gradients[offset:offset + count]), "required": required and not auxiliary,
                        "parameter_names": [key for key, parameter in getattr(model, name).named_parameters() if parameter.requires_grad],
                        "expected_absent": auxiliary,
                        "reason": "The tissue prediction head is supervised by tissue loss; diagnosis does not consume its logits" if auxiliary else None}
        offset += count
    loss_value = float(loss.detach())
    input_gradient = gradients[-1] if image is not None and image.requires_grad else None
    input_path = {**gradient_statistics([input_gradient]), "required": required and method != "nnunet"}
    zero_paths = [name for name, value in result.items() if value["required"] and value["finite"] and not value["nonzero"]
                  and value["tensor_count"] > 0 and value["observed_tensors"] == value["tensor_count"]]
    present = [gradient for gradient in gradients if gradient is not None]
    if ((zero_paths or (input_path["required"] and input_gradient is not None and not input_path["nonzero"])) and 0 <= loss_value <= 1e-7 and present
            and all(bool(torch.isfinite(g).all()) and float(g.detach().abs().max()) <= 1e-12 for g in present)):
        scaled = torch.autograd.grad(loss * 1e20, inputs, retain_graph=True, allow_unused=True)
        offset = 0
        for name in names:
            count = len(groups[name])
            if name in zero_paths:
                result[name]["underflow_probe"] = {**gradient_statistics(scaled[offset:offset + count]),
                                                    "scale": 1e20, "loss_value": loss_value,
                                                    "scope": "diagnostic_only; optimizer gradients unchanged"}
            offset += count
        if image is not None and image.requires_grad and not input_path["nonzero"]:
            input_path["underflow_probe"] = {**gradient_statistics([scaled[-1]]), "scale": 1e20,
                                             "loss_value": loss_value, "scope": "diagnostic_only; optimizer gradients unchanged"}
    unresolved = any(value["required"] and not classification_path_valid(value) for value in result.values())
    unresolved = unresolved or (input_path["required"] and not classification_path_valid(input_path))
    direction = normalized_ce_probe(loss, logits, label, inputs) if unresolved else None
    if direction is not None:
        gradients_scaled, evidence = direction
        offset = 0
        for name, group in groups.items():
            if not classification_path_valid(result[name]):
                result[name]["direction_probe"] = {**gradient_statistics(gradients_scaled[offset:offset + len(group)]), **evidence}
            offset += len(group)
        if image is not None and image.requires_grad and not classification_path_valid(input_path):
            input_path["direction_probe"] = {**gradient_statistics([gradients_scaled[-1]]), **evidence}
    return {"candidates": result, "input": input_path}


def probe_total_underflow(model, total, classification_loss, record):
    """Verify zero gradients in classification-only modules on the same graph."""
    import torch
    if classification_loss is None or not 0 <= float(classification_loss.detach()) <= 1e-7:
        return
    groups = {}
    for name in ("feature_net", "gnn_pred"):
        value = record["total_to_candidates"].get(name)
        path = record["classification_to_candidates"].get(name, {})
        if (value and value["finite"] and not value["nonzero"] and value["tensor_count"] > 0
                and value["observed_tensors"] == value["tensor_count"]
                and path.get("finite") and path.get("l1") is not None and path["l1"] <= 1e-12
                and classification_path_valid(path)):
            groups[name] = [p for p in getattr(model, name).parameters() if p.requires_grad]
    if not groups:
        return
    parameters = [p for group in groups.values() for p in group]
    gradients = torch.autograd.grad(total * 1e20, parameters, retain_graph=True, allow_unused=True)
    offset = 0
    for name, group in groups.items():
        record["total_to_candidates"][name]["underflow_probe"] = {
            **gradient_statistics(gradients[offset:offset + len(group)]), "scale": 1e20,
            "loss_value": float(classification_loss.detach()), "scope": "diagnostic_only; optimizer gradients unchanged"}
        offset += len(group)
    if getattr(model, "paper_original", False):
        coefficient = torch.autograd.grad(total, classification_loss, retain_graph=True, allow_unused=True)[0]
        if coefficient is not None and torch.isfinite(coefficient) and float(coefficient) > 0:
            for name in groups:
                direction = record["classification_to_candidates"][name].get("direction_probe")
                if direction and not classification_path_valid(record["total_to_candidates"][name]):
                    record["total_to_candidates"][name]["direction_probe"] = {
                        **direction, "kind": "weighted_total", "objective_coefficient": float(coefficient)}


def track_gradient_health(record, state, step, limit=8):
    """Bound automatic recovery and require native gradients to return."""
    paths = {**record["classification_to_candidates"],
             **{name + ":total": value for name, value in record["total_to_candidates"].items()}}
    if record.get("classification_to_input"):
        paths["classification_to_input"] = record["classification_to_input"]
    streaks = state.setdefault("underflow_streaks", {})
    recovered = []
    for name, value in paths.items():
        rescued = not value["nonzero"] and classification_path_valid(value)
        streaks[name] = streaks.get(name, 0) + 1 if rescued else 0
        if streaks[name] > limit:
            raise ValueError("Persistent numerical underflow requires diagnosis: " + name)
        if rescued:
            recovered.append(name)
    if recovered:
        state["recovery_count"] = state.get("recovery_count", 0) + 1
        state["last_recovery"] = {"step": step, "paths": recovered, "action": "scaled_same_graph_verification",
                                  "optimizer_modified": False}
    record["health"] = {"recovered_paths": recovered, "consecutive_limit": limit,
                        "recovery_count": state.get("recovery_count", 0)}


def classification_gradients(model, loss, method, required):
    return classification_gradient_paths(model, loss, method, required)["candidates"]


def total_candidate_gradients(model, method):
    names = getattr(model, "candidate_modules", ()) or ((METHODS[method],) if METHODS[method] else ())
    return {name: gradient_statistics(parameter.grad for parameter in getattr(model, name).parameters() if parameter.requires_grad)
            for name in names}


def candidate_export_core(model, method):
    from .candidate_integration import GeneratedCore
    if method not in ("synthstrip", "voxelmorph", "lapirn", "nnunet"):
        raise ValueError("Standalone exports require a supported native candidate core")
    candidate = getattr(model, METHODS[method])
    core = getattr(candidate, "core", candidate)
    while isinstance(core, GeneratedCore):
        core = core.core
    return core


def empty_gradient_warmup():
    return {"status": "not_needed", "module": None, "first_step": None, "confirmed_step": None,
            "reason": None, "initialization": None}


def affine_encoder_evidence(encoder, head):
    import ast
    from types import CodeType
    from .paths import CATALOG

    def code_hash(code):
        constants = [code_hash(value) if isinstance(value, CodeType) else repr(value) for value in code.co_consts]
        values = (code.co_code.hex(), code.co_names, code.co_varnames, code.co_argcount, code.co_kwonlyargcount,
                  code.co_posonlyargcount, code.co_flags, constants)
        return hashlib.sha256(json.dumps(values).encode()).hexdigest()

    cls = type(encoder)
    if cls.__name__ != "encoder" or encoder.fc_loc[2] is not head:
        return None
    forward, constructor = getattr(cls.forward, "__code__", None), getattr(cls.__init__, "__code__", None)
    if forward is None or constructor is None:
        return None
    path = Path(forward.co_filename)
    if not path.is_file() or Path(constructor.co_filename).resolve() != path.resolve():
        return None
    source = path.read_bytes().replace(b"\r\n", b"\n")
    checksum = hashlib.sha256(source).hexdigest()
    manifest = json.loads((CATALOG / "sources.json").read_text(encoding="utf-8"))
    repository = next((entry for entry in manifest["repositories"] if entry["directory"] in {"reg_unibrain", "reg_ernet"}
                       and any(item["path"] == "model.py" and item["sha256"] == checksum for item in entry["files"])), None)
    if repository is None:
        return None
    definition = next(node for node in ast.parse(source.decode("utf-8-sig")).body if isinstance(node, ast.ClassDef) and node.name == "encoder")
    compiled = compile(ast.Module(body=[definition], type_ignores=[]), str(path), "exec", dont_inherit=True)
    class_code = next(value for value in compiled.co_consts if isinstance(value, CodeType) and value.co_name == "encoder")
    methods = {value.co_name: value for value in class_code.co_consts if isinstance(value, CodeType)}
    if code_hash(forward) != code_hash(methods["forward"]) or code_hash(constructor) != code_hash(methods["__init__"]):
        return None
    return {"class_name": "encoder", "repository": repository["repository"], "commit": repository["commit"],
            "source_file": "model.py", "source_sha256": checksum, "head_object_verified": True,
            "forward_code_sha256": code_hash(forward), "constructor_code_sha256": code_hash(constructor)}


def affine_initialization_evidence(model):
    import torch
    modules = dict(model.named_modules())
    for path in ("reg_net.affine.fc_loc.2", "reg_net.core.affine.fc_loc.2"):
        head = modules.get(path)
        if not isinstance(head, torch.nn.Linear) or head.weight.shape != (12, 128) or head.bias is None:
            continue
        encoder = modules[path.removesuffix(".fc_loc.2")]
        source = affine_encoder_evidence(encoder, head)
        if source is None:
            continue
        identity = torch.eye(3, 4, dtype=head.bias.dtype, device=head.bias.device).flatten()
        if (not head.weight.requires_grad or not head.bias.requires_grad or torch.count_nonzero(head.weight)
                or not torch.equal(head.bias.detach(), identity)):
            continue
        gradients = gradient_statistics((head.weight.grad, head.bias.grad))
        weight_gradient = gradient_statistics((head.weight.grad,))
        if not (gradients["finite"] and gradients["observed_tensors"] == 2 and weight_gradient["nonzero"]):
            continue
        return {"head_path": path, "weight_shape": list(head.weight.shape), "bias_shape": list(head.bias.shape),
                "zero_weight": True, "identity_bias": True, "head_trainable": True,
                "head_total_gradient": gradients, "head_weight_gradient": weight_gradient,
                "encoder_source": source, "weight_nonzero_after_update": False}
    return None


def classification_path_valid(value):
    if not value["finite"]:
        return False
    if value["nonzero"]:
        return True
    probe = value.get("underflow_probe", {})
    count = value["tensor_count"]
    scaled_valid = (count > 0 and value["observed_tensors"] == count and probe.get("tensor_count") == count
            and probe.get("observed_tensors") == count and probe.get("finite") is True and probe.get("nonzero") is True
            and probe.get("scale") == 1e20 and 0 <= probe.get("loss_value", -1) <= 1e-7)
    direction = value.get("direction_probe", {})
    direction_valid = (count > 0 and value["observed_tensors"] == count and direction.get("tensor_count") == count
                       and direction.get("observed_tensors") == count and direction.get("finite") is True
                       and direction.get("nonzero") is True and direction.get("method") == "normalized_ce_vjp"
                       and direction.get("direct_ce_graph") is True and 0 <= direction.get("loss_value", -1) <= 1e-7
                       and direction.get("log_error_probability", 0) <= math.log(1e-12)
                       and (direction.get("kind") == "classification" or (direction.get("kind") == "weighted_total"
                            and 0 < direction.get("objective_coefficient", 0) < math.inf)))
    return scaled_valid or direction_valid


def check_gradient_paths(model, record, step, budget, warmup):
    candidates = record["classification_to_candidates"]
    record["numerical_underflow_modules"] = [name for name, value in candidates.items()
                                              if not value["nonzero"] and classification_path_valid(value)]
    failed = [name for name, value in candidates.items()
              if value["required"] and not classification_path_valid(value)]
    input_path = record["classification_to_input"]
    if input_path and input_path["required"] and not classification_path_valid(input_path):
        failed.append("classification_to_input")
    if record["input_required"]:
        if not (record["total_to_input"]["finite"] and record["total_to_input"]["nonzero"]):
            failed.append("input")
        failed.extend(name + ":total" for name, value in record["total_to_candidates"].items()
                      if not classification_path_valid(value))
    if warmup["status"] in {"pending", "confirmed"}:
        expected = warmup["initialization"]
        observed = candidates.get("ext_net", {})
        if (observed.get("tensor_count") != expected["extraction_tensor_count"]
                or observed.get("observed_tensors") != expected["extraction_tensor_count"]
                or observed.get("parameter_names") != expected["extraction_parameter_names"]):
            failed.append("ext_net:incomplete_warmup_path")
    if warmup["status"] == "pending":
        if step != warmup["first_step"] or not candidates.get("ext_net", {}).get("nonzero"):
            failed.append("ext_net:warmup_unconfirmed")
        if not failed:
            head = model.get_submodule(warmup["initialization"]["head_path"])
            if (not warmup["initialization"]["weight_nonzero_after_update"]
                    or not bool(head.weight.detach().isfinite().all()) or not bool(head.weight.detach().count_nonzero())):
                failed.append("affine_head:warmup_unconfirmed")
            else:
                warmup.update(status="confirmed", confirmed_step=step + 1)
    elif failed == ["ext_net"] and warmup["status"] == "not_needed" and step == 0 and budget >= 2:
        value = candidates["ext_net"]
        observed = value["tensor_count"] > 0 and value["observed_tensors"] == value["tensor_count"]
        evidence = affine_initialization_evidence(model) if observed and value["finite"] else None
        if evidence is not None:
            evidence.update(extraction_tensor_count=value["tensor_count"], extraction_parameter_names=value["parameter_names"])
            warmup.update(status="pending", module="ext_net", first_step=1, confirmed_step=None,
                          reason="zero_initialized_affine_head", initialization=evidence)
            failed.clear()
    record["warmup"] = copy.deepcopy(warmup)
    if failed:
        raise ValueError("Required gradient paths failed: " + ", ".join(failed))


def record_warmup_update(model, warmup, record):
    import torch
    if warmup["status"] == "pending":
        weight = model.get_submodule(warmup["initialization"]["head_path"]).weight.detach()
        changed = bool(torch.isfinite(weight).all() and torch.count_nonzero(weight))
        warmup["initialization"]["weight_nonzero_after_update"] = changed
        if not changed:
            record["warmup"] = copy.deepcopy(warmup)
            raise ValueError("The zero initialized affine head did not change after its warmup update")
    record["warmup"] = copy.deepcopy(warmup)


def require_confirmed_warmup(warmup):
    if warmup["status"] == "pending":
        raise ValueError("Extraction gradient warmup remains pending; a second verified update is required")


def train(args):
    from .training_control import TrainingBudget
    with TrainingBudget(args.wall_seconds) as budget:
        return _train(args, budget)


def _train(args, budget):
    import numpy as np
    import torch
    from .data import OriginalDataset
    from .full_model import build_full_model
    from .full_replacement_worker import available_gpu, selected_device
    from .taskforce import TASKS
    from .taskforce_paper import make_team, policy_parameters
    from .training_control import normalize_template, training_probe_indices

    from .training_stability import check_training_loss, stable_probe, qualify_probe, upgrade_identity, retained_copy

    model_gradient_clip = resolve_model_gradient_clip(args)
    anchored = args.taskforce_gradient_normalization == "anchored"
    if not 0 <= args.coordination_bootstrap_epochs <= 3 or (args.coordination_bootstrap_epochs and not anchored):
        raise ValueError('At most three bootstrap epochs are supported for fresh anchored training')
    paired_reward = args.coordination_reward == 'classification_advantage'
    cross_subject = paired_reward or args.coordination_reward == 'cross_subject'
    if cross_subject and (not anchored or args.coordination != 'taskforce'):
        raise ValueError('Cross-subject reward requires the anchored coordinator')
    if args.resume_reward_upgrade and (not cross_subject or not args.resume):
        raise ValueError('Reward migration requires a checkpoint and cross-subject coordination')
    if anchored and (not args.paper_original or args.method != "original" or args.setting != "original"):
        raise ValueError("Anchored matched rewards currently require the original full paper pipeline")
    if args.resume_coordination_upgrade and (not args.resume or not anchored):
        raise ValueError("Coordinator migration requires an anchored resume")
    if args.resume_stability_upgrade and (not args.resume or args.taskforce_gradient_normalization != "bounded_l2" or args.coordination != "taskforce" or args.taskforce_action_bound is None or not args.verify_gradients):
        raise ValueError("Stability migration requires a verified bounded TaskForce continuation")
    if args.taskforce_gradient_normalization in ("bounded_l2", "anchored") and (args.coordination != "taskforce" or args.taskforce_profile != "paper" or args.taskforce_action_bound is None or not args.verify_gradients or args.train_probe_size < 2):
        raise ValueError("Stabilized coordination requires bounded actions, gradient checks and a training probe")
    audit = preflight(args)
    if args.preflight:
        return audit
    device = selected_device(args.gpu)
    gpu = available_gpu(device)
    os.environ["CUDA_VISIBLE_DEVICES"] = device
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    if args.output.exists() and not args.resume:
        raise ValueError("Output exists; use a new directory or an explicit resume checkpoint")
    args.output.mkdir(parents=True, exist_ok=True)
    settings = {k: str(v.resolve()) if isinstance(v, Path) else v for k, v in vars(args).items()}
    settings['model_gradient_clip'] = model_gradient_clip
    identity = {k: settings[k] for k in ("method", "setting", "initialization", "seed", "epochs", "pretrain_epochs", "trainable", "cut_extraction", "loss_scale", "regularization", "dataset", "fold", "split_id", "weights_origin", "connect_paths", "cut_boundary", "repair_strategy", "undo_repair", "patience", "coordination", "coordination_batch_size", "probe_budget", "probe_modules", "verify_gradients", "checkpoint_mode")}
    identity["selection_metric"] = args.selection_metric
    identity['model_gradient_clip'] = model_gradient_clip
    identity.update(template_normalization=args.template_normalization, train_probe_size=args.train_probe_size)
    if args.coordination == "taskforce":
        identity.update(taskforce_profile=args.taskforce_profile, taskforce_gradient_normalization=args.taskforce_gradient_normalization)
        identity["taskforce_action_bound"] = args.taskforce_action_bound
    if getattr(args, "paper_original", False):
        identity["paper_original"] = True
        identity["paper_registration_weight"] = args.paper_registration_weight
        identity["paper_implementation"] = hashlib.sha256(Path(__file__).with_name("paper_original.py").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    identity.update(data_hashes=audit["data_hashes"], adapter_hash=fingerprint(args.adapter) if args.adapter else None,
                    weights_hash=fingerprint(args.weights) if args.weights else None, plans_hash=fingerprint(args.plans) if args.plans else None,
                    host_hash=fingerprint(args.host_checkpoint) if args.host_checkpoint else None,
                    host_report_hash=fingerprint(args.host_report) if args.host_report else None,
                    plans_provenance_hash=audit["plan_provenance"]["sidecar_sha256"] if audit["plan_provenance"] else None)
    identity["composition"] = {"mode": args.composition_mode, **{key: fingerprint(getattr(args, key)) if getattr(args, key) else None
                                                                   for key in ("secondary_extraction", "previous_checkpoint", "previous_report", "extraction_weights")}}
    identity["implementation_hashes"] = {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                                          for name in ("replacement_training.py", "full_model.py", "full_candidates.py", "full_connectivity.py", "full_composition.py", "full_extended.py", "full_preprocessing.py", "full_anatomy_candidates.py", "full_graph_candidates.py", "taskforce.py", "cohort_provenance.py", "candidate_integration.py", "full_replacement.py", "sources.py", "site_training.py", "training_control.py")}
    identity["source"] = audit["source"]
    normalization = getattr(args, 'registration_normalization', 'stored')
    if normalization != 'stored':
        if not args.paper_original:
            raise ValueError('Per-image registration normalization requires the full paper model')
        identity['registration_normalization'] = normalization
        for name in ['registration_normalization.py', 'normalization_migration.py']:
            identity['implementation_hashes'][name] = hashlib.sha256(Path(__file__).with_name(name).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
    if args.coordination in ("pcgrad", "taskforce") and args.taskforce_profile == "paper":
        identity["implementation_hashes"]["taskforce_paper.py"] = hashlib.sha256(Path(__file__).with_name("taskforce_paper.py").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if args.coordination == "pcgrad":
        identity["implementation_hashes"]["pcgrad.py"] = hashlib.sha256(Path(__file__).with_name("pcgrad.py").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    stability = args.coordination == "taskforce" and args.taskforce_gradient_normalization in ("bounded_l2", "anchored")
    if stability:
        identity["implementation_hashes"]["training_stability.py"] = hashlib.sha256(Path(__file__).with_name("training_stability.py").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if anchored:
        identity["implementation_hashes"]["anchored_taskforce.py"] = hashlib.sha256(Path(__file__).with_name("anchored_taskforce.py").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        if args.coordination_bootstrap_epochs:
            identity['coordination_bootstrap_epochs'] = args.coordination_bootstrap_epochs
    if cross_subject:
        identity['coordination_reward'] = args.coordination_reward
        identity['implementation_hashes']['transfer_reward.py'] = hashlib.sha256(Path(__file__).with_name('transfer_reward.py').read_bytes().replace(b'\r\n', b'\n')).hexdigest()
    prepared_mode = getattr(args, 'prepared_data', False)
    if prepared_mode:
        identity['data_format'] = 'prepared_indexed_v1'
        identity['implementation_hashes']['prepared_data.py'] = hashlib.sha256(Path(__file__).with_name('prepared_data.py').read_bytes().replace(b'\r\n', b'\n')).hexdigest()
    if args.dataset == 'hcp' or prepared_mode:
        identity['reference_validity'] = 'partial_tissue_mask_v1'
        identity['implementation_hashes']['reference_validity.py'] = hashlib.sha256(Path(__file__).with_name('reference_validity.py').read_bytes().replace(b'\r\n', b'\n')).hexdigest()
    host_checkpoint = host_checkpoint_spec(args)
    if getattr(args, "paper_original", False):
        from .paper_original import build_paper_model
        model, config, architecture = build_paper_model(args.source, args.paper_registration_weight, normalization)
    elif args.secondary_extraction:
        from .full_composition import build_composed_model
        model, config, architecture = build_composed_model(args.source, args.method, adapter=args.secondary_extraction,
                                                          mode=args.composition_mode, registration_weights=args.weights,
                                                          extraction_weights=args.extraction_weights, previous_checkpoint=args.previous_checkpoint,
                                                          previous_report=args.previous_report, previous_sha256=args.previous_sha256,
                                                          dataset=args.dataset, fold=args.fold, host_checkpoint=host_checkpoint)
    elif args.method in ("original", "synthstrip"):
        model, config, architecture = build_full_model(args.source, args.adapter if args.method == "synthstrip" else None, host_checkpoint=host_checkpoint)
        if args.method == "synthstrip":
            architecture.update(generated_adapter_active_in_training=True, generated_adapter_sha256=fingerprint(args.adapter))
        if args.weights:
            state = torch.load(args.weights, map_location="cpu", weights_only=True)
            model.ext_net.core.load_state_dict(state.get("model_state_dict", state), strict=True)
    elif args.method in TARGETS:
        from .full_extended import build_extended_model
        model, config, architecture = build_extended_model(args.source, args.method, host_checkpoint, args.weights)
    else:
        from .full_candidates import build_candidate_model
        model, config, architecture = build_candidate_model(args.source, args.method, adapter=args.adapter, weights=args.weights, plans=args.plans, host_checkpoint=host_checkpoint)
    model = finalize_pipeline(model, architecture, args)
    if args.dataset == 'hcp' or prepared_mode:
        from .reference_validity import initial_state_digest
        architecture['initial_state_sha256'] = initial_state_digest(model)
    model.cuda()
    from model import GCC
    from utils import train_aug
    if prepared_mode:
        from .prepared_data import prepared_datasets
        datasets = prepared_datasets(args.data, args.fold)
        template_paths = audit['template_paths']
    else:
        datasets = {split: OriginalDataset(args.data / f"adhd_{split}_sample.npy") for split in ("train", "val", "test")}
        if args.dataset == 'hcp':
            from .reference_validity import attach_validity
            attach_validity(datasets, args.data)
        template_paths = dict(zip(('image', 'tissue', 'atlas'),
                                 (args.data / name for name in ('template_img_orig_96.npy', 'template_img_gm_mask_orig_96.npy', 'template_img_aal_mask_orig_96.npy'))))
    template_image, template_scaling = normalize_template(np.load(template_paths['image']), args.template_normalization)
    template_arrays = [template_image] + [np.load(template_paths[name]) for name in ('tissue', 'atlas')]
    templates = [torch.from_numpy(array).float().cuda().reshape(1, 1, 96, 96, 96) for array in template_arrays]
    probe_indices = training_probe_indices(datasets["train"].array["label"], args.train_probe_size, args.seed)
    training_probe = torch.utils.data.Subset(datasets["train"], probe_indices)
    phases = [("standalone", args.pretrain_epochs), ("pipeline", args.epochs)] if args.setting == "independent_finetuned" else [("pipeline", args.epochs)]
    base_weights = task_weights(config, args.method, args.loss_scale)
    team = make_team(tuple(base_weights[name] for name in TASKS), seed=args.seed,
                     batch_size=args.coordination_batch_size, profile=args.taskforce_profile,
                     normalization=args.taskforce_gradient_normalization,
                     action_bound=args.taskforce_action_bound) if args.coordination == "taskforce" else None
    progress = {"phase": 0, "epoch": 0, "position": 0, "steps": 0, "pretrain_steps": 0, "best_loss": float("inf"), "bad_epochs": 0,
                "selection_metric": args.selection_metric, "best_epoch": None, "best_value": None,
                "gradient_warmup": empty_gradient_warmup()}
    if anchored:
        team.reward_mode = args.coordination_reward
    migrated_selection = False
    normalization_migrated = False
    resumed = torch.load(args.resume, map_location="cpu", weights_only=True) if args.resume else None
    if resumed:
        if resumed.get("checkpoint_kind") != "resume":
            raise ValueError("This is an evaluation checkpoint; resume requires the complete last.pt state")
        stability_migrated = args.resume_stability_upgrade and resumed["identity"] != identity
        coordination_migrated = args.resume_coordination_upgrade and resumed["identity"] != identity
        normalization_migrated = (getattr(args, 'resume_normalization_upgrade', False)
                                  and resumed['identity'] != identity)
        if normalization_migrated:
            from .normalization_migration import verify_migration
            verify_migration(resumed['identity'], identity)
            if team is not None:
                resumed['coordination'] = team.state_dict()
            migration = {
                'source': str(args.resume), 'start_step': resumed['progress']['steps'],
                'source_epoch': resumed['progress']['epoch'],
                'source_identity': resumed['identity'], 'model_and_optimizer_retained': True,
                'policy_reset': team is not None, 'selection_reset': True,
                'reason': 'Consistent per-image registration statistics and audited coordinator release'}
            resumed['progress'] = copy.deepcopy(progress)
            resumed['progress']['normalization_migration'] = migration
        elif args.resume_reward_upgrade and resumed['identity'] != identity:
            from .transfer_reward import upgrade_reward_identity
            upgrade_reward_identity(resumed['identity'], identity)
            team.model_steps = resumed['progress']['steps']
            resumed['coordination'] = team.state_dict()
            resumed['progress']['stability_migration'] = {'source': str(args.resume), 'policy_reset': True,
                'learning_rate_factor': 1., 'rule': 'cross_subject_training_reward', 'start_step': resumed['progress']['steps']}
        elif coordination_migrated:
            from .anchored_taskforce import upgrade_anchored_identity
            upgrade_anchored_identity(resumed["identity"], identity)
            team.model_steps = resumed["progress"]["steps"]
            resumed["coordination"] = team.state_dict()
            resumed["progress"]["gradient_health"] = {}
            resumed["progress"]["classification_health"] = {}
            resumed["progress"]["stability_migration"] = {"source": str(args.resume), "policy_reset": True, "learning_rate_factor": 1., "rule": "original_weight_anchor_and_matched_reward", "previous_coordination": resumed["identity"]["coordination"], "start_step": resumed["progress"]["steps"]}
        elif stability_migrated:
            upgrade_identity(resumed["identity"], identity)
            resumed["coordination"].update(normalization="bounded_l2", replay=[], previous=None, pending_model_step=False)
            resumed["progress"]["gradient_health"] = {}
            resumed["progress"]["stability_migration"] = {"source": str(args.resume), "learning_rate_factor": .1, "policy_replay_reset": True}
            for group in resumed["optimizer"]["param_groups"]:
                group["lr"] *= .1
        else:
            migrated_selection = resume_identity_matches(resumed["identity"], identity, args.resume_gradient_audit_upgrade)
        model.load_state_dict(resumed["model"], strict=True)
        if team is not None:
            if resumed.get("coordination") is None:
                raise ValueError("The checkpoint lacks the requested gradient coordinator state")
            team.load_state_dict(resumed["coordination"])
        progress = resumed["progress"]
        if migrated_selection:
            progress.update(selection_metric=args.selection_metric, best_epoch=None, best_value=None)
        restore_rng(resumed["rng"])
    warmup = progress.setdefault("gradient_warmup", empty_gradient_warmup())
    update_budget = len(datasets["train"]) * sum(epochs for _, epochs in phases)
    if args.max_steps is not None:
        update_budget = min(update_budget, args.max_steps)
    report = {"status": "running", "method": args.method, "setting": args.setting, "seed": args.seed, "config": settings,
              "architecture": architecture, "audit": audit, "gpu": gpu, "history": [], "steps": progress["steps"], "pretrain_steps": progress["pretrain_steps"]}
    if args.dataset == 'hcp' or prepared_mode:
        report['reference_semantics'] = {'task': 'sex_classification', 'label_0': 'female', 'label_1': 'male',
            'tissue_metrics': 'annotated_voxels_only', 'tissue_training_loss': 'original_transferred_template_target',
            'family_disjoint_verified': bool(audit.get('cohort', {}).get('family_disjoint_verified')),
            'scope': 'family_grouped_learning_check' if audit.get('cohort', {}).get('family_disjoint_verified') else 'exploratory_learning_check'}
    report["execution_budget"] = budget.describe()
    report['optimization'] = {'model_gradient_clip': model_gradient_clip,
                              'model_gradient_clip_scope': 'global_l2',
                              'shadow_model_gradient_clip': model_gradient_clip if paired_reward else None}
    if args.resume_gradient_audit_upgrade:
        report["gradient_audit_upgrade"] = {"previous_trainer": resumed["identity"]["implementation_hashes"]["replacement_training.py"] if resumed else None,
                                            "current_trainer": identity["implementation_hashes"]["replacement_training.py"],
                                            "scope": "Gradient diagnostics, upstream evaluation metrics and graceful stopping; model, losses and optimizer unchanged"}
    report["template_normalization"] = template_scaling
    report['registration_normalization'] = normalization
    if progress.get('normalization_migration'):
        report['normalization_migration'] = progress['normalization_migration']
    report["training_probe"] = {"size": len(probe_indices), "indices": probe_indices,
                                "scope": "Fixed class-balanced training subset; diagnostic only, no checkpoint selection"}
    report["trainer_scope"] = "Matched full-model training loop; original main.py reproduction remains a separate baseline"
    report["selection"] = {"metric": args.selection_metric, "direction": "minimize", "scope": "validation_only",
                           "best_epoch": progress.get("best_epoch"), "best_value": progress.get("best_value"),
                           "legacy_reference_resume": migrated_selection}
    report["checkpoint_policy"] = {"mode": args.checkpoint_mode, "resume_allowed": args.checkpoint_mode == "resume", "hardlinked_saves": 0}
    report["auxiliary_loss"] = "Normalized inverse powers of two over tissue output scales" if args.method == "nnunet" else None
    report["coordination"] = {"mode": args.coordination, "policy_updates": team.updates if team else 0,
                              "actor_optimizer_steps": team.count * team.updates if team else 0,
                              "critic_optimizer_steps": team.count * team.updates if team else 0,
                              "algorithm": "TaskForce core mechanisms adapted to UniBrain" if team else None,
                              "profile": args.taskforce_profile if team else None,
                              "action_bound": args.taskforce_action_bound if team else None,
                              "activation": "Pipeline training only; validation and test do not update or query the policy",
                              "base_weights": dict(zip(TASKS, team.base)) if team else base_weights,
                              "original_coefficients": base_weights, "probe_names": [], "probe_elements": 0,
                              "fixed_extra_weights": {"parcellation": args.loss_scale if getattr(model, "learned_parcellation", False) else 0.,
                                                      "regularization": args.regularization}}
    report["gradient_verification"] = {"enabled": args.verify_gradients, "protocol_version": 3, "verified_steps": 0, "last_step": None,
                                       "diagnosis_reaches_all_candidates": None, "warmup": warmup}
    if args.setting == "original_frozen_stages":
        report["stagewise_control"] = "Fixed trained UniBrain stages and trainable original classifier; not an ANTs or FSL toolchain"
    previous_seconds = 0.
    if args.resume and not normalization_migrated:
        previous_seconds = restore_report_state(resumed, report, args.output)
        report["gradient_verification"]["warmup"] = warmup
    started = time.monotonic()
    save_json(args.output / "report.json", report)
    handles = []
    previous_weights = None
    try:
        for phase_index in range(progress["phase"], len(phases)):
            phase, epochs = phases[phase_index]
            standalone = phase == "standalone"
            configure_trainable(model, args.method, args.setting, args.trainable, standalone)
            gradient_probes = []
            if args.coordination == "pcgrad":
                from .pcgrad import project_weights
                gradient_probes = [p for p in model.parameters() if p.requires_grad]
                report["coordination"].update(algorithm="PCGrad", gradient_scope="all_trainable_parameters",
                                              probe_elements=sum(p.numel() for p in gradient_probes))
            if team is not None and not standalone:
                gradient_probes, names = policy_parameters(model, args.taskforce_profile, args.probe_budget, args.probe_modules)
                report["coordination"].update(probe_names=names, probe_elements=sum(parameter.numel() for parameter in gradient_probes),
                                              gradient_scope="all_trainable_parameters" if args.taskforce_profile == "paper" else "sampled_parameters")
            for handle in handles:
                handle.remove()
            handles = [] if standalone else configure_boundaries(model, args.method, args.setting, args.cut_extraction)
            optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=config["learning_rate"], weight_decay=config["weight_decay"])
            if resumed and phase_index == progress["phase"]:
                optimizer.load_state_dict(resumed["optimizer"])
                restore_rng(resumed["rng"])
                resumed = None

            if stability:
                report["stability"] = {"normalization": args.taskforce_gradient_normalization, "coefficient_upper_bound": 1.1 if anchored else 1.,
                                       "model_gradient_clip": model_gradient_clip, "policy_gradient_clip": 1.,
                                       "learning_rates": [group["lr"] for group in optimizer.param_groups],
                                       "migration": progress.get("stability_migration"),
                                       "recovery": progress.get("stability_recovery"), "test_used": False}

            def checkpoint(path):
                nonlocal previous_weights
                state = checkpoint_state(model, optimizer, progress, identity, team, evaluation_only=path.name == "best.pt",
                                         weights_only=args.checkpoint_mode == "weights")
                if state["checkpoint_kind"] == "resume":
                    state["report_state"] = capture_report_state(report, args.output, progress, previous_seconds + time.monotonic() - started)
                result = write_checkpoint(path, state, previous_weights)
                if path.name == "stable.pt" and (args.output / "best.pt").exists():
                    retained_copy(args.output / "best.pt", args.output / "stable_best.pt")
                report["checkpoint_policy"]["hardlinked_saves"] += int(result == "hardlink")
                if args.checkpoint_mode == "weights":
                    previous_weights = {"path": path, "progress": dict(progress), "identity": identity}

            if stability and not (args.output / "stable.pt").exists():
                if anchored:
                    from .anchored_taskforce import classification_probe
                    initial_probe = classification_probe(model, training_probe, templates)
                else:
                    initial_probe = evaluate(model, training_probe, templates)["metrics"]
                if qualify_probe(initial_probe, progress, progress['epoch'], args.coordination_bootstrap_epochs):
                    checkpoint(args.output / "stable.pt")
                else:
                    report['stability']['bootstrap'] = copy.deepcopy(progress['stability_bootstrap'])
            for epoch in range(progress["epoch"], epochs):
                train_mode(model)
                order = torch.randperm(len(datasets["train"]), generator=torch.Generator().manual_seed(args.seed + 10000 * phase_index + epoch)).tolist()
                for position in range(progress["position"], len(order)):
                    stop_reason = budget.stop_reason
                    if args.max_steps is not None and progress["steps"] >= args.max_steps:
                        stop_reason = "step_budget"
                    if stop_reason:
                        if stop_reason == "step_budget":
                            require_confirmed_warmup(warmup)
                        checkpoint(args.output / "last.pt")
                        report.update(status="budget_exhausted", stop_reason=stop_reason,
                                      **{k: progress[k] for k in ("steps", "pretrain_steps")})
                        return report
                    image, brain, _, atlas_target, label = sample_tensors(datasets["train"][order[position]])
                    if config["if_train_aug"] and not getattr(model, "learned_parcellation", False):
                        image, brain = train_aug(image, brain, 96, 2, 2, .98, 1.02)
                    if args.verify_gradients:
                        image = image.detach().requires_grad_(True)
                    optimizer.zero_grad(set_to_none=True)
                    reference_sample = reference_before = None
                    policy_record = None
                    if standalone and args.method == "synthstrip":
                        output = model.ext_net(image, True)
                        losses = {"extraction": torch.nn.functional.binary_cross_entropy(output[1][-1], brain)}
                        total = losses["extraction"]
                    else:
                        forward_rng = rng_state() if anchored else None
                        output = model(templates[0], image, templates[1], templates[2], if_train=True)
                        losses = original_losses(output, brain, label)
                        losses["registration"] = GCC()(output[2][-1], templates[0])
                        if stability:
                            check_training_loss(losses["classification"], progress.setdefault("classification_health", {}))
                        new_loss = {"synthstrip": "extraction", "voxelmorph": "registration", "lapirn": "registration", "nnunet": "segmentation"}.get(args.method)
                        weights = dict(base_weights)
                        if args.coordination == "pcgrad":
                            weights = project_weights(losses, weights, gradient_probes, args.seed, progress["steps"])
                        if getattr(model, "learned_parcellation", False):
                            atlas_indices = atlas_class_indices(atlas_target, templates[2])
                            losses["parcellation"] = torch.nn.functional.cross_entropy(output[7], atlas_indices)
                            weights["parcellation"] = args.loss_scale
                        if standalone:
                            total = losses[new_loss]
                        elif args.setting == "original_frozen_stages":
                            total = weights["classification"] * losses["classification"]
                        elif team is not None:
                            total, policy_record = team.combine(losses, gradient_probes)
                            if "parcellation" in losses:
                                total = total + weights["parcellation"] * losses["parcellation"]
                        else:
                            total = sum(weights[key] * value for key, value in losses.items())
                        if hasattr(model, "regularization_loss") and args.regularization:
                            regularization_term = model.regularization_loss()
                            total = total + args.regularization * regularization_term
                    if not torch.isfinite(total) or not total.requires_grad:
                        raise ValueError("Joint objective is nonfinite or disconnected")
                    gradient_record = None
                    if args.verify_gradients:
                        required = (not standalone and (args.setting == "joint" or getattr(args, "paper_original", False)) and args.trainable in ("all", "new")
                                    and (args.connect_paths or args.method in TARGETS or getattr(args, "paper_original", False)) and not args.cut_extraction
                                    and args.cut_boundary == "none" and args.undo_repair == "none")
                        paths = classification_gradient_paths(model, losses["classification"], args.method, required, image,
                                                              output[-1], label) if "classification" in losses else None
                        gradient_record = {"protocol_version": 3, "classification_to_candidates": paths["candidates"] if paths else {},
                                           "classification_to_input": paths["input"] if paths else None, "input_required": required}
                    from .objective import observe_objective, with_stage_layout, METHOD_STAGES
                    from .catalog import DEFAULTS
                    objective_losses = dict(losses)
                    objective_weights = dict(weights) if not (standalone and args.method == "synthstrip") else {"extraction": 1.}
                    if standalone:
                        objective_weights = {name: 1. if name == ("extraction" if args.method == "synthstrip" else new_loss) else 0. for name in losses}
                    elif args.setting == "original_frozen_stages":
                        objective_weights = {name: weights[name] if name == "classification" else 0. for name in losses}
                    elif policy_record is not None:
                        objective_weights.update(policy_record["weights"])
                    if hasattr(model, "regularization_loss") and args.regularization:
                        objective_losses["regularization"] = regularization_term
                        objective_weights["regularization"] = args.regularization
                    objective = observe_objective(model, objective_losses, objective_weights, total, progress["steps"] + 1)
                    objective = with_stage_layout(objective, selection={**DEFAULTS, **METHOD_STAGES.get(args.method, {})})
                    objective.update(method=args.method, profile="Full UniBrain · " + args.method)
                    del objective_losses
                    regularization_term = None
                    total.backward(retain_graph=gradient_record is not None)
                    if gradient_record is not None:
                        gradient_record["total_to_input"] = gradient_statistics([image.grad])
                        gradient_record["total_to_candidates"] = total_candidate_gradients(model, args.method)
                        report["gradient_verification"]["last_step"] = gradient_record
                        probe_total_underflow(model, total, losses.get("classification"), gradient_record)
                        check_gradient_paths(model, gradient_record, progress["steps"], update_budget, warmup)
                        health = progress.setdefault("gradient_health", {})
                        track_gradient_health(gradient_record, health, progress["steps"] + 1)
                        report["gradient_health"] = copy.deepcopy(health)
                    if any(not torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
                        raise ValueError("Nonfinite parameter gradient")
                    probes = {}
                    for name, parameter in model.named_parameters():
                        module = name.split(".")[0]
                        if module not in probes and parameter.grad is not None and torch.count_nonzero(parameter.grad):
                            indices, before = parameter_probe(parameter)
                            probes[module] = (parameter, indices, before, name)
                    if policy_record is not None:
                        policy_record['model_gradient_clip'] = model_gradient_clip
                    if model_gradient_clip > 0:
                        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), model_gradient_clip, error_if_nonfinite=True)
                        if policy_record is not None:
                            policy_record["model_gradient_norm_before_clip"] = float(norm)
                    if cross_subject:
                        from .transfer_reward import reference_index, step_with_reference
                        reference = reference_index(datasets['train'].array['label'], order[position], progress['steps'], args.seed)
                        reference_sample = sample_tensors(datasets['train'][reference])
                        if paired_reward:
                            from .transfer_reward import step_against_reference
                            baseline_loss = sum(base_weights[t] * losses[t] for t in base_weights)
                            reference_before, reference_after = step_against_reference(
                                model, optimizer, baseline_loss, reference_sample, templates, model_gradient_clip=model_gradient_clip)
                        else:
                            reference_before, reference_after = step_with_reference(model, optimizer, reference_sample, templates)
                    else:
                        optimizer.step()
                    if policy_record is not None and hasattr(team, "after_model_step"):
                        if anchored:
                            from .anchored_taskforce import matched_forward
                            def measure_after_update():
                                post = model(templates[0], image, templates[1], templates[2], if_train=True)
                                values = original_losses(post, brain, label)
                                values["registration"] = GCC()(post[2][-1], templates[0])
                                return values
                            post_losses = matched_forward(model, forward_rng, measure_after_update)
                            if not cross_subject:
                                reference_after = None
                            policy_record = team.after_model_step(post_losses, reference_before, reference_after)
                            if cross_subject:
                                policy_record['reference_subject'] = {'split': 'train', 'index': reference,
                                    'updated_index': order[position], 'distinct': reference != order[position]}
                            reference_sample = reference_before = reference_after = None
                        else:
                            policy_record = team.after_model_step()
                    if gradient_record is not None:
                        record_warmup_update(model, warmup, gradient_record)
                    observed = {module: {"tensor": name, "sampled_elements": len(indices),
                                         "changed": not torch.equal(parameter.detach().reshape(-1)[indices], before)}
                                for module, (parameter, indices, before, name) in probes.items()}
                    if not observed or not any(item["changed"] for item in observed.values()):
                        raise ValueError("No sampled trainable parameter changed after the optimizer step")
                    if args.method in TARGETS and args.trainable != 'host':
                        missing = [name for name in model.candidate_modules if not observed.get(name, {}).get('changed')]
                        if missing:
                            raise ValueError('No sampled parameter update in selected candidate modules: ' + ', '.join(missing))
                    progress.update(phase=phase_index, epoch=epoch, position=position + 1, steps=progress["steps"] + 1,
                                    pretrain_steps=progress["pretrain_steps"] + int(standalone))
                    if gradient_record is not None and gradient_record["health"]["recovered_paths"]:
                        with (args.output / "gradient_recoveries.jsonl").open("a", encoding="utf-8") as stream:
                            stream.write(json.dumps({"step": progress["steps"], **gradient_record["health"],
                                                     "action": "scaled_same_graph_verification", "optimizer_modified": False}) + "\n")
                    if progress["steps"] % 25 == 0 or (gradient_record and gradient_record["health"]["recovered_paths"]):
                        save_json(args.output / "health.json", {"phase": "training", "step": progress["steps"],
                                  "epoch": epoch + 1, **progress.get("gradient_health", {})})
                    event = {"phase": phase, "epoch": epoch + 1, "step": progress["steps"], "losses": {k: float(v.detach()) for k, v in losses.items()}, "total_loss": float(total.detach()),
                             "sampled_parameter_updates": observed, "objective": objective, 'model_gradient_clip': model_gradient_clip}
                    objective["gradient_verification"] = gradient_record
                    report["objective"] = objective
                    if policy_record is not None:
                        event["gradient_policy"] = policy_record
                    if gradient_record is not None:
                        event["gradient_verification"] = gradient_record
                        report["gradient_verification"]["verified_steps"] += 1
                        report["gradient_verification"]["underflow_events"] = report["gradient_verification"].get("underflow_events", 0) + bool(gradient_record.get("numerical_underflow_modules"))
                        paths = gradient_record["classification_to_candidates"].values()
                        report["gradient_verification"]["diagnosis_reaches_all_candidates"] = all(value["finite"] and value["nonzero"] for value in paths) if gradient_record["classification_to_candidates"] else None
                    with (args.output / "updates.jsonl").open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(event) + "\n")
                    del output, losses, total, probes
                progress.update(epoch=epoch + 1, position=0)
                stable_this_epoch = False
                if not standalone:
                    save_json(args.output / "health.json", {"phase": "validation", "step": progress["steps"],
                              "epoch": epoch + 1, **progress.get("gradient_health", {})})
                    def validation_progress(completed, total):
                        save_json(args.output / 'health.json', {'phase': 'validation', 'step': progress['steps'],
                            'epoch': epoch + 1, 'completed_subjects': completed, 'total_subjects': total,
                            **progress.get('gradient_health', {})})
                    validation = evaluate(model, datasets["val"], templates, args.eval_limit,
                                          progress_callback=validation_progress)
                    loss = selection_value(validation["metrics"], args.selection_metric)
                    row = {"epoch": epoch + 1, "validation": validation["metrics"]}
                    if probe_indices:
                        if anchored:
                            from .anchored_taskforce import classification_probe
                            row["training_probe"] = classification_probe(model, training_probe, templates)
                        else:
                            row["training_probe"] = evaluate(model, training_probe, templates)["metrics"]
                    report["history"].append(row)
                    if stability and row.get("training_probe"):
                        stable_this_epoch = qualify_probe(row['training_probe'], progress, epoch + 1, args.coordination_bootstrap_epochs)
                    if loss < progress["best_loss"]:
                        progress.update(best_loss=loss, best_value=loss, best_epoch=epoch + 1, selection_metric=args.selection_metric)
                        report["selection"].update(best_epoch=epoch + 1, best_value=loss)
                        progress["bad_epochs"] = 0
                        report["best_validation"] = validation["metrics"]
                        checkpoint(args.output / "best.pt")
                    else:
                        progress["bad_epochs"] += 1
                if stable_this_epoch:
                    checkpoint(args.output / "stable.pt")
                stopped = not standalone and args.patience and progress["bad_epochs"] >= args.patience
                if stopped:
                    progress.update(phase=len(phases), epoch=0, position=0)
                    report["stop_reason"] = "validation_patience"
                checkpoint(args.output / "last.pt")
                save_json(args.output / "report.json", {**report, "steps": progress["steps"], "pretrain_steps": progress["pretrain_steps"]})
                if stopped:
                    break
            progress.update(phase=phase_index + 1, epoch=0, position=0)
            if standalone:
                core = candidate_export_core(model, args.method)
                torch.save({"model_state_dict": core.state_dict()}, args.output / "candidate_core.pt")
                save_json(args.output / "candidate_core.json", {"sha256": fingerprint(args.output / "candidate_core.pt"),
                                                                "dataset": args.dataset, "fold": args.fold, "scope": "training_fold",
                                                                "steps": progress["pretrain_steps"], "identity": identity})
        require_confirmed_warmup(warmup)
        report["status"] = "complete"
        if args.evaluate_test:
            best = args.output / "best.pt"
            if not best.exists():
                raise ValueError("No validation selected checkpoint is available for test")
            model.load_state_dict(torch.load(best, map_location="cpu", weights_only=True)["model"], strict=True)
            report["test"] = evaluate(model, datasets["test"], templates, args.eval_limit, args.output / "predictions" if args.save_predictions else None)
            report["test"]["checkpoint_sha256"] = fingerprint(best)
            save_json(args.output / "test.json", report["test"])
        return report
    except Exception as error:
        report.update(status="failed", error=str(error))
        raise
    finally:
        if team is not None:
            report["coordination"].update(policy_updates=team.updates, actor_optimizer_steps=team.count * team.updates,
                                          critic_optimizer_steps=team.count * team.updates, last_decision=team.last_record)
        report.update(steps=progress["steps"], pretrain_steps=progress["pretrain_steps"], train_seconds=previous_seconds + time.monotonic() - started,
                      checkpoints=[p.name for p in args.output.glob("*.pt")])
        save_json(args.output / "report.json", report)
        for handle in handles:
            handle.remove()


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "data", "output"):
        result.add_argument("--" + name, type=Path, required=True)
    for name in ("adapter", "weights", "plans", "resume", "host-checkpoint", "host-report"):
        result.add_argument("--" + name, type=Path)
    result.add_argument("--weights-origin")
    result.add_argument("--weights-sha256")
    result.add_argument("--host-origin")
    result.add_argument("--host-sha256")
    result.add_argument("--host-dataset")
    result.add_argument("--host-fold", type=int)
    result.add_argument("--secondary-extraction", type=Path)
    result.add_argument("--composition-mode", choices=("simultaneous", "sequential"), default="simultaneous")
    result.add_argument("--previous-checkpoint", type=Path)
    result.add_argument("--previous-report", type=Path)
    result.add_argument("--previous-sha256")
    result.add_argument("--extraction-weights", type=Path)
    result.add_argument("--extraction-weights-origin")
    result.add_argument("--extraction-weights-sha256")
    result.add_argument("--method", choices=METHODS, default="synthstrip")
    result.add_argument("--setting", choices=SETTINGS, default="joint")
    result.add_argument("--initialization", choices=("random", "official", "training_fold"), default="random")
    result.add_argument("--dataset")
    result.add_argument('--prepared-data', action='store_true')
    result.add_argument('--data-cache', type=Path)
    result.add_argument("--fold", type=int)
    result.add_argument("--split-id")
    result.add_argument("--weights-dataset")
    result.add_argument("--weights-fold", type=int)
    result.add_argument("--epochs", type=int, default=20)
    result.add_argument("--pretrain-epochs", type=int, default=20)
    result.add_argument("--max-steps", type=int)
    result.add_argument("--wall-seconds", type=float)
    result.add_argument("--resume-gradient-audit-upgrade", action="store_true")
    result.add_argument("--resume-stability-upgrade", action="store_true")
    result.add_argument("--resume-coordination-upgrade", action="store_true")
    result.add_argument('--coordination-reward', choices=('same_subject', 'cross_subject', 'classification_advantage'), default='same_subject')
    result.add_argument('--resume-reward-upgrade', action='store_true')
    result.add_argument('--coordination-bootstrap-epochs', type=int, default=0)
    result.add_argument("--train-probe-size", type=int, default=0)
    result.add_argument("--template-normalization", choices=("none", "minmax"), default="none")
    result.add_argument("--eval-limit", type=int)
    result.add_argument("--patience", type=int, default=0)
    result.add_argument("--seed", type=int, default=17)
    result.add_argument("--gpu", type=int, default=0)
    result.add_argument("--threads", type=int, default=2)
    result.add_argument("--coordination", choices=("none", "taskforce", "pcgrad"), default="none")
    result.add_argument('--model-gradient-clip', type=float,
                        help='Global model gradient norm limit; 0 disables clipping, omitted preserves the method default')
    result.add_argument("--coordination-batch-size", type=int, default=64)
    result.add_argument("--taskforce-profile", choices=("paper", "legacy"), default="paper")
    result.add_argument("--taskforce-gradient-normalization", choices=("l2", "bounded_l2", "anchored", "none"), default="l2")
    result.add_argument("--taskforce-action-bound", type=float)
    result.add_argument("--probe-budget", type=int, default=50000)
    result.add_argument("--probe-modules", nargs="+")
    result.add_argument("--verify-gradients", action="store_true")
    result.add_argument("--checkpoint-mode", choices=("resume", "weights"), default="resume")
    result.add_argument("--selection-metric", choices=("classification_loss", "reference_loss"), default="classification_loss")
    result.add_argument("--trainable", choices=("all", "new", "host"), default="all")
    result.add_argument("--cut-extraction", action="store_true")
    result.add_argument("--connect-paths", action="store_true")
    result.add_argument("--cut-boundary", choices=("none", "extraction", "registration", "parcellation", "all"), default="none")
    result.add_argument("--repair-strategy", choices=("soft", "straight_through", "gumbel_softmax"), default="soft")
    result.add_argument("--undo-repair", choices=("none", "nearest", "graph", "mask"), default="none")
    result.add_argument("--loss-scale", type=float, default=1.)
    result.add_argument("--regularization", type=float, default=0.)
    result.add_argument("--evaluate-test", action="store_true")
    result.add_argument("--save-predictions", action="store_true")
    result.add_argument("--preflight", action="store_true")
    result.add_argument("--paper-original", action="store_true")
    result.add_argument('--registration-normalization', choices=('stored', 'per_image'), default='stored')
    result.add_argument('--resume-normalization-upgrade', action='store_true')
    result.add_argument("--paper-registration-weight", type=float, default=.1)
    return result
