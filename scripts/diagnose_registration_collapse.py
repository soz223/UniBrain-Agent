"""Inspect full-model spatial and classification-gradient collapse without updates."""

import argparse
import copy
from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys
import time

try:
    from .calibrate_reward import check_output, cpu_affine_constants, digest, validate_identity
except ImportError:
    from calibrate_reward import check_output, cpu_affine_constants, digest, validate_identity


def grid_summary(grid):
    import torch
    value = grid.detach()
    finite = torch.isfinite(value).all(-1)
    outside = (value.abs() > 1).any(-1)
    return {'finite_fraction': float(finite.float().mean()),
            'out_of_bounds_fraction': float((outside | ~finite).float().mean())}


def affine_summary(matrix):
    import torch
    value = matrix.detach().double()[0, :3, :3]
    if not torch.isfinite(value).all():
        return {'finite': False, 'determinant': None, 'singular_values': None}
    return {'finite': True, 'determinant': float(torch.linalg.det(value)),
            'singular_values': torch.linalg.svdvals(value).cpu().tolist()}


def gradient_summary(values):
    import torch
    from unibrain_agent.replacement_training import gradient_statistics
    result = gradient_statistics(values)
    present = [value.detach() for value in values if value is not None]
    result['l2'] = (sum(float(torch.linalg.vector_norm(g, dtype=torch.float64)) ** 2
                        for g in present) ** .5) if result['finite'] else None
    result['all_connected'] = result['tensor_count'] > 0 and result['observed_tensors'] == result['tensor_count']
    result['exact_zero'] = result['all_connected'] and result['finite'] and not result['nonzero']
    return result


def inspect_case(model, image, label, templates, training=True):
    import torch
    from unibrain_agent.replacement_training import normalized_ce_probe
    image = image.detach().requires_grad_(True)
    roi = {}
    def health(value):
        value = value.detach()
        return {'elements': value.numel(), 'nonzero_elements': int(torch.count_nonzero(value)),
                'finite': bool(torch.isfinite(value).all()), 'exact_zero': bool(torch.count_nonzero(value) == 0)}
    handles = []
    if hasattr(model, 'feature_net'):
        handles = [model.feature_net.register_forward_pre_hook(lambda module, inputs: roi.update(input=health(inputs[0]))),
                   model.feature_net.register_forward_hook(lambda module, inputs, output: roi.update(features=health(output)))]
    try:
        output = model(templates[0], image, templates[1], templates[2], if_train=training)
    finally:
        for handle in handles:
            handle.remove()
    logits = output[-1]
    loss = torch.nn.functional.cross_entropy(logits, label)
    groups = {'input': [image], **{name: [p for p in getattr(model, name).parameters() if p.requires_grad]
                                  for name in ('ext_net', 'reg_net')}}
    inputs = [value for group in groups.values() for value in group]
    raw = torch.autograd.grad(loss, inputs, retain_graph=True, allow_unused=True)
    scaled = torch.autograd.grad(loss * 1e20, inputs, retain_graph=True, allow_unused=True)
    direction = normalized_ce_probe(loss, logits, label, inputs)
    paths, offset = {}, 0
    for name, values in groups.items():
        end = offset + len(values)
        paths[name] = {'raw': gradient_summary(raw[offset:end]),
                       'scaled': {'scale': 1e20, **gradient_summary(scaled[offset:end])},
                       'normalized_ce_direction': gradient_summary(direction[0][offset:end]) if direction else None}
        offset = end
    atlas = model.atlas_probabilities.detach()
    foreground = atlas[:, 1:]
    masses = foreground.sum(dim=(0, 2, 3, 4))
    atlas_finite = bool(torch.isfinite(atlas).all())
    return {'affines': [affine_summary(value) for value in output[3]],
            'inverse_affines': [affine_summary(value) for value in output[4]],
            'forward_grid': grid_summary(model.last_forward_grid),
            'inverse_grid': grid_summary(model.last_inverse_grid),
            'atlas': {'finite': atlas_finite,
                      'hard_nonbackground_fraction': float((atlas.argmax(1) > 0).float().mean()) if atlas_finite else None,
                      'mean_nonbackground_probability': float(foreground.sum(1).mean()) if atlas_finite else None,
                      'regions_with_mass_above_1e_6': int((masses > 1e-6).sum()),
                      'foreground_region_count': int(foreground.shape[1])},
            'roi': roi,
            'classification_loss_finite': bool(torch.isfinite(loss)), 'gradients': paths,
            'normalized_direction_available': direction is not None}


def sample_positions(identity, progress, size, count, start):
    import torch
    if start is not None:
        if not 0 <= start < size or start + count > size:
            raise ValueError('Fixed training ordinals exceed the split')
        return list(range(start, start + count))
    seed = identity['seed'] + 10000 * progress['phase'] + progress['epoch']
    order = torch.randperm(size, generator=torch.Generator().manual_seed(seed)).tolist()
    return [order[(progress['position'] + offset) % size] for offset in range(count)]


def supervision_paths(output, brain, label, groups):
    import torch
    from unibrain_agent.replacement_training import original_losses
    target = output[6]
    if target.shape[1] != 4 or not target.requires_grad:
        raise ValueError('Expected a differentiable four-channel transferred target')
    prediction_only, target_only = list(output), list(output)
    prediction_only[6] = target.detach()
    tissue = output[5]
    target_only[5] = [value.detach() for value in tissue] if isinstance(tissue, list) else tissue.detach()
    losses = {name: original_losses(values, brain, label)['segmentation']
              for name, values in (('total', output), ('prediction', prediction_only), ('target', target_only))}
    if not all(torch.isfinite(value) for value in losses.values()):
        raise ValueError('Nonfinite segmentation loss')
    inputs = [value for group in groups.values() for value in group]
    gradients = {name: torch.autograd.grad(loss, inputs, retain_graph=True, allow_unused=True)
                 for name, loss in losses.items()}
    result, offset = {}, 0
    for name, values in groups.items():
        end = offset + len(values)
        parts = {key: value[offset:end] for key, value in gradients.items()}
        stats = {key: gradient_summary(value) for key, value in parts.items()}
        if not all(value['finite'] for value in stats.values()):
            raise ValueError('Nonfinite supervision gradient')
        residual2, dot = 0., 0.
        for total, prediction, moved in zip(parts['total'], parts['prediction'], parts['target']):
            if prediction is not None and moved is not None:
                dot += float(torch.sum(prediction.double() * moved.double()))
            present = [value for value in (total, prediction, moved) if value is not None]
            if present:
                residual = torch.zeros_like(present[0])
                for value, sign in ((total, 1), (prediction, -1), (moved, -1)):
                    if value is not None:
                        residual.add_(value, alpha=sign)
                residual2 += float(torch.linalg.vector_norm(residual, dtype=torch.float64)) ** 2
        denominator = stats['prediction']['l2'] * stats['target']['l2']
        result[name] = {**stats, 'prediction_target_cosine': dot / denominator if denominator else None,
                        'chain_rule_residual_l2': residual2 ** .5,
                        'chain_rule_relative_residual': residual2 ** .5 / stats['total']['l2'] if stats['total']['l2'] else None}
        offset = end
    return {'losses': {name: float(value.detach()) for name, value in losses.items()},
            'target_foreground_fraction': float(target[:, 1:].detach().sum(1).mean()),
            'gradients': result,
            'boundary': 'Local partial derivatives, not measured optimizer improvement. Detached branches are diagnostic only.'}


def inspect_supervision(model, image, brain, label, templates, training=True):
    image = image.detach().requires_grad_(True)
    output = model(templates[0], image, templates[1], templates[2], if_train=training)
    groups = {'input': [image], **{name: [p for p in getattr(model, name).parameters() if p.requires_grad]
                                 for name in ('ext_net', 'reg_net', 'seg_net')}}
    return {'supervision': supervision_paths(output, brain, label, groups),
            'affines': [affine_summary(value) for value in output[3]],
            'inverse_grid': grid_summary(model.last_inverse_grid)}


def run(args):
    check_output(args)
    if not 1 <= args.samples <= 3 or args.threads < 1:
        raise ValueError('Use one to three samples and positive CPU threads')
    if 'unibrain_agent' in sys.modules:
        raise RuntimeError('Run diagnostics in a fresh Python process')
    sys.path.insert(0, str(args.code.resolve()))
    if args.device == 'cpu':
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    else:
        from unibrain_agent.full_replacement_worker import available_gpu
        if not args.gpu:
            raise ValueError('Select an explicit idle GPU UUID')
        available_gpu(args.gpu)
        os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    import numpy as np
    import torch
    from unibrain_agent.replacement_evaluation import load_payload
    from unibrain_agent.prepared_data import prepared_preflight, prepared_datasets
    from unibrain_agent.paper_original import build_paper_model
    from unibrain_agent.native import verify_original
    from unibrain_agent.training_control import normalize_template
    from unibrain_agent.replacement_training import configure_trainable, restore_rng, train_mode
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    started = time.monotonic()
    payload = load_payload(args.checkpoint, args.checkpoint_sha256)
    if payload.get('checkpoint_kind') != 'resume' or not isinstance(payload.get('rng'), dict):
        raise ValueError('Use a complete resume checkpoint with recorded RNG state')
    identity = payload['identity']
    validate_identity(identity, args.code)
    if verify_original(args.source) != identity['source']:
        raise ValueError('Pinned source differs from checkpoint')
    args.output.mkdir(parents=True, exist_ok=False)
    def progress(phase, ordinal=None):
        value = {'phase': phase, 'case_ordinal': ordinal, 'elapsed_seconds': time.monotonic() - started}
        (args.output/'progress.json').write_text(json.dumps(value, indent=2), encoding='utf-8')
        print(json.dumps(value), flush=True)
    progress('data_audit')
    audit = prepared_preflight(args.data, identity['dataset'], identity['fold'])
    if audit['data_hashes'] != identity['data_hashes']:
        raise ValueError('Prepared data differs from checkpoint')
    dataset = prepared_datasets(args.data, identity['fold'])['train']
    positions = sample_positions(identity, payload['progress'], len(dataset), args.samples, args.start)
    arrays = [np.load(audit['template_paths'][key], allow_pickle=False) for key in ('image', 'tissue', 'atlas')]
    arrays[0], _ = normalize_template(arrays[0], identity.get('template_normalization', 'none'))
    device = torch.device(args.device)
    if args.device == 'cuda':
        available_gpu(args.gpu)
    templates = [torch.as_tensor(value, dtype=torch.float32, device=device).reshape(1, 1, 96, 96, 96) for value in arrays]
    model, _, architecture = build_paper_model(args.source, identity.get('paper_registration_weight', .1),
                                              identity.get('registration_normalization', 'stored'))
    model.load_state_dict(payload['model'], strict=True)
    configure_trainable(model, 'original', 'original', identity['trainable'])
    if args.device == 'cuda':
        available_gpu(args.gpu)
    model.to(device)
    train_mode(model) if args.mode == 'train' else model.eval()
    import model as upstream
    context = cpu_affine_constants(upstream) if args.device == 'cpu' else nullcontext([])
    rng = copy.deepcopy(payload['rng'])
    if args.device == 'cpu':
        rng['cuda'] = []
    cases = []
    with context as adaptations:
        for ordinal, position in enumerate(positions):
            progress('case', ordinal)
            restore_rng(rng)
            buffers = {name: value.detach().clone() for name, value in model.named_buffers()}
            row = dataset[position]
            image = torch.as_tensor(np.array(row[2], copy=True), dtype=torch.float32, device=device).reshape(1, 1, 96, 96, 96)
            label = torch.tensor([int(row[1])], device=device)
            try:
                if getattr(args, 'analysis', 'spatial') == 'supervision':
                    brain = torch.as_tensor(np.array(row[3], copy=True), dtype=torch.float32, device=device).reshape_as(image)
                    case = inspect_supervision(model, image, brain, label, templates, args.mode == 'train')
                else:
                    case = inspect_case(model, image, label, templates, args.mode == 'train')
                cases.append({'case_ordinal': ordinal, **case})
            finally:
                with torch.no_grad():
                    for name, value in model.named_buffers():
                        value.copy_(buffers[name])
    if digest(args.checkpoint) != args.checkpoint_sha256:
        raise ValueError('Checkpoint changed while inspecting it')
    validate_identity(identity, args.code)
    if verify_original(args.source) != identity['source']:
        raise ValueError('Pinned source changed while inspecting it')
    if args.device == 'cpu' and torch.cuda.is_initialized():
        raise RuntimeError('CPU diagnostic unexpectedly initialized CUDA')
    result = {'status': 'complete', 'scope': 'Spatial and gradient diagnostics only; no optimizer or policy updates',
              'checkpoint_sha256': args.checkpoint_sha256, 'checkpoint_step': payload['progress']['steps'],
              'diagnostic_sha256': digest(__file__), 'parameters': architecture['parameters'],
              'dataset': identity['dataset'], 'fold': identity['fold'], 'mode': args.mode,
              'analysis': getattr(args, 'analysis', 'spatial'),
              'selection': 'fixed_training_ordinals' if args.start is not None else 'recorded_training_order_next_positions',
              'augmentation': 'none; fixed stored images', 'cases': cases,
              'cpu_adaptations': adaptations, 'device': args.device, 'input_checkpoint_unchanged': True,
              'cuda_initialized': torch.cuda.is_initialized(), 'elapsed_seconds': time.monotonic() - started,
              'boundary': 'CPU constants and RNG differ from native CUDA; no exact replay of the failed augmented step'}
    (args.output/'report.json').write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    progress('complete')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('code', 'source', 'data', 'checkpoint', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--checkpoint-sha256', required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--gpu')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--samples', type=int, default=2)
    parser.add_argument('--start', type=int, help='Fixed training ordinal; default uses checkpoint progress')
    parser.add_argument('--mode', choices=('train', 'eval'), default='train')
    parser.add_argument('--analysis', choices=('spatial', 'supervision'), default='spatial')
    try:
        run(parser.parse_args())
    except Exception as error:
        print(json.dumps({'status': 'failed', 'error_type': type(error).__name__}), file=sys.stderr)
        raise SystemExit(1)
