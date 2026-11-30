"""Isolated null-action reward calibration using a trusted full-model checkpoint."""

import argparse
import copy
from contextlib import contextmanager
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import random
import sys
import time


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def tensor_difference(left, right):
    import torch
    result = {'tensor_count': len(left), 'missing_mismatches': 0, 'layout_mismatches': 0,
              'different_elements': 0, 'max_abs': 0., 'l2': 0.}
    if len(left) != len(right):
        raise ValueError('Tensor collections have different lengths')
    for a, b in zip(left, right):
        if a is None or b is None:
            result['missing_mismatches'] += int((a is None) != (b is None))
            continue
        if a.shape != b.shape or a.dtype != b.dtype:
            raise ValueError('Tensor shape or dtype changed')
        result['layout_mismatches'] += int(a.stride() != b.stride())
        delta = a.detach() - b.detach()
        if not torch.isfinite(delta).all():
            raise ValueError('Nonfinite tensor difference')
        result['different_elements'] += int(torch.count_nonzero(delta))
        result['max_abs'] = max(result['max_abs'], float(delta.abs().max()) if delta.numel() else 0.)
        result['l2'] += float(torch.linalg.vector_norm(delta, dtype=torch.float64)) ** 2
    result['l2'] = math.sqrt(result['l2'])
    return result


def tensor_leaves(value):
    import torch
    if torch.is_tensor(value):
        return [value]
    if isinstance(value, dict):
        return [leaf for key in sorted(value, key=str) for leaf in tensor_leaves(value[key])]
    if isinstance(value, (list, tuple)):
        return [leaf for item in value for leaf in tensor_leaves(item)]
    return []


def tensor_digest(values):
    value = hashlib.sha256()
    for tensor in values:
        if tensor is None:
            value.update(b'none')
            continue
        array = tensor.detach().cpu().contiguous().numpy()
        value.update(str((array.shape, array.dtype)).encode())
        value.update(memoryview(array).cast('B'))
    return value.hexdigest()


def gradient_modules(model, params, left, right):
    names = {id(param): name.split('.')[0] for name, param in model.named_parameters()}
    groups = {}
    for param, a, b in zip(params, left, right):
        values = groups.setdefault(names[id(param)], ([], []))
        values[0].append(a)
        values[1].append(b)
    return {name: tensor_difference(*values) for name, values in groups.items()}


def capture_rng():
    import numpy as np
    import torch
    return (random.getstate(), np.random.get_state(), torch.get_rng_state(),
            torch.cuda.get_rng_state() if torch.cuda.is_initialized() else None)


def restore_rng(state):
    import numpy as np
    import torch
    random.setstate(state[0])
    np.random.set_state(state[1])
    torch.set_rng_state(state[2])
    if state[3] is not None:
        torch.cuda.set_rng_state(state[3])


@contextmanager
def cpu_affine_constants(module):
    import torch
    names = ('get_batch_identity_theta_4_4', 'get_batch_identity_theta_3_4')
    original = {name: getattr(module, name) for name in names}
    def matrix4(batch_size):
        return torch.eye(4, dtype=torch.float32).unsqueeze(0).repeat(batch_size, 1, 1)
    def matrix3(batch_size):
        return torch.eye(4, dtype=torch.float32)[:3].unsqueeze(0).repeat(batch_size, 1, 1)
    module.get_batch_identity_theta_4_4 = matrix4
    module.get_batch_identity_theta_3_4 = matrix3
    try:
        yield list(names)
    finally:
        for name, function in original.items():
            setattr(module, name, function)


def reward(reference, actual):
    import torch
    a, b = reference['classification_loss'], actual['classification_loss']
    return {'float32': float(torch.log1p(torch.tensor(a)) - torch.log1p(torch.tensor(b))),
            'float64': math.log1p(a) - math.log1p(b)}


def score_difference(left, right):
    import torch
    return {'classification_loss_abs': abs(left['classification_loss'] - right['classification_loss']),
            'logits': tensor_difference([torch.tensor(left['logits'])], [torch.tensor(right['logits'])])}


def clip_gradients(params, limit):
    import torch
    if not math.isfinite(limit) or limit < 0:
        raise ValueError('Model gradient clip must be finite and nonnegative')
    if limit > 0:
        return float(torch.nn.utils.clip_grad_norm_(params, limit, error_if_nonfinite=True))
    norm = math.sqrt(sum(float(torch.linalg.vector_norm(p.grad, dtype=torch.float64)) ** 2
                         for p in params if p.grad is not None))
    if not math.isfinite(norm):
        raise ValueError('Nonfinite model gradient')
    return norm


def checkpoint_clip(identity):
    limit = identity.get('model_gradient_clip', 1.)
    if type(limit) not in (int, float) or not math.isfinite(limit) or limit < 0:
        raise ValueError('Invalid checkpoint model gradient clip')
    return float(limit)


def calibrate(model, optimizer, objective, score, repeats=1, progress=lambda value: None,
              production_step=None, model_gradient_clip=1.):
    import torch
    params = [p for group in optimizer.param_groups for p in group['params']]
    initial_model = copy.deepcopy(model.state_dict())
    initial_optimizer = copy.deepcopy(optimizer.state_dict())
    initial_rng = capture_rng()
    modes = [(module, module.training) for module in model.modules()]
    original_grads = [p.grad.detach().clone() if p.grad is not None else None for p in params]
    results = []

    def reset():
        model.load_state_dict(initial_model, strict=True)
        optimizer.load_state_dict(copy.deepcopy(initial_optimizer))
        optimizer.zero_grad(set_to_none=True)
        restore_rng(initial_rng)
        for module, mode in modes:
            module.training = mode

    try:
        for repeat in range(repeats):
            reset()
            progress({'repeat': repeat + 1, 'phase': 'forward_and_gradients'})
            initial_first, initial_second = score(), score()
            total = objective()
            total.backward(retain_graph=True)
            backward = [p.grad.detach().clone() if p.grad is not None else None for p in params]
            autograd = list(torch.autograd.grad(total, params, allow_unused=True))
            total_value = float(total.detach())
            del total
            post_forward_rng = capture_rng()
            buffers = {name: value.detach().clone() for name, value in model.named_buffers()}
            row = {'repeat': repeat + 1, 'objective': total_value,
                   'initial_reference_first': initial_first, 'initial_reference_second': initial_second,
                   'initial_repeated_forward_reward': reward(initial_first, initial_second),
                   'initial_repeated_forward_difference': score_difference(initial_first, initial_second),
                   'raw_gradient_sha256': {'backward': tensor_digest(backward), 'autograd': tensor_digest(autograd)},
                   'raw_gradients_by_module': gradient_modules(model, params, backward, autograd),
                   'raw_gradients': tensor_difference(backward, autograd), 'branches': {}}
            reference_params = reference_optimizer = reference_clipped = None
            for name, gradients in (('backward', backward), ('stored_gradient_replay', backward), ('autograd', autograd)):
                reset()
                with torch.no_grad():
                    for key, value in model.named_buffers():
                        value.copy_(buffers[key])
                restore_rng(post_forward_rng)
                trial = optimizer if name == 'backward' else copy.deepcopy(optimizer)
                trial_params = [p for group in trial.param_groups for p in group['params']]
                for param, grad in zip(trial_params, gradients):
                    param.grad = grad.detach().clone() if grad is not None else None
                progress({'repeat': repeat + 1, 'phase': name})
                norm = clip_gradients(trial_params, model_gradient_clip)
                clipped = [p.grad for p in trial_params]
                post_norm = math.sqrt(sum(float(torch.linalg.vector_norm(g, dtype=torch.float64)) ** 2
                                          for g in clipped if g is not None))
                branch = {'gradient_norm_before_clip': float(norm), 'gradient_norm_after_clip': post_norm}
                if reference_clipped is None:
                    reference_clipped = [g.detach().clone() if g is not None else None for g in clipped]
                branch['clipped_difference_from_backward'] = tensor_difference(reference_clipped, clipped)
                trial.step()
                if trial is not optimizer:
                    for param, clone in zip(params, trial_params):
                        param.data, clone.data = clone.data, param.data
                try:
                    first, second = score(), score()
                finally:
                    if trial is not optimizer:
                        for param, clone in zip(params, trial_params):
                            param.data, clone.data = clone.data, param.data
                branch.update(reference_first=first, reference_second=second,
                              repeated_forward_reward=reward(first, second),
                              repeated_forward_difference=score_difference(first, second))
                if reference_params is None:
                    reference_params = [p.detach().clone() for p in trial_params]
                    reference_optimizer = copy.deepcopy(trial.state_dict())
                branch['parameter_difference_from_backward'] = tensor_difference(reference_params, trial_params)
                branch['adam_difference_from_backward'] = tensor_difference(
                    tensor_leaves(reference_optimizer['state']), tensor_leaves(trial.state_dict()['state']))
                row['branches'][name] = branch
                del trial, trial_params, clipped
            row['null_action_reward'] = reward(row['branches']['autograd']['reference_first'],
                                               row['branches']['backward']['reference_first'])
            row['null_action_reference_difference'] = score_difference(row['branches']['autograd']['reference_first'],
                                                                        row['branches']['backward']['reference_first'])
            row['stored_gradient_replay_reward'] = reward(row['branches']['stored_gradient_replay']['reference_first'],
                                                         row['branches']['backward']['reference_first'])
            if production_step is not None:
                del backward, autograd, gradients, buffers
                reset()
                progress({'repeat': repeat + 1, 'phase': 'production_reference_primitive'})
                total = objective()
                objective_value = float(total.detach())
                total.backward(retain_graph=True)
                norm = clip_gradients(params, model_gradient_clip)
                clipped_difference = tensor_difference(reference_clipped, [p.grad for p in params])
                baseline, actual = production_step(total)
                del total
                row['production_primitive'] = {
                    'scope': 'Direct pinned reference-step null control; not a complete trainer replay',
                    'objective': objective_value, 'gradient_norm_before_clip': float(norm),
                    'fresh_forward_clipped_difference_from_manual_backward': clipped_difference,
                    'reference': baseline, 'actual': actual, 'null_action_reward': reward(baseline, actual),
                    'reference_difference': score_difference(baseline, actual),
                    'parameter_difference_from_manual_backward': tensor_difference(reference_params, params),
                    'adam_difference_from_manual_backward': tensor_difference(
                        tensor_leaves(reference_optimizer['state']), tensor_leaves(optimizer.state_dict()['state']))}
            results.append(row)
        return {'scope': 'Isolated numerical diagnosis; no policy optimization or production update',
                'residual': 0., 'gradient_clip': model_gradient_clip, 'repetitions': results}
    finally:
        reset()
        for param, grad in zip(params, original_grads):
            param.grad = grad


def check_output(args):
    output = args.output.resolve()
    protected = [args.code, args.source, args.data, args.checkpoint.parent]
    if output.exists() or any(output == p.resolve() or p.resolve() in output.parents or output in p.resolve().parents
                              for p in protected):
        raise ValueError('Use a new diagnostic directory outside code, data and the checkpoint run')


def validate_identity(identity, code, required_clip=None):
    if required_clip is not None and checkpoint_clip(identity) != required_clip:
        raise ValueError('Reward calibration requires matching model clipping')
    if (identity.get('method') != 'original' or identity.get('setting') != 'original'
            or identity.get('paper_original') is not True or identity.get('coordination') != 'taskforce'
            or identity.get('taskforce_gradient_normalization') != 'anchored'
            or identity.get('coordination_reward') != 'classification_advantage'
            or identity.get('data_format') != 'prepared_indexed_v1'
            or identity.get('regularization', 0) != 0 or identity.get('trainable') != 'all'
            or identity.get('cut_extraction') or identity.get('connect_paths')
            or identity.get('cut_boundary', 'none') != 'none'):
        raise ValueError('Calibration requires an anchored full paper model with prepared data and advantage reward')
    for name, expected in identity['implementation_hashes'].items():
        if Path(name).name != name:
            raise ValueError('Invalid implementation filename')
        actual = hashlib.sha256((code / 'unibrain_agent' / name).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
        if actual != expected:
            raise ValueError('Pinned implementation differs from checkpoint: ' + name)
    paper = hashlib.sha256((code / 'unibrain_agent/paper_original.py').read_bytes().replace(b'\r\n', b'\n')).hexdigest()
    if paper != identity.get('paper_implementation'):
        raise ValueError('Pinned paper implementation differs from checkpoint')


def run(args):
    check_output(args)
    if args.threads < 1 or not 1 <= args.repeats <= 3:
        raise ValueError('Expected positive threads and one to three repetitions')
    if 'unibrain_agent' in sys.modules:
        raise RuntimeError('Run calibration in a fresh Python process')
    sys.path.insert(0, str(args.code.resolve()))
    if args.device == 'cpu':
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    else:
        from unibrain_agent.full_replacement_worker import available_gpu
        if not args.gpu:
            raise ValueError('CUDA calibration requires an explicit idle GPU UUID')
        available_gpu(args.gpu)
        os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    import numpy as np
    import torch
    from unibrain_agent import replacement_training as training
    from unibrain_agent.replacement_evaluation import load_payload
    from unibrain_agent.prepared_data import prepared_preflight, prepared_datasets
    from unibrain_agent.paper_original import build_paper_model
    from unibrain_agent.native import verify_original
    from unibrain_agent.training_control import normalize_template
    from unibrain_agent.transfer_reward import reference_index, reference_losses, step_against_reference
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    started = time.monotonic()
    payload = load_payload(args.checkpoint, args.checkpoint_sha256)
    if payload.get('checkpoint_kind') != 'resume' or not payload.get('optimizer'):
        raise ValueError('A complete resume checkpoint with Adam state is required')
    identity = payload['identity']
    model_gradient_clip = checkpoint_clip(identity)
    validate_identity(identity, args.code, required_clip=model_gradient_clip)
    supports_clip = 'model_gradient_clip' in inspect.signature(step_against_reference).parameters
    if not supports_clip and model_gradient_clip != 1.:
        raise ValueError('Pinned reference primitive cannot reproduce checkpoint clipping')
    if verify_original(args.source) != identity['source']:
        raise ValueError('Pinned upstream source differs from checkpoint')
    args.output.mkdir(parents=True, exist_ok=False)
    def progress(value):
        value['elapsed_seconds'] = time.monotonic() - started
        (args.output / 'progress.json').write_text(json.dumps(value, indent=2), encoding='utf-8')
        print(json.dumps(value), flush=True)
    progress({'phase': 'data_audit'})
    audit = prepared_preflight(args.data, identity['dataset'], identity['fold'])
    if audit['data_hashes'] != identity['data_hashes']:
        raise ValueError('Prepared data differs from checkpoint')
    dataset = prepared_datasets(args.data, identity['fold'])['train']
    if not 0 <= args.sample < len(dataset):
        raise ValueError('Training sample ordinal is outside this fold')
    index = reference_index(dataset.array['label'], args.sample, payload['progress']['steps'], identity['seed'])
    device = torch.device(args.device)
    def tensors(row):
        volumes = [torch.as_tensor(np.array(row[i], copy=True), dtype=torch.float32, device=device)
                   .reshape(1, 1, 96, 96, 96) for i in range(2, 6)]
        return (*volumes, torch.tensor([int(row[1])], device=device))
    sample, reference = tensors(dataset[args.sample]), tensors(dataset[index])
    arrays = [np.load(audit['template_paths'][name], allow_pickle=False) for name in ('image', 'tissue', 'atlas')]
    arrays[0], _ = normalize_template(arrays[0], identity.get('template_normalization', 'none'))
    templates = [torch.as_tensor(a, dtype=torch.float32, device=device).reshape(1, 1, 96, 96, 96) for a in arrays]
    progress({'phase': 'model_restore'})
    model, config, architecture = build_paper_model(args.source, identity.get('paper_registration_weight', .1),
                                                   identity.get('registration_normalization', 'stored'))
    model.load_state_dict(payload['model'], strict=True)
    if args.device == 'cuda':
        available_gpu(args.gpu)
    model.to(device)
    training.configure_trainable(model, 'original', 'original', identity['trainable'])
    training.train_mode(model)
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad),
                                 lr=config['learning_rate'], weight_decay=config['weight_decay'])
    optimizer.load_state_dict(copy.deepcopy(payload['optimizer']))
    restored_rng = copy.deepcopy(payload['rng'])
    if args.device == 'cpu':
        restored_rng['cuda'] = []
    training.restore_rng(restored_rng)
    import model as upstream_model
    from model import GCC
    from unibrain_agent.taskforce import TASKS
    weights = training.task_weights(config, 'original', identity['loss_scale'])
    def objective():
        image, brain, _, _, label = sample
        image = image.detach().requires_grad_(True)
        output = model(templates[0], image, templates[1], templates[2], if_train=True)
        losses = training.original_losses(output, brain, label)
        losses['registration'] = GCC()(output[2][-1], templates[0])
        return sum(weights[task] * losses[task] for task in TASKS)
    def score():
        captured = {}
        hook = model.register_forward_hook(lambda module, inputs, output: captured.update(logits=output[-1].detach().cpu().tolist()))
        try:
            values = reference_losses(model, reference, templates)
            return {'classification_loss': float(values['classification']), **captured}
        finally:
            hook.remove()
    def production_step(total):
        logits = []
        hook = model.register_forward_hook(lambda module, inputs, output: logits.append(output[-1].detach().cpu().tolist()))
        try:
            options = {'model_gradient_clip': model_gradient_clip} if supports_clip else {}
            before, after = step_against_reference(model, optimizer, total, reference, templates, **options)
        finally:
            hook.remove()
        if len(logits) != 2:
            raise ValueError('Reference primitive must score the shadow and actual update once each')
        return tuple({'classification_loss': float(losses['classification']), 'logits': values}
                     for losses, values in zip((before, after), logits))
    def execute():
        if getattr(args, 'training_path', False):
            try:
                from .replay_coordination_step import replay
            except ImportError:
                from replay_coordination_step import replay
            return replay(model, optimizer, sample, reference, templates, config, payload, args.repeats, progress)
        return calibrate(model, optimizer, objective, score, args.repeats, progress,
                         production_step, model_gradient_clip)
    if args.device == 'cpu':
        with cpu_affine_constants(upstream_model) as functions:
            result = execute()
        result['cpu_adaptation'] = {'functions': functions,
            'change': 'Allocate identical float32 affine identity constants on CPU in this process only',
            'scope': 'CPU diagnostic path; not native upstream CPU support or a CUDA noise explanation'}
    else:
        result = execute()
    if digest(args.checkpoint) != args.checkpoint_sha256:
        raise ValueError('Input checkpoint changed during calibration')
    validate_identity(identity, args.code, required_clip=model_gradient_clip)
    if verify_original(args.source) != identity['source']:
        raise ValueError('Pinned upstream source changed during calibration')
    if args.device == 'cpu' and torch.cuda.is_initialized():
        raise RuntimeError('CPU diagnostic unexpectedly initialized CUDA')
    result.update(status='complete', elapsed_seconds=time.monotonic() - started, device=args.device,
                  calibrator_sha256=digest(__file__),
                  threads=args.threads, checkpoint_sha256=args.checkpoint_sha256,
                  checkpoint_step=payload['progress']['steps'], parameters=architecture['parameters'],
                  dataset=identity['dataset'], fold=identity['fold'], data_hashes_verified=True,
                  implementation_hashes=identity['implementation_hashes'],
                  reference_is_other_training_subject=bool(index != args.sample),
                  input_checkpoint_unchanged=True, augmentation='none; fixed stored image',
                  rng_scope='Checkpoint CPU state; CPU execution cannot replay CUDA random draws' if args.device == 'cpu' else 'Checkpoint CPU and CUDA state',
                  cuda_initialized=torch.cuda.is_initialized())
    if getattr(args, 'training_path', False):
        result['augmentation'] = 'Pinned affine recipe; CPU allocation adaptation' if args.device == 'cpu' else 'Pinned upstream train_aug'
        result['augmentation_enabled'] = config['if_train_aug']
        result['training_path_sha256'] = digest(Path(__file__).with_name('replay_coordination_step.py'))
    result['runtime'] = {'torch': str(torch.__version__), 'cuda_build': torch.version.cuda,
                         'device_name': torch.cuda.get_device_name(0) if args.device == 'cuda' else 'CPU',
                         'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
                         'cudnn_deterministic': torch.backends.cudnn.deterministic,
                         'cudnn_benchmark': torch.backends.cudnn.benchmark,
                         'matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
                         'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32}
    if sys.platform.startswith('linux'):
        import resource
        result['max_resident_memory_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    (args.output / 'report.json').write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    progress({'phase': 'complete'})
    return result


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    for name in ('code', 'source', 'data', 'checkpoint', 'output'):
        result.add_argument('--' + name, type=Path, required=True)
    result.add_argument('--checkpoint-sha256', required=True)
    result.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    result.add_argument('--gpu', help='Idle GPU UUID; unused on CPU')
    result.add_argument('--threads', type=int, default=4)
    result.add_argument('--repeats', type=int, default=1)
    result.add_argument('--sample', type=int, default=0, help='Ordinal within the training split')
    result.add_argument('--training-path', action='store_true', help='Replay null, fixed and learned numerical training paths')
    return result


if __name__ == '__main__':
    arguments = parser().parse_args()
    try:
        run(arguments)
    except Exception as error:
        print(json.dumps({'status': 'failed', 'error_type': type(error).__name__}), file=sys.stderr)
        raise SystemExit(1)
