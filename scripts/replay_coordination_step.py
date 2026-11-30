"""Isolated numerical training-path controls from one saved coordinator state."""

import copy
from contextlib import contextmanager


@contextmanager
def controlled_action(team, branch):
    import torch
    if branch not in ('null', 'fixed', 'learned'):
        raise ValueError('Unknown diagnostic action')
    original = team.action
    had_override = 'action' in team.__dict__
    override = team.__dict__.get('action')
    evidence = {}

    def action(observation, explore=True):
        proposed = original(observation, explore)
        applied = proposed.clone() if branch == 'learned' else torch.zeros_like(proposed)
        if branch == 'fixed':
            from unibrain_agent.taskforce import TASKS
            applied[TASKS.index('classification')] = min(.25, team.action_bound)
        evidence.update(proposed_logits=proposed.tolist(), applied_logits=applied.tolist())
        from unibrain_agent.taskforce import TASKS
        team.action_logits = dict(zip(TASKS, applied.tolist()))
        return applied

    team.action = action
    try:
        yield evidence
    finally:
        if had_override:
            team.action = override
        else:
            del team.action


def augment_on_cpu(module, image, brain):
    import torch
    from torch.nn import functional as F
    size = image.shape[-1]
    affine = module.random_affine_3D(size, 2, 2, .98, 1.02)
    theta = module.param2theta(affine.cpu().detach().numpy().reshape(4, 4), size, size, size)
    theta = torch.as_tensor(theta, dtype=torch.float32).reshape(1, 3, 4)
    grid = F.affine_grid(theta, image.shape, align_corners=True)
    return (F.grid_sample(image, grid, mode='bilinear', align_corners=True, padding_mode='zeros'),
            F.grid_sample(brain, grid, mode='nearest', align_corners=True, padding_mode='zeros'))


def replay(model, optimizer, sample, reference, templates, config, payload, repeats, progress):
    import torch
    import utils
    from model import GCC
    from unibrain_agent import replacement_training as training
    from unibrain_agent.anchored_taskforce import matched_forward
    from unibrain_agent.objective import observe_objective
    from unibrain_agent.taskforce import TASKS
    from unibrain_agent.taskforce_paper import make_team, policy_parameters
    from unibrain_agent.transfer_reward import step_against_reference
    try:
        from .calibrate_reward import capture_rng, restore_rng, tensor_digest, tensor_leaves, clip_gradients
    except ImportError:
        from calibrate_reward import capture_rng, restore_rng, tensor_digest, tensor_leaves, clip_gradients

    identity = payload['identity']
    state = payload.get('coordination')
    if not state or state.get('pending_model_step'):
        raise ValueError('A complete coordinator checkpoint between model steps is required')
    initial_rng = capture_rng()
    weights = training.task_weights(config, 'original', identity['loss_scale'])
    team = make_team(tuple(weights[t] for t in TASKS), identity['seed'], state['batch_size'],
                     'paper', 'anchored', identity['taskforce_action_bound'])
    team.reward_mode = identity['coordination_reward']
    team.load_state_dict(state)
    initial_model = copy.deepcopy(model.state_dict())
    initial_optimizer = copy.deepcopy(optimizer.state_dict())
    initial_team = copy.deepcopy(team.state_dict())
    modes = [(module, module.training) for module in model.modules()]
    initial_grads = [p.grad for p in model.parameters()]
    clip = identity.get('model_gradient_clip', 1.)
    records = []

    def reset():
        model.load_state_dict(initial_model, strict=True)
        optimizer.load_state_dict(copy.deepcopy(initial_optimizer))
        optimizer.zero_grad(set_to_none=True)
        team.load_state_dict(copy.deepcopy(initial_team))
        restore_rng(initial_rng)
        for module, mode in modes:
            module.training = mode

    def losses_for(image, brain, label):
        output = model(templates[0], image, templates[1], templates[2], if_train=True)
        losses = training.original_losses(output, brain, label)
        losses['registration'] = GCC()(output[2][-1], templates[0])
        return output, losses

    try:
        for repeat in range(repeats):
            for branch in ('null', 'fixed', 'learned'):
                reset()
                progress({'phase': 'training_path', 'repeat': repeat + 1, 'branch': branch})
                image, brain, _, _, label = sample
                if config['if_train_aug']:
                    if image.device.type == 'cpu':
                        image, brain = augment_on_cpu(utils, image, brain)
                    else:
                        image, brain = utils.train_aug(image, brain, 96, 2, 2, .98, 1.02)
                image = image.detach().requires_grad_(True)
                forward_rng = training.rng_state()
                output, losses = losses_for(image, brain, label)
                probes, _ = policy_parameters(model, 'paper')
                with controlled_action(team, branch) as action:
                    total, policy = team.combine(losses, probes)
                paths = training.classification_gradient_paths(model, losses['classification'], 'original',
                                                               True, image, output[-1], label)
                objective = observe_objective(model, losses, policy['weights'], total, payload['progress']['steps'] + 1)
                total.backward(retain_graph=True)
                gradient = {'classification_to_candidates': paths['candidates'],
                            'classification_to_input': paths['input'], 'input_required': True,
                            'total_to_input': training.gradient_statistics([image.grad]),
                            'total_to_candidates': training.total_candidate_gradients(model, 'original')}
                training.probe_total_underflow(model, total, losses['classification'], gradient)
                training.check_gradient_paths(model, gradient, payload['progress']['steps'], 1,
                                              training.empty_gradient_warmup())
                health = copy.deepcopy(payload['progress'].get('gradient_health', {}))
                training.track_gradient_health(gradient, health, payload['progress']['steps'] + 1)
                norm = clip_gradients(list(model.parameters()), clip)
                baseline = sum(weights[t] * losses[t] for t in weights)
                reference_before, reference_after = step_against_reference(
                    model, optimizer, baseline, reference, templates, model_gradient_clip=clip)
                post = matched_forward(model, forward_rng, lambda: losses_for(image, brain, label)[1])
                policy = team.after_model_step(post, reference_before, reference_after)
                records.append({'repeat': repeat + 1, 'branch': branch, 'action': action,
                    'augmented_inputs_sha256': tensor_digest([image, brain]),
                    'weights': policy['weights'], 'base_weights': weights,
                    'accepted_action_fraction': policy['accepted_action_fraction'],
                    'reward': policy['reward'], 'reward_terms': policy['reward_terms'],
                    'reference_losses': {k: float(v) for k, v in reference_before.items()},
                    'actual_losses': {k: float(v) for k, v in reference_after.items()},
                    'post_update_losses': policy['post_update_losses'],
                    'policy_updates_before': initial_team['policy_updates'], 'policy_updates_after': team.updates,
                    'gradient_checks_passed': True, 'gradient_norm_before_clip': norm,
                    'objective_reconstruction_error': abs(objective['total'] - objective['reconstructed_total']),
                    'model_sha256': tensor_digest(list(model.state_dict().values())),
                    'optimizer_sha256': tensor_digest(tensor_leaves(optimizer.state_dict()['state']))})
                del total, baseline, losses, output, probes, post, reference_before, reference_after
        return {'scope': 'Isolated augmented numerical training path with model then policy update; not the worker lifecycle',
                'action_intervention': 'Null and fixed logits replace actor outputs after normal exploration draws; learned uses saved actors',
                'gradient_clip': clip, 'records': records,
                'boundary': 'One fixed training pair; no validation, recovery, checkpoint selection or production updates. CPU is not a CUDA noise test.'}
    finally:
        reset()
        for param, grad in zip(model.parameters(), initial_grads):
            param.grad = grad
