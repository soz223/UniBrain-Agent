# Training coordination audit

Audit date: November 29, 2026, America/New_York.

This audit checks the anchored coordinator and the classification advantage reward. It does not establish superior validation performance. Production training and its immutable code snapshot were unchanged. Additional numerical tests used CPU tensors with PyTorch 2.5.1.

## What the coordinator actually does

`AnchoredTaskForce.combine` observes the full task gradient Gram matrix, obtains actor logits, converts their softmax shares into bounded residual changes around the original loss coefficients, and applies the conflict shield. The returned weighted objective is the objective used for backward propagation.

Softmax action shares sum to approximately one. Applied loss coefficients do not: their reference is `(1, 0.1, 1, 1)`, whose sum is 3.1. Global gradient clipping follows backward propagation in the Agent branch. Recorded loss coefficients and alignment values describe the objective before this clipping.

The configured three bootstrap epochs do not freeze the coordinator. The current `qualify_probe` implementation records probe qualification and warnings for stable checkpoint handling. Actions affect the first model update. With replay batch size 64, the first policy optimizer update occurs at model step 65 because a transition needs the next observation.

The reward reference is another training subject, selected from the training indices and distinct from the subject receiving the current update. Validation determines checkpoint selection. It is not supplied to the coordinator reward. Test evaluation remains a separate explicit operation.

## The reference update is a local counterfactual

`step_against_reference` clones the current Agent optimizer and its parameter state. It computes a shadow step using the original loss coefficients, clips that shadow gradient to norm one, temporarily exchanges parameter storage for scoring, restores the original storage, and applies the actual Agent step.

Both counterfactuals start from the same current Agent model and Adam state. This reference is not the independently trained Original experiment. In particular, the standalone Original branch does not apply the Agent's global gradient clipping. A CPU example with the same Adam state and gradients `(100, 1)` produced a maximum parameter difference of approximately 0.03225 between clipped and unclipped updates at learning rate 0.1. This example demonstrates the distinction; it is not a UniBrain performance result.

## Observed migration probe

The restored Agent migration trace contained 66 optimizer updates and one resume marker. The data below use optimizer updates only.

1. Actions were accepted on 62 of 66 updates. Four updates had `accepted_action_fraction = 0`. There is no evidence that the shield always rejects actions.
2. Policy update counts were one at step 65 and two at step 66.
3. Accepted actions had rewards ranging from negative 0.0000327230 to positive 0.0000167489. Median absolute reward was 0.0000032783.
4. Rejected actions had rewards ranging from negative 0.0000049472 to positive 0.0000001192. Median absolute reward was 0.0000012517.
5. Recorded gradient norms before clipping ranged from 21.6166 to 45.9553 in the accepted group. Thus clipping was active throughout this small probe.

The zero acceptance cases occurred at steps 43, 60, 62, and 66. Rejection is consistent with the shield's constraint that a proposal must not further worsen a task whose reference alignment is already negative. That constraint can return a zero step even when a different feasible residual direction might exist. The implementation scales a proposed residual; it does not solve an unrestricted projection problem.

At step 60 the reference classification loss was 0.6188346147537231 and the actual loss was 0.6188426613807678. Their difference already existed before the logarithm. Recomputing the reward in float64 gives negative 0.0000049706, compared with the recorded negative 0.0000049472. Final float32 `log1p` rounding therefore cannot by itself explain this observation.

These small rewards are not evidence of improved generalization. The null action noise is of a comparable order to part of the accepted action signal in this short trace.

## Verified CPU properties

`tests/test_reward_numerics.py` adds three focused checks:

1. A spatial fixture with 3D convolution, affine sampling, four losses and a populated Adam state produces identical CPU gradients from `backward` and `autograd.grad` for the null action. Shadow and actual reference losses, parameters and Adam state agree exactly in this fixture.
2. Deep copying the optimizer preserves tensor values, dtype and strides, including a noncontiguous float64 parameter. Parameter and optimizer state storage are distinct.
3. A reference scoring exception restores the original parameter storage and values without advancing the actual optimizer.

Existing `tests/test_transfer_reward.py` and `tests/test_anchored_taskforce.py` additionally verify preservation of registered buffers, mixed module modes and random state around reference or matched forwards. A separate CPU check found a nonzero applied gradient change of 0.0073465 when the coordinator accepted a residual action; the gradient agreed with the recorded objective coefficients.

Run these tests without selecting a GPU:

```text
python -m unittest tests.test_reward_numerics tests.test_transfer_reward tests.test_anchored_taskforce -v
```

Use an environment with `CUDA_VISIBLE_DEVICES` empty for the full group. The new numerical tests themselves use CPU tensors and prevent lazy CUDA initialization around reference scoring.

## Remaining explanations and boundaries

The actual gradient is obtained using `total.backward`; the shadow gradient is recomputed using `torch.autograd.grad`. At zero accepted residual, both weighted objectives use the same task order and coefficients. Both clipping calls traverse the optimizer's model parameter order, with unused gradients omitted. The code does not explicitly change precision between these two calculations. No in place optimizer gradient modification was found in the gradient diagnostic helpers.

Reference scoring restores registered buffers and module modes. Registration's `ImageBatchNorm3d` uses statistics from the current image in both training and evaluation. The CPU checks found no BatchNorm state accumulation explaining the reward discrepancy. Model attributes used to expose grids and graphs are not registered buffers and can be overwritten by a reference forward; the applied gradient has already been computed at that point, and the next model forward reconstructs them. No causal effect on the audited reward was demonstrated.

No custom CUDA stream was found in the audited training and reward path. CUDA asynchrony alone does not imply stale reads: operations on the same stream execute in order, and PyTorch documents the synchronization semantics of backward calls. An extra unconditional synchronization has not been shown to fix this issue. [PyTorch 2.5.1 CUDA semantics](https://github.com/pytorch/pytorch/blob/v2.5.1/docs/source/notes/cuda.rst).

Floating point reduction order can affect results even when two expressions are mathematically equivalent. The CPU checks do not establish bitwise equivalence on CUDA. [PyTorch 2.5.1 numerical accuracy](https://github.com/pytorch/pytorch/blob/v2.5.1/docs/source/notes/numerical_accuracy.rst).

The full pipeline uses `grid_sample`. Its PyTorch 2.5.1 documentation explicitly identifies possible nondeterminism in the CUDA backward operation. This makes repeated backward calculations a plausible source of different shadow and actual gradients. It is an unconfirmed explanation for this run; no occupied GPU was used to test it. [PyTorch 2.5.1 grid sampling source and documentation](https://github.com/pytorch/pytorch/blob/v2.5.1/torch/nn/functional.py#L4468-L4471).

## Next discriminating check

On a separately allocated idle device, restore one immutable checkpoint and one fixed training sample. Force the residual to zero in the diagnostic harness only. Compare raw actual and shadow gradients, tensor layouts, clipping norms, clipped gradients, Adam states, updated parameters, reference logits and classification losses. Repeat from exactly the same checkpoint and random state. Also score the identical parameters twice without an optimizer update.

This separates backward differences, clipping reductions, optimizer differences and reference forward variation. It must precede any claim that reduction order is the confirmed cause or that a change to reward precision or deterministic execution solves the issue. Current production optimization, recovery rules and gradient checks remain unchanged.
