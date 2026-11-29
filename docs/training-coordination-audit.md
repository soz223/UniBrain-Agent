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

## Code review after the HCP registration warning

Reviewed November 29, 2026 against training commit `f10bbcf` and the explicit
clipping control in `d020b44`. The retained HCP configurations use the same four
loss definitions and base coefficients `(1, 0.1, 1, 1)`, with regularization zero.
No missing teacher loss was found in the shadow objective. The shadow optimizer
copies the Agent's Adam state, exchanges parameter storage only for scoring, and
restores that storage in `finally`. Reference scoring restores registered buffers,
module training modes and Python, NumPy, Torch and CUDA random states. Eighteen
existing CPU tests for these paths passed again with CUDA hidden. This review
found no deterministic optimizer or state restoration defect.

The historical Agent and its shadow both apply global norm-one clipping; the
independent Original applies none. The shadow is therefore a local coefficient
counterfactual from the Agent state, not a replay of the Original trajectory.
`classification_advantage` uses only classification improvement on another
training subject as its reward. Improvements to all anatomical losses are not
part of that reward. The coefficient shield constrains current raw loss-gradient
alignment and relative change; it does not constrain affine determinants, ROI
support or the subsequent Adam parameter displacement. The connected transferred
tissue target can also change through registration in both methods. These are
verified design boundaries, not a causal attribution of the observed collapse.

### A hidden input to the coefficient shield

`AnchoredTaskForce.observe` exposes the normalized gradient Gram matrix and
log-transformed losses. The shield instead uses the raw Gram matrix, whose
gradient magnitudes are absent from the actor and critic inputs. The replay stores
raw action logits, not the accepted coefficients or shield fraction. A CPU control
confirmed that identical observed states and proposed actions can therefore
produce different executed coefficients.

The control used PyTorch 2.5.1, float64 parameters `theta = (0, 0)`, losses
`L_i = 10 + g_i dot theta`, base coefficients `(1, 0.1, 1, 1)`, radius `0.1` and
fixed logits `(-0.6, 0.8, -0.4, 0.5)`. Gradient directions were the unit-normalized
rows of `[(1, 0), (-3, 0.1), (0.2, 1), (0, -1)]`. All gradient norms were one
except registration. The control called the actual `observe` and
`shield_coefficients` functions; actor learning and model optimization were not
performed.

| Registration gradient norm | Accepted fraction | Applied coefficients, EXT / REG / SEG / CLS |
| :--- | :--- | :--- |
| 0.1 | 1.0 | 0.943100 / 0.107478 / 0.952642 / 1.029479 |
| 30.0 | 0.0 | 1.0 / 0.1 / 1.0 / 1.0 |

The two observation tensors were exactly equal, with maximum difference zero;
CUDA remained uninitialized. This demonstrates partial observability of the
implemented shield. It does not show that this ambiguity caused the HCP failure
or that exposing more state would improve validation performance. After the
separate clipping comparison, a declared ablation could expose raw gradient
norms or predict the shield fraction from state and proposed action. The fraction
of the current action is not available before choosing that action, so it cannot
simply be appended as an already observed input. Compare any such change with the
unchanged coordinator on matched data and initialization; leave existing training
releases intact.

## Calibration design and observed results

On a separately allocated idle device, restore one immutable checkpoint and one fixed training sample. Force the residual to zero in the diagnostic harness only. Compare raw actual and shadow gradients, tensor layouts, clipping norms, clipped gradients, Adam states, updated parameters, reference logits and classification losses. Repeat from exactly the same checkpoint and random state. Also score the identical parameters twice without an optimizer update.

This separates backward differences, clipping reductions, optimizer differences and reference forward variation. It must precede any claim that reduction order is the confirmed cause or that a change to reward precision or deterministic execution solves the issue. Current production optimization, recovery rules and gradient checks remain unchanged.

The full model has now completed CPU and isolated CUDA controls. The
[calibration evidence](reward-calibration.md) distinguishes the checkpoints,
manual diagnostic branches and direct pinned primitive. CUDA gradients varied,
and the tested manual null action rewards remained zero. The direct pinned
primitive subsequently produced a positive null reward near 1.19202e-7 in one of
two CUDA repetitions. This reproduces a tiny nonzero null discrepancy, but does
not identify its specific operation or explain larger historical discrepancies
and performance differences.

## Isolated calibration tool

`scripts/calibrate_reward.py` implements that check for a full paper-model resume
checkpoint using prepared training data and classification-advantage coordination.
It loads the implementation from the explicit `--code` directory, verifies every
recorded implementation hash, the upstream source, checkpoint checksum, and
prepared data identity. Keep this diagnostic script outside the immutable training
release. Output must be a new directory outside the input code, data, and run.

The diagnostic forces the residual to zero in its own objective. It compares
`backward` and `autograd.grad` on the same forward graph, then independently replays
the stored backward gradient twice and the autograd gradient once from the same
model and Adam state. The replay and autograd branches use deep-copied Adam
optimizers and temporary parameter-storage exchange, matching the production
reference-step mechanism. Each branch reports gradient norms before and after clipping,
gradient and parameter differences, Adam tensor-state differences, two consecutive
reference scores, and rewards evaluated in float32 and float64. Two repetitions
also compare raw-gradient hashes from the same checkpoint and RNG state. The
reference subject comes from the training split and differs from the updated
subject. The tool records no subject identifiers and performs no policy updates.
Data auditing creates no fingerprint cache because its path records contain subject
identifiers. It recomputes the prepared cohort fingerprints before calibration.
The fixed image is used without augmentation; this isolates numerical behavior
and does not reproduce the exact augmented sample in a historical training step.

The current full-model command also resets the same checkpoint and RNG state,
builds a fresh null-action objective, applies `backward(retain_graph=True)` and
the original norm-one clipping, and directly calls the pinned
`transfer_reward.step_against_reference`. Its returned reference and actual
classification losses determine a separate `production_primitive.null_action_reward`.
This path does not replace the primitive's gradients with stored clones. The
report records reference-logit differences and the resulting parameter and Adam
differences from the manual branch. It is a direct primitive null control, not a
complete trainer replay: augmentation, gradient audit calls and actor processing
are still outside this diagnostic. Reports also group gradient differences by
model module and record the actual TF32 runtime flags without changing them.

CPU execution requires two process-local adaptations because the pinned upstream
constructors `get_batch_identity_theta_4_4` and `get_batch_identity_theta_3_4` call
`.cuda()` directly. The diagnostic temporarily replaces only these identity
constant allocations with equal float32 CPU tensors, and restores both functions
afterward. This is recorded in the output. It does not establish native upstream
CPU support or explain CUDA numerical variation. CUDA execution retains the
original constructors and requires an explicitly named, idle GPU; availability is
checked again immediately before model placement.

On MAIR01, the stopped migration probe supplies the fixed checkpoint and copied
inputs. Run from a separate maintenance checkout, using a new output name:

```bash
probe=/data/soz223/unibrain_agent/curated_20261129/migration_probe
checkpoint="$probe/agent_restored/last.pt"
checksum=$(sha256sum "$checkpoint" | cut -d ' ' -f 1)
env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
  nice -n 15 /data/soz223/unibrain_agent/backend/.venv/bin/python \
  scripts/calibrate_reward.py \
  --code "$probe/code" --source "$probe/sources/reg_unibrain" \
  --data "$probe/data/hcp" --checkpoint "$checkpoint" \
  --checkpoint-sha256 "$checksum" --device cpu --threads 4 --repeats 1 \
  --output /data/soz223/unibrain_agent/curated_20261129/reward_calibration_cpu_01
```

`progress.json` identifies the current phase; `report.json` is written only after
successful completion and a second checkpoint checksum check. A nonzero exit or
missing final report is not a passed calibration. Expect substantial host memory
for the full 271 million parameter model, Adam clones, gradients and the 96³
computation graph. An estimated 20 to 50 GiB is a planning bound, not a measured
peak. Start with one repetition and four CPU threads. Increase to two repetitions
only after checking actual resource use. CPU results cannot reproduce saved CUDA
random draws and therefore do not recreate a historical CUDA step byte for byte.

The focused spatial-fixture tests verify identical stored-gradient replay,
detect a deliberately changed shadow gradient, restore caller model and Adam
state after success or scoring failure, and check the CPU constant adaptation.
They are not full-model execution results:

```text
python -m unittest tests.test_reward_calibration tests.test_reward_numerics -v
```

The full CPU diagnostic completed on MAIR01 on November 29, 2026, using the
restored step 66 checkpoint, four CPU threads and one repetition. It evaluated
the complete 271,483,811 parameter model in 287.56 seconds, with a recorded peak
resident memory of 25,127,152 KiB, approximately 24 GiB. CUDA remained uninitialized.
All 126 trainable gradient tensors matched exactly between `backward` and
`autograd.grad`. Stored-gradient replay, clipped gradients, updated parameters,
Adam tensor states and repeated reference scores also matched; both float32 and
float64 null-action rewards were zero. The input checkpoint checksum remained
unchanged. This uses the CPU constant adaptations described above and a single
fixed training pair. It does not establish CUDA equivalence or explain the
production discrepancy. Only difference statistics are included in the
[public verification record](status/2026-11-29-curated-verification.json);
individual reference scores and logits remain private.
This CPU01 execution preceded the direct primitive callback; its comparisons
came from the manual diagnostic branches. CPU02 additionally checked the direct
primitive on the same step 1938 checkpoint as GPU01, as documented in the
[calibration evidence](reward-calibration.md).
