# Reward calibration evidence

Verified November 29, 2026. These are numerical controls on the complete
271,483,811 parameter UniBrain model. They measure neither classification
performance nor a benefit from Agent coordination. The
[verification record](status/2026-11-29-curated-verification.json) contains source
checksums and aggregate differences. Individual reference scores and logits remain
in private reports.

## Which controls ran

| Control | Checkpoint step | Device | Repetitions | Reference update path |
| --- | ---: | --- | ---: | --- |
| CPU01 | 66 | CPU | 1 | Manual diagnostic branches |
| GPU01 | 1938 | RTX 6000 Ada | 2 | Manual diagnostic branches |
| CPU02 | 1938 | CPU | 1 | Manual branches and direct pinned primitive |
| GPU02 | 1938 | RTX 6000 Ada | 2 | Manual branches and direct pinned primitive |

CPU01 and GPU01 use different checkpoints. CPU02 and GPU01 have the same
checkpoint SHA256. Each control uses one fixed training sample and another fixed
training reference. Repetitions restore model, Adam and RNG state; they are
numerical replicates of that pair, not independent subjects or folds.
CPU02 and GPU02 also have identical checkpoint and calibration script SHA256
values. Their full reports completed with the input checkpoint unchanged.

CPU controls replace only two upstream affine identity allocations with equal
CPU constants. CPU execution cannot replay CUDA random draws. Even the matched
checkpoint comparison is therefore not an isolated test of one device kernel.
The [implementation audit](training-coordination-audit.md) specifies these limits.

## GPU01 observations

`backward` and `autograd.grad` computed gradients from the same forward graph.
The following differences compare the manual shadow branch with the backward
branch. Maximum absolute difference is across tensor elements; L2 is across the
concatenated gradient collection.

| Difference | Repetition 1 | Repetition 2 |
| --- | ---: | ---: |
| Raw gradient, maximum absolute | 0.00549316 | 0.00310516 |
| Raw gradient, L2 | 0.0215315 | 0.0121896 |
| Raw gradient L2 divided by backward gradient norm | 0.0000161241 | 0.00000912834 |
| Clipped gradient, maximum absolute | 0.00000397861 | 0.00000210851 |
| Updated parameter, maximum absolute | 0.000000119209 | 0.000000142360 |
| Adam tensor state, maximum absolute | 0.000000394881 | 0.000000210479 |
| Reference logits, maximum absolute | 0.00135422 | 0.000617027 |
| Reference classification loss absolute difference | 0 | 0 |
| Null action reward, float32 and float64 | 0 | 0 |

Backward gradient norms before clipping were approximately 1335.36, and after
clipping approximately one. The recorded raw gradient hashes also differed
between repetitions despite state resets. These observations establish numerical
variation in the executed CUDA diagnostic. They do not identify which operation
caused it.

Replaying the identical stored gradient produced identical clipped gradients,
parameters and Adam tensor states. Repeated reference forwards at identical
parameters also agreed exactly. This is distinct from the shadow versus actual
comparison: its logits differed even though the recorded classification losses
and rewards were equal. Equal scalar losses at the recorded precision do not
establish identical forward outputs.

## CPU controls and interpretation

CPU01 had zero raw gradient, clipping, parameter, Adam and repeated reference
differences. CPU02 repeated that result on checkpoint step 1938 and additionally
called the pinned `transfer_reward.step_against_reference` directly after a fresh
forward, backward and norm-one clipping. Its direct primitive reward was zero;
reference logits, resulting parameters and Adam states agreed with the manual
control. CPU02 finished in 382.31 seconds with peak resident memory 26,146,184 KiB.
CUDA was not initialized, and the input checkpoint checksum remained unchanged.

GPU01 predates this direct primitive path. CPU02 verifies that path only on the
CPU adaptation; GPU02 tests it on CUDA using the same checkpoint and calibrator.

## GPU02 direct primitive

GPU02 completed in 70.76 seconds. The manual branches still returned zero null
rewards in both repetitions. The direct pinned primitive produced the following
differences between its shadow and actual reference scores:

| Direct primitive measurement | Repetition 1 | Repetition 2 |
| --- | ---: | ---: |
| Null action reward, float32 | 0 | 1.19202014e-7 |
| Null action reward, float64 | 0 | 1.19201396e-7 |
| Classification loss absolute difference | 0 | 1.19205652e-7 |
| Reference logits maximum absolute difference | 0.000435352 | 0.00157928 |

This reproduces a tiny nonzero null action reward in one of two direct primitive
repetitions. The classification losses already differed before `log1p`, so final
reward rounding alone does not account for this observation. The diagnostic does
not isolate the CUDA operation responsible for the difference.

One fixed training pair and two repetitions do not estimate a reliable noise
distribution, justify a reward threshold, or explain the magnitude of larger
historical discrepancies. These controls cannot attribute the training versus
validation gap or Agent performance to this effect. Augmentation, gradient
auditing and actor processing are outside the primitive control, so it is not a
complete trainer replay. The observations support measuring null controls before
treating very small rewards as evidence that a coordination action helped.

## Explicit clipping contract and new CPU control

The calibrator now reads `model_gradient_clip` from the verified checkpoint and
uses it for both manual optimizer branches and the pinned production primitive.
Zero retains the finite-gradient check and leaves gradients unchanged. Legacy
anchored checkpoints without the field retain their historical limit of one.
The tool rejects an invalid value or a pinned primitive unable to reproduce that
value. It does not provide a clipping override or rewrite checkpoint identity.
Fifteen focused tests passed, including zero clipping, exact optimizer restoration,
the production primitive, invalid values and nonfinite-gradient rejection.

On November 29 at 23:41 UTC, one fixed training pair from the new HCP candidate's
epoch 1 resume checkpoint completed this control on CPU. The full model contains
271,483,811 parameters. Both the manual null action and direct production primitive
returned zero reward in float32 and float64. Raw gradients, stored-gradient replay,
updated parameters, Adam state and repeated reference outputs had zero measured
differences. The [aggregate evidence](status/2026-11-29-reward-calibration-clip0-cpu.json)
retains these differences and provenance while omitting case predictions.

The run took 584.41 seconds with two CPU threads and peak resident memory
26,151,784 KiB. CUDA was never initialized. A separately retained checkpoint was
used, its checksum remained unchanged, and training continued on both GPUs.
This verifies one CPU null control for explicit clipping zero. It neither
reproduces CUDA execution nor explains the nonzero rejected-action rewards in
the production trace. It also remains a primitive control rather than a full
trainer replay including augmentation, gradient audits and actor execution.

## Training-path numerical controls

The isolated calibrator now supports `--training-path`. It restores the complete
model, Adam state, coordinator, replay buffer and RNG before each branch. It
executes the configured affine augmentation, full forward, gradient Gram and
actor/exploration call, classification connectivity audit, objective
reconstruction, backward, total-gradient checks, model clipping, shadow and
actual updates, matched post-update forward, and the policy update.

The three branches use zero logits (original coefficients), a fixed classification
logit of 0.25 bounded by the saved action limit, and the saved learned action.
Every branch still performs the normal actor and exploration draw before an
explicit diagnostic override. The shield may reject the fixed or learned
proposal; use the applied weights and accepted fraction when interpreting it.
No branch writes a training checkpoint or modifies the active experiment.

```sh
python scripts/calibrate_reward.py \
  --code "$PINNED_CODE" --source "$PINNED_UPSTREAM" --data "$PREPARED_DATA" \
  --checkpoint "$PRIVATE_SNAPSHOT/last.pt" --checkpoint-sha256 "$CHECKPOINT_SHA256" \
  --output "$NEW_OUTPUT" --device cpu --threads 2 --sample 0 --repeats 1 \
  --training-path
```

CPU mode hides CUDA before importing torch and adapts only allocation of affine
constants and the augmentation grid. It calls the pinned random-affine and
coordinate conversion functions and retains interpolation and padding settings.
Run local CPU tests with `CUDA_VISIBLE_DEVICES` empty; the production RNG helper
otherwise inspects every visible CUDA device even when the fixture model is on CPU.
The numerical path uses a fixed training pair, not a complete worker replay of
sample selection, health recovery, checkpoint selection, validation or scheduling.
Model and optimizer snapshots are restored on success and failure. Unit tests
verify repeated model/Adam hashes, actor exploration draws, policy updates,
restoration, CPU augmentation and the unchanged primitive controls.

The [full-model CPU check](status/2026-11-30-coordination-training-path.json)
at candidate step 1938 completed at 2026-11-30 01:20 UTC in 821.39 seconds with
two CPU threads. It used all 271,483,811 parameters, the saved model/Adam/policy
state, enabled augmentation and the same fixed pair of distinct training subjects.
All three branches passed gradient checks and advanced the isolated policy from
1874 to 1875 updates. Augmented inputs, resulting model tensors and Adam state
had identical hashes across branches. The private input checkpoint was unchanged
and CUDA was never initialized.

| Branch | Applied coefficients | Accepted fraction | Classification advantage |
|:--|:--|--:|--:|
| Null action | Original | 1 | 0 |
| Fixed classification proposal | Original | 0 | 0 |
| Saved learned proposal | Original | 0 | 0 |

Both nonzero proposals were rejected by the existing shield on this sample. Thus
this measurement verifies numerical agreement when the applied coefficients are
equal; it does not measure the benefit of an accepted nonzero action. The shadow
and actual classification CE were both 0.00410013134. One CPU pair does not explain
the logged CUDA discrepancies or estimate a noise distribution. A further
accepted-action control was subsequently completed below; a native CUDA repeat remains outstanding. The active
training configurations and shield were not modified.

### Accepted-action control

The [next fixed training ordinal](status/2026-11-30-coordination-training-path-sample1.json)
completed at 01:37 UTC with the same checkpoint, code and enabled augmentation.
All three branches passed gradient checks. Both nonzero proposals were fully
accepted, and each branch produced distinct model and Adam hashes from identical
augmented inputs. The fixed classification proposal returned zero advantage;
the saved learned proposal returned 0.000000118278. This confirms an actual
optimizer intervention, not a demonstrated performance improvement. All branches
advanced the isolated policy once using the saved replay buffer. A policy update
does not imply this transition was immediately sampled for actor training.

The checkpoint remained unchanged, no GPU was initialized, and production runs
were untouched. The subsequent [two-repeat check](status/2026-11-30-coordination-repeatability-summary.json)
completed all six controls in 1611.69 seconds. For each branch, both repetitions
produced identical coefficients, model tensors, Adam tensors and rewards. They
also matched the prior independent process on those fields and augmented inputs.
Both nonzero actions were fully accepted and changed the update relative to null;
null and fixed rewards were zero, while learned reward was 0.000000118278 in both
repeats. The [source report](status/2026-11-30-coordination-repeatability-report.json)
retains hashes, configuration and all six records. Every control passed gradient
checks and advanced its isolated policy from 1874 to 1875 updates.

This establishes repeatability for these CPU controls at one saved state and one
training pair. It does not establish CUDA repeatability, a useful reward scale,
population benefit or a solution to the historical anatomical collapse.

Summarize a completed replay on any machine without loading tensors or imaging:

```sh
python scripts/summarize_coordination_replay.py "$REPLAY/report.json" \
  --output "$NEW_SUMMARY_JSON"
```

The output reports per-branch state-hash equality, coefficient changes, null
reward, reward range and recorded gradient checks. It refuses incomplete control
matrices and preserves existing output files. A single repetition is explicitly
insufficient; mismatched inputs, drift, failed recorded checks or nonzero null
reward require review. Exact repeatability concerns only the observed states and
does not establish useful learning. Exit code zero means a summary was written;
read its `status` and `issues`. The tool uses only the Python standard library and
does not copy subject identifiers or private file paths into the summary.

The summary tool passed six focused tests, including preservation of existing
evidence and rejection of incomplete controls. Its implementation at `5fd452f`
passed all five [Core checks jobs](https://github.com/soz223/UniBrain-Agent/actions/runs/46336811010),
including complete Linux and Windows suites.

Commit `645ea68` passed [Core checks](https://github.com/soz223/UniBrain-Agent/actions/runs/46333179690)
on Linux Python 3.10, Linux Python 3.12 and Windows Python 3.12. The executed
helper and calibrator bytes matched their local source hashes.

## Three-epoch logged reward audit

The [bounded trace record](status/2026-11-30-reward-traces.json) audits exactly
1,938 consecutive completed updates from each HCP Agent through epoch 3 and
hashes the consumed log prefix. Control records are counted separately. Every
new candidate record declares model clipping zero. The legacy log lacks that
field; its norm-one recipe is established by its pinned implementation, not
inferred from missing JSON values.

| Candidate epoch | Updates using exact original coefficients | Median absolute reward | 95th percentile | Maximum |
|:--|--:|--:|--:|--:|
| 1 | 160 of 646 | 0.00001672 | 0.00050916 | 0.00206783 |
| 2 | 188 of 646 | 0.00001725 | 0.00050042 | 0.00194573 |
| 3 | 203 of 646 | 0.00001272 | 0.00045310 | 0.00197849 |

Nonzero reward with identical coefficients persists after removing model
clipping. This does not identify its cause or isolate a clipping effect, because
the saved training trajectories differ. Accepted and rejected actions occur at
different states and subjects, so their reward distributions are not randomized
signal versus noise controls. No new reward threshold or production algorithm
change is justified by these aggregates alone.
