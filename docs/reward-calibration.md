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
