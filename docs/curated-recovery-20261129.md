# Curated training recovery

Updated 2026-11-29 23:26 UTC. These are execution observations and provisional
fold 1 results. No test set has been evaluated. The
[aggregate snapshot](status/2026-11-29-curated-recovery-snapshot.json) retains full
validation histories and compact latest-update evidence for these observations.

## Separate candidate and preserved reference

The old HCP Agent failed after 9250 updates during epoch 15. Its failed gradient
record and all checkpoints remain available. Its last complete checkpoint is
step 9044, and its last complete validation is epoch 14. This run is excluded from
automatic continuation; the new candidate has a different output directory and
monitoring identity. The [earlier record](curated-early-training-20261129.md)
preserves the failure and deterioration rather than replacing them with new data.

Original and the old stabilized Agent had different model clipping settings:
Original used 0 and Agent used 1. The new HCP candidate uses 0 in both the actual
model step and the counterfactual Original shadow step. Policy clipping remains 1.
Gradient connectivity and finite-value checks remain active. Original modules,
the approved family-aware split, and the full 271,483,811-parameter model are
retained. Both arms have the same initial model SHA256:

`8dbddf7d6866350bcfbe4c54ea8a1574d6ac9a6e93f1a29567ada18537beb569`

The candidate also contains a stable-checkpoint qualification repair. It is an
engineering candidate, not a clean one-factor causal ablation. The original
training release and existing Original checkpoints remain unchanged.

## Verified return to the next HCP epoch

At 23:26 UTC the controller had completed two turns. AOMIC Agent completed its
remaining epoch 17 updates and all 186 validation subjects, with AUC 0.937333 and
accuracy 0.844086. The controller then loaded the HCP candidate's step 646
checkpoint, restored all 646 committed update records without discarding bytes,
and continued to step 669 in epoch 2. Its policy counter advanced from 582 to 605.
Required classification gradients remained finite and nonzero, and sampled
parameters changed in all five trainable module groups. The
[rotation evidence](status/2026-11-29-epoch-rotation.json) records this actual
continuation. This establishes a full scheduling and checkpoint-resume cycle;
it does not establish stability through the later epochs where the old Agent failed.

The [operational audit](status/2026-11-29-operational-audit.json) also verifies
the approved dataset registry, 30 original campaign job configurations with
1000-epoch targets and patience 0, the new variant groups, preserved checkpoint,
and exact equality of all 204 downloaded candidate model tensors. Latest code
commit `ec2bca8` passed all three GitHub Core check jobs and frontend publishing.
The transfer tool additionally recognizes variant and pair leases between worker
turns; its 22 focused campaign tests passed, and live read-only inspection found
the real controller leases. No running trainer was changed by that tooling fix.

## First complete epoch and actual continuation

At 22:59 UTC the candidate had completed 646 verified model updates, 582 policy
updates and all 223 validation subjects. Model checkpoints were saved and the
controller advanced to AOMIC. Its Agent actually resumed from step 8928 to 8967
within epoch 17, with finite, nonzero required gradients. This verifies the handoff
beyond the planned command. The [first-epoch evidence](status/2026-11-29-candidate-first-epoch.json)
retains all validation metrics, training probes and continuation observations.

| HCP fold 1, epoch 1 | Original | Old Agent | New candidate |
| :--- | ---: | ---: | ---: |
| AUC | 0.981821 | 0.979711 | 0.982470 |
| Accuracy | 0.695067 | 0.748879 | 0.677130 |
| Brain Dice | 0.919274 | 0.928852 | 0.919271 |
| Tissue Dice | 0.416105 | 0.386728 | 0.408322 |
| Atlas Dice | 0.315602 | 0.337641 | 0.337908 |
| Registration CC | 0.814745 | 0.850740 | 0.820836 |
| Mean affine determinant | 0.838512 | 0.605465 | 0.817569 |

The candidate has slightly higher ranking AUC and atlas Dice than Original, but
lower accuracy and tissue Dice. Its sensitivity is 0.287129 and specificity is 1.
The first-epoch determinant is closer to Original's than the old Agent's, but one
epoch does not show that later collapse has been prevented. This remains a mixed
early result, not evidence of overall superiority or sustained stability.

GitHub Core checks for documentation commit `ada7373` completed successfully on
Ubuntu Python 3.10, Ubuntu Python 3.12 and Windows Python 3.12. The corresponding
frontend publish also succeeded. Training releases remain independently pinned.

## Verified handoff

At 22:38 UTC a user systemd service completed a guarded handoff. AOMIC Original
had finished epoch 17 normally. Only the old AOMIC Agent controller received the
graceful stop request during its next training turn. The Agent saved step 8928
with model, optimizer, policy, RNG and within-epoch progress; its previous complete
epoch 16 checkpoint was retained separately. Worker and output leases were
released before the new controller started.

The new HCP candidate then passed two full-model optimizer updates. Required
gradients were finite and nonzero after the documented zero-initialized affine
head warmup, and sampled parameters changed in all five trainable module groups.
This short check did not run full validation. Formal training resumed that exact
checkpoint and reached step 315 at 22:46 UTC. The policy had completed 251 updates,
with 1004 actor optimizer steps and 1004 critic optimizer steps across four roles.
Classification gradients reached extraction, registration, ROI features, the
graph classifier and the image input. Segmentation parameters also changed under
their training objective. These are observed updates, not a UI-only animation.

The new controller alternates the HCP candidate and AOMIC at independent epoch
frontiers. HCP Original already completed epoch 15 and is skipped until the new
Agent catches up; comparisons must use its historical result at the same epoch.
AOMIC is scheduled to resume step 8928 in epoch 17 and complete the remaining 524
updates on its next turn. ABCD continues on its existing controller and GPU.
A failed pair is quarantined so it cannot starve unrelated cohorts. The controller
runs as a user service independently of the PC, VS Code and SSH connection.

The service has no runtime limit and user lingering is enabled. It is currently
transient with `Restart=no`; server reboot or controller-process failure requires
an explicit verified restart. Recoverable worker failures have bounded retries;
the 1000-epoch target does not disable numerical or checkpoint safeguards.

## Provenance

| Artifact | Identity |
| :--- | :--- |
| Original training release | `f10bbcfb4ca980c027a196afd5b25e47db2359e8` |
| Candidate training release | `d020b440608b831477731584fd7ecd2dfeb28b63` |
| Candidate release manifest SHA256 | `d2985734f8fb0245f0978c0bad3d48256f32e91415b3151866cfc49e5f7508dd` |
| Variant controller release | `c5b4fa9d07dc691db312f7043f923933b63d95a2` |
| Campaign manifest SHA256 | `cf00049f9211cc8a9b6c2b2c52e40535aaef4349dd6ff2eda6bdd0733e7f8f04` |
| Immutable upstream UniBrain | `f9f8d906b1725046d532f862a28876482aca2cfa` |

The controller verifies both training releases and their dependencies before
starting each turn. All five folds retain the 1000-epoch target and patience 0.
Only fold 1 has observed outcomes. No five-fold mean or SD is available yet.
The operational plan and portable commands are in the
[campaign guide](curated-campaign.md).

## Latest completed results

At 22:43 UTC the new candidate had no completed validation epoch. Its effectiveness
is therefore unknown. The existing arms have these latest full validation results:

| Cohort | Arm | Epoch | AUC | Accuracy | Brain Dice | Tissue Dice | Atlas Dice |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| HCP | Original | 15 | 0.992939 | 0.901345 | 0.930263 | 0.407392 | 0.308977 |
| HCP | Old Agent | 14 | 0.959341 | 0.547085 | 0.975722 | 0.000000002 | 0.000031 |
| AOMIC | Original | 17 | 0.993977 | 0.967742 | 0.959238 | 0.436757 | 0.477546 |
| AOMIC | Agent | 16 | 0.925518 | 0.833333 | 0.984033 | 0.314031 | 0.255816 |
| ABCD | Original | 3 | 0.929968 | 0.852601 | 0.942637 | 0.432061 | 0.460414 |
| ABCD | Agent | 3 | 0.857413 | 0.752890 | 0.971757 | 0.322206 | 0.230751 |

Rows at different epochs are status reports, not matched-budget comparisons.
Agent superiority is not supported by the existing matched results. The new
candidate must complete validation and longer training before its quality and
stability can be assessed. HCP's old anatomical collapse has not been proven fixed.

## Monitoring and migration

The [W&B project](https://forge.coreweave.com/wandb/soz223-lehigh-university/unibrain)
records model updates, policy updates, validation, execution state and hardware.
Use `execution/status` rather than the cloud process state to distinguish actual
training from a monitor waiting for its turn. The
[new candidate](https://forge.coreweave.com/wandb/soz223-lehigh-university/unibrain/runs/23712aace44b0392)
has `clipmatched-v2` in its name. At 22:44 UTC the cloud record had advanced from
step 152 to 211, reported 147 policy updates and had a 24-second heartbeat age.
Old results remain separately accessible.

The [private model repository](https://huggingface.co/fadefade/UniBrain-Agent)
contains five checksum-verified exports. The most recent Original bundle contains
history through epoch 15 and selected weights from epoch 3. Safetensors exports
provide model inference weights and aggregate history. Full training continuation
requires the private optimizer, policy and RNG checkpoint snapshot described in
the [portable bundle guide](portable-bundles.md).

At 23:05 UTC the new candidate's epoch 1 model was uploaded and downloaded with
full manifest and file verification. Its manifest is
`a818ceaa17db59e9941dabd0635101ac98ec6e8efcb87ed5fffbfd9723d6b2b1`,
pinned at Hub revision `ef4cda331309ea156d2355cb3d39c6043f6f5820`.
The bundle explicitly preserves `model_gradient_clip=0.0`, selected epoch 1,
step 646, and 204 model tensors. Its safetensors SHA256 is
`f86b742aa1a02ec7c8d38b7686071b03a22c6f84397e2ebbf59e4f1d4bfb7aee`.
The repository remains private and its updated model card was read back exactly.

## Second completed candidate epoch

At the 2026-11-29 23:59 UTC check, the candidate had completed 1,292 optimizer
updates, all required gradient checks and its second 223-subject validation.
The controller recorded turn 3, zero quarantined pairs and a successful automatic
rotation to AOMIC epoch 18. Its earlier resume restored all 646 committed updates.
The full matched results are in the
[second-epoch record](status/2026-11-30-candidate-second-epoch.json).
Candidate AUC is 0.982308 and accuracy is 0.919283, compared with Original's
0.982065 and 0.914798 at epoch 2. Tissue Dice is 0.472817 versus 0.413611;
atlas Dice is 0.333105 versus 0.231580. These are early observations from one fold,
not proof that the earlier anatomical collapse has been repaired.
