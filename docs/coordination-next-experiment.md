# Minimal next coordination experiment

Reviewed November 29, 2026. The four-branch diagnostic below remains proposed.
The separately recorded clipping-matched candidate has now completed three
full HCP epochs; see the [recovery record](curated-recovery-20261129.md).
Keep current runs, checkpoints, evaluation definitions and immutable releases
unchanged. Use a separate maintenance checkout and new outputs for diagnostics.
No test evaluation is needed.

## What the present comparison cannot separate

The historical Agent changes task coefficients, applies global gradient clipping at norm one, learns actor and critic parameters, and uses exploration. The Original does not apply that global clipping. A comparison between those runs therefore does not isolate learned coordination. The historical shadow reference uses the current Agent's Adam state and norm one clipping; it is not the independently trained Original trajectory. The new candidate disables model clipping in both its actual and shadow steps, while retaining policy clipping.

The first two HCP epochs show active clipping on every Agent update and a changing action distribution. They also show lower segmentation CE with lower tissue Dice and transferred foreground volume. These are observations, not a causal explanation for the performance gap. See the [coordination audit](training-coordination-audit.md), [aggregate trace analysis](hcp-coordination-behavior-2026-11-29.md) and [supervision diagnosis](supervision-trend-diagnosis.md).

## Stage 1: numerical and supervision controls

| Question | Small control | Existing executable support | Missing support and boundary |
|:--|:--|:--|:--|
| Does the reward distinguish actions from numerical variation? | Restore the same immutable checkpoint, training sample, distinct training reference, Adam and RNG state. Compare repeated null actions, identical stored gradient replay, and one fixed nonzero action. Inspect gradients, clipped gradients, parameters, reference logits, CE and reward. | `scripts/calibrate_reward.py` supports explicit checkpoint checksum, sample ordinal, repeats, CPU or an explicitly idle CUDA device. It includes the direct pinned reference primitive and stored gradient replay. | The default primitive control omits augmentation and policy processing. The new `--training-path` mode adds augmentation, actor/exploration calls, gradient checks and model/policy updates for null, fixed and learned actions from the same saved state. Its full-model CPU check passed, but both nonzero proposals were rejected by the shield on that sample. An accepted nonzero-action control, native CUDA check and complete worker lifecycle replay remain outstanding. Current CPU null rewards and GPU manual null rewards were zero; historical nonzero null rewards remain unexplained. |
| Can the moving target lower CE through registration rather than better subject segmentation? | On the same training forward, decompose segmentation gradients into prediction and transferred target paths. Report target mass, affine determinant, fixed subject reference overlap and each path's gradient norm and alignment. A temporary detached target is a diagnostic counterfactual only. | `tests/test_supervision_trends.py` verifies the target path using actual transfer and CE functions. `scripts/diagnose_supervision_trends.py` and `scripts/monitor_supervision.py` already screen saved trajectories. | The full model gradient decomposition passed on one training sample via `diagnose_registration_collapse.py --analysis supervision`; a matched local optimizer update diagnostic remains missing. Aggregate correlations cannot establish cause. Do not detach targets in either running method or add subject labels to its loss. |

Choose a small fixed set of training pairs before inspecting their rewards. Numerical repeats of one pair are not independent subjects. Compare action and null controls within each identical state; accepted and rejected production steps involve different states and cannot serve as matched signal and noise groups. Record raw reward, replay reward standard deviation, whether standardization was applied, and normalized reward separately. Current logs do not record those replay scales. Do not add a reward threshold or change precision merely because a reward is small.

## Stage 2: four short branches, one fold

Use HCP round 1 and one fixed completed epoch checkpoint of the current Agent, copied and checksum verified. All four diagnostic branches start from that same model, Adam, progress and RNG state. The two policy branches also share the same saved actor, critic, replay and exploration state. Run a predetermined three complete epochs with identical subject order, augmentation draws and budgets. This is a local continuation experiment, not a fresh reproduction or a replacement for the current Original run.

| Branch | Coefficients | Model gradient clipping | Policy learning | Contrast |
|:--|:--|:--|:--|:--|
| U | Original fixed coefficients | None | None | Local reference |
| C | Original fixed coefficients | Norm one | None | C versus U isolates clipping |
| F | Saved actors plus the existing exploration and shield | Norm one | Frozen actors, critics and targets | F versus C measures the saved controller and exploration together |
| L | Same saved actors, exploration and shield | Norm one | Existing updates continue | L versus F measures additional policy learning over this window |

Keep loss definitions, connected template targets, model learning rate, optimizer, data, supervision validity, checkpoint criterion and model gradient checks identical. Record recovery events; a recovery that changes optimizer or model state ends the clean matched contrast and must be reported separately. Compare at equal completed update counts and also report compute cost. F versus C cannot establish a benefit from learning, and L versus F tests incremental learning from an already learned policy. A positive short result would justify a later fresh initialization confirmation, not a claim of general superiority.

The model clipping control is now implemented in `scripts/train_replacement.py`. Omitting `--model-gradient-clip` preserves Original with no model clipping and stabilized Agent with norm one clipping. An explicit `0` disables model clipping; a positive finite value sets its global norm limit. Both the actual and shadow model updates use that value. Policy gradient clipping and model finite and connectivity checks remain unchanged. Configuration, checkpoint identity, report optimization metadata and every update record retain the resolved number. Evaluation verifies it and paired analysis rejects mixing values within a branch across folds. CPU tests cover zero, positive limits, invalid values, Adam state and shadow agreement. The explicit zero-clipping candidate has completed 1938 full-model updates and three complete validation epochs. This verifies execution, not a four-branch causal comparison or longer stability.

For the first clipping comparison, create new outputs with matched fresh initialization and the existing fixed data and full paper pipeline configuration. Add `--model-gradient-clip 0` or `--model-gradient-clip 1` to otherwise identical commands. Do not resume an old checkpoint under changed clipping or silently assign a clipping identity to legacy checkpoints. The calibration tool now derives its limit from the checkpoint and applies it to both manual and production reference branches. Legacy anchored checkpoints lacking that field retain their historical norm-one contract. No clipping override is accepted.

The four common checkpoint branches above are still a proposal. The current CLI has no frozen policy mode or explicit diagnostic branch interface. `AnchoredTaskForce` rejects a zero radius; bootstrap epochs do not freeze actions. Add parent checkpoint provenance rather than editing checkpoint identity or relaxing ordinary resume validation. `run_prepared_campaign.py` prepares exactly Original and Agent, so it is not a ready four branch runner.

Freezing policy updates needs one additional control: `PaperTaskForce.action` draws OU exploration noise from the same generator used by replay `randperm` in `update`. Simply skipping `update` changes later noise. A CPU control using two identical seeded coordinators produced equal first actions; consuming one replay sampling draw in only one coordinator changed the next action logits by a maximum of 0.113962, with no parameter update and CUDA uninitialized. This confirms the random stream confound, not an outcome effect.

The frozen branch must consume the same replay sampling draws while skipping parameter and target updates, or both policy branches must replay the same recorded exploration innovations. Preserve the source behavior in L. Verify matching innovations, initial states and data draws; observation dependent actions may legitimately diverge. Increasing replay batch size is not an equivalent frozen policy control.

## Readout and decision

Use the existing validation classification CE criterion for checkpoint selection in every branch. Also show equal epoch AUC, accuracy, balanced accuracy, tissue and atlas Dice, transferred foreground fraction, affine determinant and individual tissue Dice. Report endpoints as well as selected checkpoints so selection cannot hide a deteriorating trajectory. Dataset masks remain automatic references.

Rewards and numerical controls use training subjects only. Validation can compare the declared alternatives and select checkpoints; it must not supply per step rewards or tune a hidden reward threshold. Test remains sealed. One fold and one short window provide a diagnostic effect estimate, not a confidence claim across families or folds. If clipping explains the difference, investigate clipping separately. If matched null variation obscures action differences, repair the measurement before changing the policy. If supervision deterioration persists, inspect the target path before changing the baseline. Only a reliable L versus F benefit warrants broader coordination evaluation. None of these outcomes is guaranteed.

The remaining implementation priority is the frozen policy branch interface. The isolated numerical training-path replay now exists; full-worker lifecycle equivalence and native CUDA verification remain unproven. Full model target path diagnosis has now passed on one training sample; it does not yet measure a counterfactual optimizer update. Existing advisory monitoring can continue throughout; it does not mutate training. Adding the clipping control does not establish that disabling clipping fixes anatomical collapse or improves Agent performance.

## Full-model target-path follow-up

The [CPU decomposition](registration-collapse-diagnostic.md#full-model-verification-november-30)
at candidate step 1938 verified the prediction and target paths on one training
subject, including chain-rule agreement. The diagnostic adds no training
intervention. Extraction and registration receive segmentation gradients through
the transferred target; segmentation parameters receive them through predictions.
This supports inspecting supervision movement but does not identify the cause
of deterioration. Fixed-subject validation overlap and longer trajectories remain
necessary. The isolated augmented numerical replay is now implemented. Complete worker
replay and the frozen-policy controls remain pending.
