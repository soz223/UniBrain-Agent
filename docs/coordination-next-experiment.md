# Minimal next coordination experiment

Reviewed November 29, 2026. This is a proposed diagnostic experiment, not an executed training result. Keep the current Original and Agent runs, checkpoints, evaluation definitions and immutable release unchanged. Use a separate maintenance checkout and new outputs. No test evaluation is needed.

## What the present comparison cannot separate

The Agent changes task coefficients, applies global gradient clipping at norm one, learns actor and critic parameters, and uses exploration. The Original does not apply that global clipping. A comparison between these two runs therefore does not isolate learned coordination. The shadow reference uses the current Agent's Adam state and norm one clipping; it is not the independently trained Original trajectory.

The first two HCP epochs show active clipping on every Agent update and a changing action distribution. They also show lower segmentation CE with lower tissue Dice and transferred foreground volume. These are observations, not a causal explanation for the performance gap. See the [coordination audit](training-coordination-audit.md), [aggregate trace analysis](hcp-coordination-behavior-2026-11-29.md) and [supervision diagnosis](supervision-trend-diagnosis.md).

## Stage 1: numerical and supervision controls

| Question | Small control | Existing executable support | Missing support and boundary |
|:--|:--|:--|:--|
| Does the reward distinguish actions from numerical variation? | Restore the same immutable checkpoint, training sample, distinct training reference, Adam and RNG state. Compare repeated null actions, identical stored gradient replay, and one fixed nonzero action. Inspect gradients, clipped gradients, parameters, reference logits, CE and reward. | `scripts/calibrate_reward.py` supports explicit checkpoint checksum, sample ordinal, repeats, CPU or an explicitly idle CUDA device. It includes the direct pinned reference primitive and stored gradient replay. | The current tool forces a null action and omits augmentation, gradient audit calls and actor processing. Add a complete trainer step replay and fixed nonzero action before estimating signal versus null variation. Current CPU null rewards and GPU manual null rewards were zero; historical nonzero null rewards remain unexplained. |
| Can the moving target lower CE through registration rather than better subject segmentation? | On the same training forward, decompose segmentation gradients into prediction and transferred target paths. Report target mass, affine determinant, fixed subject reference overlap and each path's gradient norm and alignment. A temporary detached target is a diagnostic counterfactual only. | `tests/test_supervision_trends.py` verifies the target path using actual transfer and CE functions. `scripts/diagnose_supervision_trends.py` and `scripts/monitor_supervision.py` already screen saved trajectories. | A full model gradient decomposition and matched local update diagnostic are missing. Aggregate correlations cannot establish cause. Do not detach targets in either running method or add subject labels to its loss. |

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

The current CLI cannot run all four branches correctly. `scripts/train_replacement.py` provides `coordination=none` and anchored TaskForce, but no independent clipping switch and no frozen policy mode. `AnchoredTaskForce` rejects a zero radius; bootstrap epochs do not freeze actions. The strict resume identity also intentionally prevents arbitrary coordinator changes. Add a small explicit diagnostic branch interface, with parent checkpoint hash and intervention recorded, rather than editing checkpoint identity or relaxing ordinary resume validation. `run_prepared_campaign.py` currently prepares exactly Original and Agent, so it should not be presented as a ready four branch runner.

Freezing policy updates needs one additional control: `PaperTaskForce.action` draws OU exploration noise from the same generator used by replay `randperm` in `update`. Simply skipping `update` changes later noise. A CPU control using two identical seeded coordinators produced equal first actions; consuming one replay sampling draw in only one coordinator changed the next action logits by a maximum of 0.113962, with no parameter update and CUDA uninitialized. This confirms the random stream confound, not an outcome effect.

The frozen branch must consume the same replay sampling draws while skipping parameter and target updates, or both policy branches must replay the same recorded exploration innovations. Preserve the source behavior in L. Verify matching innovations, initial states and data draws; observation dependent actions may legitimately diverge. Increasing replay batch size is not an equivalent frozen policy control.

## Readout and decision

Use the existing validation classification CE criterion for checkpoint selection in every branch. Also show equal epoch AUC, accuracy, balanced accuracy, tissue and atlas Dice, transferred foreground fraction, affine determinant and individual tissue Dice. Report endpoints as well as selected checkpoints so selection cannot hide a deteriorating trajectory. Dataset masks remain automatic references.

Rewards and numerical controls use training subjects only. Validation can compare the declared alternatives and select checkpoints; it must not supply per step rewards or tune a hidden reward threshold. Test remains sealed. One fold and one short window provide a diagnostic effect estimate, not a confidence claim across families or folds. If clipping explains the difference, investigate clipping separately. If matched null variation obscures action differences, repair the measurement before changing the policy. If supervision deterioration persists, inspect the target path before changing the baseline. Only a reliable L versus F benefit warrants broader coordination evaluation. None of these outcomes is guaranteed.

Implementation priority is the complete reward replay and the explicit clipping/frozen policy branch interface. Full model target path diagnosis is the next bounded check if the observed anatomical trend persists. Existing advisory monitoring can continue throughout; it does not mutate training.
