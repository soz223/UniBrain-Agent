# Supervision trajectory diagnosis

Updated November 29, 2026, 05:27 UTC. This audit concerns anatomical supervision. Reward numerical precision is documented separately in `training-coordination-audit.md`.

## Confirmed computation

The supplied UniBrain manuscript, Section 3.3.1, transfers the template tissue mask through the inverse learned affine transform using differentiable trilinear interpolation. Section 3.3.2 trains segmentation against that transferred mask and describes feedback to registration. The paper profile preserves that connection.

In `PaperUniBrain.forward`, `target = transfer(ref_am, ..., inverse)` is passed to `original_losses`. The transfer builds categorical channels, samples them with border padding and normalizes channel mass. Cross entropy receives this floating target directly. Neither transfer nor the loss detaches it. The derivative therefore reaches both the segmentation logits and the inverse transform, and then the registration and extraction modules.

For voxel probabilities p and transferred target V, CE is the average of `sum_c(-V_c * log(p_c))`. Holding p fixed, its derivative with respect to a registration parameter includes `sum_c(-log(p_c) * dV_c/dtheta)`. It can favor moving target mass toward a class that the current segmentation network already predicts confidently. With a background biased predictor, reduced transferred foreground can lower whole volume CE without improving segmentation of the subject reference. This is a possible optimization route, not proof that it caused a particular run's outcome.

The CPU test uses the actual `transfer` and `original_losses` functions. It verifies finite nonzero gradients to an affine scale, removal of that path in a detached diagnostic, valid channel probability mass, and lower CE when a fixed background biased predictor receives a smaller foreground target. It does not estimate prevalence or reproduce the full model's training dynamics.

The baseline must keep the target connected. Detaching it, adding subject segmentation supervision, or imposing a new volume penalty changes the method and requires a separately named experiment. No such intervention was applied here.

## First HCP validation observation

Both methods had one complete validation epoch at the observation time. The checks use validation aggregates only. They do not load checkpoints or evaluate test subjects. The local and active `code_f10bbcf` copies of `paper_original.py`, `full_connectivity.py`, `replacement_training.py` and `training_supervisor.py` had identical normalized SHA256 hashes.

| Validation metric at epoch 1 | Original | Agent |
|:--|--:|--:|
| Segmentation CE against transferred template | 0.230555 | 0.169514 |
| Tissue Dice against subject reference | 0.416105 | 0.386728 |
| Transferred target foreground fraction | 0.199777 | 0.146043 |
| Forward affine determinant | 0.838512 | 0.605465 |
| Transferred target versus subject Dice | 0.406869 | 0.416765 |
| Subject foreground CE | 0.800405 | 1.284660 |
| Subject foreground outside inverse grid | 0.000022 | 0.002609 |
| Tissue class 1 Dice | 0.042910 | 0.004578 |
| Tissue class 2 Dice | 0.580282 | 0.570009 |
| Tissue class 3 Dice | 0.625123 | 0.585598 |

Lower segmentation CE, smaller transferred foreground and poorer subject segmentation coexist in the Agent result. This warrants inspection. It is a comparison between two trained states at one epoch, not evidence of a trajectory or a causal effect of the coordinator. The transferred target's overlap with the subject reference improved slightly, which argues against claiming that every anatomical measure deteriorated. A smaller determinant alone does not establish bad registration. Tissue class names depend on the recorded reference mapping; the diagnostic retains numeric class IDs.

There is a general reference validity boundary in the evaluator. Tissue Dice and target foreground fraction apply the supplied validity mask. Subject foreground CE and foreground outside grid fraction select `tissue > 0` without intersecting that mask. A future dataset containing invalid positive tissue labels would include those voxels in the latter diagnostics.

For the current prepared HCP, AOMIC and ABCD cohorts, the dataset builder defines `tissue_valid = (tissue > 0) | ~brain`, and the delivery validator checks that equality. Under this definition every positive tissue label is valid, so intersecting `tissue > 0` with validity leaves the selected voxels unchanged. An independent audit checked the equality voxel by voxel in nine subjects per cohort, 27 subjects total, and observed zero invalid positive voxels. This combines the builder's invariant with a bounded sample verification; it is not a new full scan of all 12,595 subjects. The two foreground diagnostics are numerically equivalent to their validity masked versions for the current data contract. The omitted intersection does not explain this loss and Dice disagreement. The running evaluator was not changed.

## Existing monitoring coverage

The advisory diagnosis prompt already warned that a differentiable target can move to reduce CE. The saved supervisor review checked classification gaps, near chance AUC and gradient failures. At this observation both `training_diagnosis.json` files contained empty warning lists. It did not detect the anatomical pattern automatically.

The new utility reads saved validation histories and supplies an aggregate `supervision_trends` context to the existing advisory Agent. It is a separate diagnostic command. It is not installed into the active scheduler, and it cannot update weights, losses, model parameters or recovery rules.

```text
python scripts/diagnose_supervision_trends.py AGENT_REPORT.json --reference ORIGINAL_REPORT.json --window 5 --output DIAGNOSTICS/supervision.json
python scripts/review_training_diagnosis.py --report DIAGNOSTICS/supervision.json --output DIAGNOSTICS/review --backend rules
```

Use `--backend configured` for the configured language model review. The deterministic rules mode is explicitly identified. Both modes receive aggregate diagnostics and verified evidence identifiers. Put outputs outside the source run directories. The utility rejects existing output files and output locations inside those directories.

## Interpretation rules

1. A single saved epoch is marked `insufficient_longitudinal_evidence`. A matching second report can produce `cross_run_supervision_discordance`, which remains a comparison between model states. Dataset, fold, seed and all recorded data fingerprints must match for this comparison. Verify code release consistency separately.
2. Within a run, segmentation CE and target foreground fraction each falling at least 10 percent while tissue Dice falls at least 0.02 flags `moving_target_shrinkage_risk`. These are descriptive screening thresholds. They are not learned rules or clinical criteria. Lower CE with lower Dice but no measured foreground decline produces `segmentation_loss_dice_discordance`.
3. Every observation retains determinant, target overlap, foreground reference CE, out of field fraction and all available tissue class Dice values. Window endpoint changes and adjacent observations are shown separately. Missing metrics remain missing. Improved Dice prevents a shrinkage risk flag even when loss and volume decline.
4. Correlations use changes between consecutive epochs, require at least three paired changes and exclude gaps. Constant series return no correlation. These correlations have no significance test or causal interpretation. Small numbers of epochs, shared subjects and temporal dependence limit inference.
5. Maintain the same validation membership, reference validity and metric definitions. Channel sums, geometry, per subject outliers and gradient direction require separate measurements. Dataset reference masks are automatically generated references, not expert annotations. No aggregate trajectory proves clinically correct anatomy.

The current HCP read only check returned `cross_run_supervision_discordance` and no longitudinal risk flags because each run had only one validation epoch.
