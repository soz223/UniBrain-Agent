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

## Continuous independent observation

The portable `monitor_supervision.py` process watches the campaign master manifest or a lane manifest. It uses Python's standard library and deterministic rules. It does not import PyTorch or a model provider. It reads the manifest and saved report aggregates, skips JSON values for test predictions without decoding them, and never opens images, checkpoints or optimizer state. The review records `backend: rules`, zero LLM calls, `advisory_only: true` and `never_mutates_training: true`.

Run one sweep before starting the persistent process:

```text
python scripts/monitor_supervision.py EXPERIMENTS/campaign.json --root EXPERIMENTS --output MAINTENANCE/supervision --once
python scripts/monitor_supervision.py EXPERIMENTS/campaign.json --root EXPERIMENTS --output MAINTENANCE/supervision --interval 60
```

Use an independent service or terminal multiplexer to keep the second command alive. `EXPERIMENTS` and `MAINTENANCE/supervision` must be disjoint directories. The output cannot be inside or contain the trusted experiment root. Pair manifests, run reports and a declared release manifest must resolve inside the trusted root. For a lane manifest that refers to another directory within the campaign, pass the common experiment root explicitly. The monitor never edits the active training snapshot or its scheduler.

There are three event streams per pair: each Original validation epoch, each Agent validation epoch, and each epoch available in both arms. Individual trajectories remain observable when the other arm has not started or is temporarily unreadable. The paired stream compares Agent minus Original. The first sweep also records previously unseen complete validation epochs.

Each immutable event in `events/` contains the aggregate diagnosis and deterministic review. Its identity covers the pair, stream, epoch, scientific configuration, data and source fingerprints, optional release manifest, diagnostic window and observer implementation. Runtime changes such as a new step cap, resume path or hash cache count do not create duplicate events. A changed scientific provenance, observer implementation or window creates a distinct record. Earlier events remain unchanged. Existing history is attributed to the current report's provenance; this cannot independently reconstruct unrecorded historical code changes.

`state.json` records the latest sweep time, current errors, observed epochs and processed event identities. State updates are atomic. An operating system file lock prevents duplicate processes from using the same output, and releases automatically if the process exits. Restart with the same output to resume deduplication. A crash after an event was saved but before its state entry was saved recovers from that event. A missing or conflicting recorded artifact raises a diagnostic error instead of silently overwriting it. A malformed state file fails closed and requires operator inspection.

One pair's read failure records a generic error and does not block other pairs. The next sweep retries it. Error exports contain hashed pair identifiers and error categories, not private paths or raw exception messages. `state.json` and standard output are monitoring records; a stale timestamp does not prove that the observer is alive. The interval is at least 30 seconds, with interruptible waiting and graceful signal handling.

This process only observes and advises. A risk flag does not trigger a learning rate adjustment, target detachment, restart, loss change or checkpoint selection. It establishes continuous deterministic screening, not LLM diagnosis, autonomous repair or improved model performance.

## Interpretation rules

1. A single saved epoch is marked `insufficient_longitudinal_evidence`. A matching second report can produce `cross_run_supervision_discordance`, which remains a comparison between model states. Dataset, fold, seed and all recorded data fingerprints must match for this comparison. Verify code release consistency separately.
2. Within a run, segmentation CE and target foreground fraction each falling at least 10 percent while tissue Dice falls at least 0.02 flags `moving_target_shrinkage_risk`. These are descriptive screening thresholds. They are not learned rules or clinical criteria. Lower CE with lower Dice but no measured foreground decline produces `segmentation_loss_dice_discordance`.
3. Every observation retains determinant, target overlap, foreground reference CE, out of field fraction and all available tissue class Dice values. Window endpoint changes and adjacent observations are shown separately. Missing metrics remain missing. Improved Dice prevents a shrinkage risk flag even when loss and volume decline.
4. Correlations use changes between consecutive epochs, require at least three paired changes and exclude gaps. Constant series return no correlation. These correlations have no significance test or causal interpretation. Small numbers of epochs, shared subjects and temporal dependence limit inference.
5. Maintain the same validation membership, reference validity and metric definitions. Channel sums, geometry, per subject outliers and gradient direction require separate measurements. Dataset reference masks are automatically generated references, not expert annotations. No aggregate trajectory proves clinically correct anatomy.

The initial HCP check returned `cross_run_supervision_discordance` and no longitudinal risk flags because each run had only one validation epoch.

At 06:18 UTC on November 29, the deployed independent service had processed nine events with no observer errors. After HCP Agent completed epoch 2, its individual stream automatically recorded `moving_target_shrinkage_risk`; the matched stream also recorded `cross_run_supervision_discordance`. Agent tissue Dice fell from 0.386728 to 0.345966 while segmentation CE fell from 0.169514 to 0.119667 and transferred foreground fraction fell from 0.146043 to 0.114197. The review requested supervision inspection and applied no training changes. This verifies live detection of the recorded pattern, not its cause or an autonomous repair. Later trajectories are retained separately in the observer event history.
