# Research handoff

Updated 2026-11-29 20:21 EST (2026-11-30 01:21 UTC). Runtime facts below are dated observations.

The [operations audit](docs/operations-handoff-20261130.md) maps the data,
scheduling, preservation, monitoring and transfer requirements to their evidence
and remaining scientific limitations.

## Current state

The approved `resample_v2_20261123` delivery contains HCP (1,113 subjects), AOMIC
ID1000 (928) and ABCD (10,554), all for sex classification with five retained folds.
HCP and ABCD isolate supplied families; AOMIC has subject isolation only. Thirty
Original and Agent run configurations target 1000 epochs with patience 0. Fold 1
has results; later folds are pending. No test evaluation has been performed.

HCP Agent failed during epoch 15 after 9,250 completed updates. Replaying its
checkpoint reproduced zero classification gradients to extraction, registration
and the input. Its last completed validation is epoch 14. The original small
campaign stopped. A replacement controller now trains a separately recorded HCP
Agent candidate and rotates with the existing AOMIC experiment. HCP Original is
waiting after epoch 15 while the new candidate catches up; its existing results
remain the matched reference. AOMIC Original completed epoch 19 (validation AUC 0.993282, accuracy 0.951613)
and its Agent completed epoch 19 (AUC 0.924823, accuracy 0.844086); its Agent previously saved
a complete continuation checkpoint at step 8928 during epoch 17 and has since
completed that epoch at step 9452. The controller then resumed HCP's candidate
from step 646 and completed epoch 2 at step 1292, with gradient checks passing
at every update. After AOMIC epoch 18, it resumed HCP's candidate into epoch 3,
completed at step 1938 with every required gradient check passing. The controller
completed turn 5 and launched AOMIC Original epoch 19; its live worker was
verified at 00:46 UTC. ABCD Original completed epoch 4
on the second GPU; ABCD Agent is training epoch 4, with completed validation at
epoch 3. Old data, logs and
checkpoints are retained. The recorded Delta ControlMaster socket was absent;
no current Delta result is claimed.

The latest matched complete validation results in the
[recovery snapshot](docs/status/2026-11-29-curated-recovery-snapshot.json) and
[latest runtime snapshot](docs/status/2026-11-30-replay-runtime.json) are:

| Cohort | Matched epoch | Original AUC | Agent AUC | Original ACC | Agent ACC |
|:--|--:|--:|--:|--:|--:|
| HCP | 14 | 0.985392 | 0.959341 | 0.825112 | 0.547085 |
| AOMIC | 19 | 0.993282 | 0.924823 | 0.951613 | 0.844086 |
| ABCD | 3 | 0.929968 | 0.857413 | 0.852601 | 0.752890 |

These are full fold 1 validation results, not five-fold estimates or test scores.
The Agent has higher brain-extraction Dice but poorer tissue, atlas and
classification results in each matched comparison. HCP Agent tissue Dice is
approximately zero, atlas Dice is 0.000031, and sensitivity is zero despite its
ranking AUC. This is substantial degeneration, not convergence.

## Diagnosis and candidate repair

The immutable original training release is
`f10bbcfb4ca980c027a196afd5b25e47db2359e8`, tagged `curated-v2-20261129`.
Its [release manifest](deploy/paired_continuation/releases/curated_20261129.json)
pins code, upstream bytes and dependencies. Original training is unchanged.

HCP Agent's registration determinant and transferred foreground progressively
collapsed. Full-model CPU checks on two fixed training samples compare complete
checkpoints from epochs 3 and 14. At epoch 14, inverse grids were more than
99.9 percent outside the sampling domain and ROI support was severely reduced.
Those saved-checkpoint samples still had nonzero gradients. The saved checkpoint
is step 9044, preceding the failed attempt by 206 completed updates; this is not
an exact replay of the failure at attempt 9251. See the
[spatial diagnostic](docs/registration-collapse-diagnostic.md).

A checkpoint qualification bug was fixed in commit `48bd220`: a previously
qualified state no longer permits a later rejected training probe to overwrite
`stable.pt`. The current old `stable.pt` must not be assumed healthy. This repair
alone does not detect earlier anatomical deterioration with normal classification.

The candidate release `d020b440608b831477731584fd7ecd2dfeb28b63` adds explicit
model gradient clipping and records it in configuration, checkpoint identity,
reports and updates. Defaults retain existing behavior. A separately named HCP
Agent candidate uses clipping 0, matching the Original model optimizer recipe;
its shadow step uses the same setting, while policy clipping and gradient checks
remain enabled. Its complete data/code preflight and two-update full-model GPU
check passed. The candidate completed all 646 first-epoch updates, 582 policy
updates and all 223 validation subjects. Required gradient checks passed at every
update. All five trainable module groups changed parameters. The initial model
hash matches Original exactly. First-epoch validation AUC is 0.982470 versus
Original's 0.981821; accuracy is 0.677130 versus 0.695067. These mixed early results
do not establish an advantage. Longer stability remains unverified. This candidate also
includes the checkpoint qualification fix, so it is not a pure single-factor
clipping ablation. No superiority or repair of the old collapse is established.
Existing runs are not silently upgraded. See the
[recovery record](docs/curated-recovery-20261129.md).

The [third-epoch record](docs/status/2026-11-30-candidate-third-epoch.json)
contains full validation for the same 223 HCP subjects and epoch:

| Method | AUC | ACC | Brain Dice | Tissue Dice | Atlas Dice |
|:--|--:|--:|--:|--:|--:|
| Original | 0.985879 | 0.923767 | 0.932259 | 0.400007 | 0.285141 |
| Previous Agent | 0.982876 | 0.910314 | 0.946660 | 0.301947 | 0.150690 |
| Clipmatched Agent | 0.986204 | 0.928251 | 0.932031 | 0.440728 | 0.330091 |

The candidate's tissue and atlas overlap exceed Original at this epoch; its AUC
margin is only 0.000325 and does not establish a reliable advantage. Tissue Dice
fell from 0.472817 at epoch 2 to 0.440728. Segmentation loss fell 10.5 percent
while transferred foreground fell 11.2 percent, triggering the existing
`moving_target_shrinkage_risk` heuristic. Cloud readback confirmed this warning
and `waiting_for_turn` after the successful epoch handoff. The
[gradient-target trend record](docs/status/2026-11-30-candidate-third-epoch-trends.json)
keeps both the candidate trend and the matched Original comparison. Original
also shrinks its target, and the candidate still has greater target support and
better fixed-subject overlap at epoch 3. The warning warrants inspection; it does
not prove collapse or justify changing training. Long-term stability remains
unverified. These are fold 1 validation results; test data remains unused.

A [full-model CPU gradient decomposition](docs/registration-collapse-diagnostic.md#full-model-verification-november-30)
verified one candidate training sample at step 1938. Segmentation gradients to
extraction and registration flow entirely through the transferred target, as
specified by the current architecture. The partial gradients reconstruct the
total, and all observed gradients are finite. This confirms the path, not a
causal explanation or a repair. Checkpoint bytes and production training were
unchanged.

[Reward calibration](docs/reward-calibration.md) found CUDA gradient variation and
one tiny nonzero null reward, approximately 0.0000001192, through the production
primitive. This does not explain the larger historical reward differences or the
anatomical collapse. [Further causal controls](docs/coordination-next-experiment.md)
separate clipping, exploration and policy learning; unimplemented controls remain
explicitly marked. The augmented numerical path now runs null, fixed and learned action controls
from the same saved state, including gradient checks and model/policy updates.
The full-model CPU check completed: both nonzero proposals were shielded back to
Original coefficients, and all three rewards were zero. This verifies equal-action
agreement on one pair, not an accepted action's benefit or the cause of the CUDA
trace discrepancies. HCP's candidate is continuing epoch 4; ABCD remains in epoch 4.
Diagnostic Agents are advisory and cannot claim an automatic repair from a screening flag.

## Data readiness

The [data audit](docs/curated-data-status.md) checks all 12,595 approved subjects'
metadata and labels, all 45 split arrays, file fingerprints and sampled geometry.
The templates are fixed public MNI images, not cohort-fitted templates. Inputs use
a source brain mask to plan the grid, and tissue/AAL references are automatic.
Those preparation limits must be reported.

HBN pixel QC completed for all 1,719 subjects with zero read or computation errors.
The private review list contains 129 cases combining provenance ambiguity and
alignment warnings. No subject was deleted or automatically approved. The
[HBN source adapter, AAL package and approved folds](docs/hbn-readiness-plan.md)
remain pending. ABIDE and ADHD await replacement sources in the data registry.

## Operate and migrate

Use [campaign commands](docs/curated-campaign.md) and
[portable bundles](docs/portable-bundles.md). Keep immutable training code separate
from newer monitoring tools. Recheck GPUs before launching and retain complete
checkpoint identity when resuming. Do not start a second controller for the same
run paths. An arm's `budget_exhausted` marks a scheduled handoff; `needs_attention`
is a failure requiring investigation. Read the [capacity audit](docs/storage-capacity-audit.md)
before committing all 30 arms to the full budget. The current ZFS filesystem
compresses update logs to approximately 7.7 percent of logical size; the earlier
uncompressed capacity scenario overstates current host allocation. Destination
capacity must account for logical file sizes and sparse data expansion.

The [W&B project](https://forge.coreweave.com/wandb/soz223-lehigh-university/unibrain)
uses names containing `curated-v2`; the new HCP candidate uses `clipmatched-v2`.
Independent monitor heartbeats are deployed.
All 35 monitor services now include independent `quality/status` screening and
latest-validation replay on reconnect. Cloud readback at 00:28 UTC confirmed
AOMIC epoch 18 and an advisory segmentation loss/Dice discordance flag for ABCD.
HCP's new candidate had no flags in its two completed validation epochs; that
is not a long-term stability claim. Trainer processes were not restarted.
The advisory observer also reads pinned variant manifests directly. At 00:09 UTC,
its independent service recorded 71 validation diagnostic events with zero read
errors. It supersedes the earlier candidate-only observer; Original training was
not restarted. These deterministic screening events do not themselves modify
training or constitute automatic anatomical repair. See the
[variant observer instructions](docs/variant-campaign.md#observe-validation-quality).
Cloud run state describes the logging process; read `execution/status` for actual
training, validation, waiting or `needs_attention`. Worker liveness is checked;
waiting runs do not claim GPU activity. The heartbeat and cloud state were checked
again at 21:37 UTC. Monitoring persists independently of the PC connection.
The [frontend](https://soz223.github.io/UniBrain-Agent/) reads registered runs after
its backend connection is configured. Prepared cohorts currently launch through
the campaign CLI; retired default data remain blocked.

The private [HF repository](https://huggingface.co/fadefade/UniBrain-Agent) contains
five verified HCP exports: a two-update Original diagnostic, epoch 1 Original and
Agent models, and an Original export with history through epoch 15 whose selected
weights are from epoch 3, plus the new clipping-matched Agent at epoch 1.
The history-through-15 export must not be described as epoch 15 weights.
Pinned downloads and checksums passed; the diagnostic
also passed strict reconstruction of all 204 model tensors. These are early model
exports, not final converged releases. Full optimizer, policy and RNG snapshots
use private server-to-server transfer. An independent full-model continuation and
a two-arm campaign restore were verified. Subject data and credentials are absent
from GitHub and HF. See the [verification record](docs/status/2026-11-29-curated-verification.json).

The [earlier handoff](docs/status/2026-11-22-handoff.md) describes retired-data
experiments and historical Delta jobs. Do not mix their results with this campaign.
