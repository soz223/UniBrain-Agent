# Research handoff

Updated 2026-11-29 01:51 EST (06:51 UTC). This is a dated operator handoff.

## Active experiments

The approved `resample_v2_20261123` delivery contains HCP (1,113 subjects), AOMIC
ID1000 (928) and ABCD (10,554), all for sex classification. Each has five retained
folds. HCP and ABCD isolate families; AOMIC has subject isolation only.
See the [data audit](docs/curated-data-status.md) for preparation and annotation
boundaries. ABIDE and ADHD await replacement sources. HBN requires the
[source alignment checks](docs/hbn-readiness-plan.md) before training.

Thirty run configurations compare full Original UniBrain and the Agent across
the three cohorts and five folds. Both arms start with matched model weights,
use the same subjects and evaluator, and target 1000 epochs with patience 0.
This is a target, not a completed result. Fold 1 is active; later folds are queued.

MAIR01 runs two independent lanes. One GPU alternates HCP and AOMIC pairs; the
second runs the ABCD pair. Each pair alternates matched epoch budgets on one GPU.
Old checkpoints, logs and retired data remain intact. No old-data checkpoint was
resumed against these new images. The Delta authenticated connection was absent
at this check; no current Delta result is claimed.

The immutable training snapshot is
`f10bbcfb4ca980c027a196afd5b25e47db2359e8`, tagged `curated-v2-20261129`.
Its [release manifest](deploy/paired_continuation/releases/curated_20261129.json)
pins code, upstream bytes and training dependencies. Later monitoring, export,
test and documentation commits do not change running model code.

## Verified execution

All six cohort/arm combinations passed two full-model updates with finite input
and parameter gradients and measured optimizer changes. These checks completed
no epoch validation. An independent HCP Agent restoration moved data, source,
code and outputs to new paths and continued from step 2 to 66. Adam counters,
coordinator replay and policy updates continued, with no gradient recovery or
worker restart. This verifies continuation, not bitwise trajectory equivalence.
See [aggregate verification evidence](docs/status/2026-11-29-curated-verification.json).

The latest matched complete validation epoch is epoch 2 for HCP and AOMIC:

| Cohort | Validation subjects | Original AUC | Agent AUC | Original ACC | Agent ACC |
|:--|--:|--:|--:|--:|--:|
| HCP | 223 | 0.982065 | 0.982308 | 0.914798 | 0.892377 |
| AOMIC | 186 | 0.971736 | 0.923781 | 0.897849 | 0.827957 |

HCP Original also completed epoch 3, with AUC 0.985879 and ACC 0.923767.
Do not compare that later state against Agent epoch 2 as a matched result.
ABCD Original completed epoch 1 on all 2076 validation subjects: AUC 0.849867
and ACC 0.767341. Its Agent arm is training the corresponding epoch.
These are fold 1 validation
results, not five fold estimates or test results. Formal test evaluation remains
untouched. See the [early training record](docs/curated-early-training-20261129.md)
for anatomical metrics and supervision diagnostics.

The Agent uses local trainable actors and critics with measured task gradients,
guarded adjustments to original coefficients and training-subject classification
advantage. Recorded actions alter actual backward gradients. Its reward compares
a clipped shadow step from the same Agent state, not the independently trained
Original arm. Better validation performance remains unestablished. See the
[coordination audit](docs/training-coordination-audit.md).
The [first two HCP epochs](docs/hcp-coordination-behavior-2026-11-29.md)
show actual coefficient changes and an unresolved nonzero reward when a proposal
is rejected. That control discrepancy needs isolated calibration before attributing
the small AUC difference to learned coordination.
An isolated full-model CPU calibration now verifies matching raw and clipped
gradients, Adam updates and repeated scores for one fixed training pair. Null
reward was zero. The diagnostic used documented CPU affine constants and cannot
explain the remaining CUDA discrepancy. Running GPU code was unchanged.

An independent server service continuously reviews saved anatomical validation
trajectories. It records loss and Dice disagreements, target foreground changes
and paired comparisons. It uses deterministic rules, makes no LLM calls and
cannot alter training. See [supervision diagnosis](docs/supervision-trend-diagnosis.md).

## Operate and migrate

Start with [campaign commands](docs/curated-campaign.md) and
[portable bundles](docs/portable-bundles.md). Training paths and GPU UUIDs are
machine-local configuration. Check the data registry and GPU availability before
launch. Preserve the training release and checkpoint identity when continuing.
An arm's `budget_exhausted` marks a scheduled handoff, not overall termination.
Before a long deployment, read the [storage audit](docs/storage-capacity-audit.md).
At the observed logging rate, the full 1000 epoch campaign has limited headroom
on the current shared filesystem. Sparse dataset files can also occupy more
space after migration than their current allocated disk blocks suggest.

The [W&B project](https://forge.coreweave.com/wandb/soz223-lehigh-university/unibrain)
uses names containing `curated-v2`, grouped by cohort and arm. Monitoring runs as
server services independently of a PC connection. The
[frontend](https://soz223.github.io/UniBrain-Agent/) reads the backend experiment
registry after its server connection is configured.

The private [Hugging Face repository](https://huggingface.co/fadefade/UniBrain-Agent)
contains three verified HCP exports: a two-update Original diagnostic and the
epoch 1 Original and Agent models. All passed pinned-revision download and
checksum verification. The diagnostic additionally passed strict full-model
reconstruction of all 204 tensors. These are early checkpoints, not converged
releases. HF exports omit subject records and continuation state. Full optimizer,
policy and RNG snapshots use private server-to-server transfer. Both individual
GPU continuation and a two-arm campaign restore were verified. Dataset images
and credentials are not stored in GitHub or HF.

The [earlier handoff](docs/status/2026-11-22-handoff.md) describes retired-data
experiments and historical Delta jobs. Its metrics must not be mixed with this
campaign.
