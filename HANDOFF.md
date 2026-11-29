# Research handoff

Updated 2026-11-29 00:12 EST (05:12 UTC). This is a dated operator handoff.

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

The first full HCP Original epoch evaluated all 223 validation subjects at
05:04 UTC: AUC 0.981821, accuracy 0.695067, sensitivity 0.326733 and specificity
1.0. Ranking is already informative, but the fixed classification threshold is
strongly biased toward female predictions. AUC alone does not establish balanced
classification. Agent training is active; no matched full validation result was
available at this handoff timestamp. Formal test evaluation remains untouched.

The Agent uses local trainable actors and critics with measured task gradients,
guarded adjustments to original coefficients and training-subject classification
advantage. Recorded actions alter actual backward gradients. Its reward compares
a clipped shadow step from the same Agent state, not the independently trained
Original arm. Better validation performance remains unestablished. See the
[coordination audit](docs/training-coordination-audit.md).

## Operate and migrate

Start with [campaign commands](docs/curated-campaign.md) and
[portable bundles](docs/portable-bundles.md). Training paths and GPU UUIDs are
machine-local configuration. Check the data registry and GPU availability before
launch. Preserve the training release and checkpoint identity when continuing.
An arm's `budget_exhausted` marks a scheduled handoff, not overall termination.

The [W&B project](https://forge.coreweave.com/wandb/soz223-lehigh-university/unibrain)
uses names containing `curated-v2`, grouped by cohort and arm. Monitoring runs as
server services independently of a PC connection. The
[frontend](https://soz223.github.io/UniBrain-Agent/) reads the backend experiment
registry after its server connection is configured.

The private [Hugging Face repository](https://huggingface.co/fadefade/UniBrain-Agent)
contains a diagnostic HCP Original model export. Upload, pinned-revision download
and strict reconstruction of all 204 tensors passed. This is a two-update model,
not a trained release. HF exports omit subject records and continuation state;
full optimizer, policy and RNG snapshots use private server-to-server transfer.
Dataset images and credentials are not stored in GitHub or HF.

The [earlier handoff](docs/status/2026-11-22-handoff.md) describes retired-data
experiments and historical Delta jobs. Its metrics must not be mixed with this
campaign.
