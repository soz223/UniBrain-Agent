# Operations handoff

Checked 2026-11-30 UTC. This records the data audit, scheduler repair, running
experiments and migration deliverables. It does not declare the 1000-epoch
experiments complete or establish an Agent performance advantage.

The deployment and migration checks below are complete for the currently
approved cohorts. Long training remains active. The [02:10 UTC process readback](status/2026-11-30-continuation-readback.json)
verified AOMIC Original epoch 21 and ABCD Agent epoch 4 as actual live workers,
with nine completed controller turns and no quarantined pairs. HCP's candidate
completed epoch 5 with all 3230 gradient checks passing. HBN remains ineligible
because the completed audit found unresolved source and alignment issues;
preparing it is a separate pending data decision.

The final isolated numerical diagnostic completed six full-model controls with
repeatable within-branch model/Adam states and rewards. Both nonzero actions
changed the update, but their measured advantages were zero or about 0.0000001183.
See the [repeatability evidence](status/2026-11-30-coordination-repeatability-summary.json).
This is execution and CPU repeatability evidence, not a successful scientific
claim of improved accuracy, anatomical quality or long-term stability.

| Requirement | Verified evidence | Boundary |
|:--|:--|:--|
| Check newly curated cohorts | Registry and all 12,595 approved subject metadata records were audited; all 45 split-index arrays were checked. HBN pixel QC completed 1,719 of 1,719 cases. | Geometry checks on approved masters sampled 27 subjects. HBN still needs provenance/alignment review and prepared folds. ABIDE and ADHD replacement sources remain pending. |
| Repair scheduling and continue training | The variant controller completed nine turns with no quarantined pairs, completed HCP candidate epoch 5 and both AOMIC arms at epoch 20, then launched AOMIC epoch 21. ABCD Agent continues epoch 4 on the other GPU. | This verifies actual continuation and rotation, not indefinite fault-free operation. Controller restart after a host failure remains an operator action. |
| Preserve complete Original and Agent training | All approved cohorts have full-model Original and Agent results; each planned arm retains a 1000-epoch budget and gradient checks. The new candidate uses the complete original architecture and has 3230 checked model updates and 3166 policy updates. | Later folds are pending. The new HCP candidate has five completed validation epochs. It has not established long-term stability or superiority. |
| Preserve previous results | Failed HCP Agent checkpoint/report files and the retained AOMIC continuation checkpoint still exist. The Original release passed its 153-file verification; the candidate passed its 164-file verification. | Old and new candidate results are separate experiments and must not be pooled. |
| Publish portable code and instructions | GitHub contains pinned releases, training, diagnostic and transfer commands, Windows/Linux checks, and dated handoff records. Current monitors distinguish execution from quality screening. | Mixed-release experiments require the documented per-run continuation route; homogeneous campaign transfer is separately supported. |
| Verify private continuation | An independently restored full-model run advanced from step 2 to 66 with optimizer and policy updates. The two-arm campaign restore preserved recorded file bytes and algorithm arguments. | This is a cross-path continuation test, not a bitwise training-trajectory equivalence claim or a new-machine CUDA benchmark. |
| Provide HF model and log packaging | Five private model exports were uploaded and downloaded with manifest/file verification. Live readback confirmed the private repository and the same five manifest digests. The candidate's downloaded 204 tensors matched its selected source model exactly. | HF exports contain model tensors and aggregate curves. Full optimizer, policy and RNG state stays in private continuation bundles. They are not final converged models. |

The [initial snapshot](status/2026-11-30-operations-snapshot.json) contains dated
validation records and cloud-monitor readback. Newer matched results are in the
[AOMIC epoch 20 record](status/2026-11-30-eighth-rotation.json) and
[HCP candidate epoch 5 record](status/2026-11-30-candidate-fifth-epoch.json). The
[continuation verification](status/2026-11-29-curated-verification.json) records
the independent restore tests; the remote preliminary `verification.json`
predates the GPU continuation and is superseded by `migration_evidence.json`
and the restored trainer report.

The latest model-monitor change, commit `d7b1148`, passed 22 focused tests and
[Core checks](https://github.com/soz223/UniBrain-Agent/actions/runs/46328954147)
on Linux Python 3.10, Linux Python 3.12 and Windows Python 3.12. All three jobs
were confirmed successful at 00:33 UTC. Earlier monitor and storage commits
also passed these platforms. No training release was changed by monitoring updates.

## Continuing experiments

The [configuration recheck](status/2026-11-30-training-configuration-audit.json)
inspected all 20 pair manifests and 35 distinct run configurations, including the
five new HCP candidates and the retained previous configurations. Every command
keeps the full original architecture, 1000 epochs, patience 0, enabled gradient
checks and resumable checkpoints, with no job wall-time limit. Reused Original
job dictionaries match exactly. This audits settings; it does not mean all folds
are running or completed. The active replacement lane excludes previous HCP
Agent configurations.

At 01:47 UTC, the remote HF repository was still private with five export
manifests. At 01:50 UTC, all downloaded payloads passed checksum and sanitized
metadata verification using the current maintenance tool. The remote and local
manifest sets matched exactly; see the [migration readback](status/2026-11-30-migration-readback.json).
Both immutable training releases also passed their complete 153-file and 164-file
code/dependency checks. The existing private restore evidence remains step 2 to 66
with model and policy updates; it was not rerun during this readback.

Training remains managed on the server with no current wall-time limit. Inspect
`execution/status` and worker liveness before assuming a waiting cloud run has
stopped. A worker's `budget_exhausted` can be an epoch handoff. The diagnostic
observer and W&B monitor do not alter model parameters or losses.

The legacy Agent is worse than Original on the matched AOMIC and ABCD validation
results. HCP's new candidate has promising early tissue and atlas overlap, but
its third-epoch AUC is essentially tied with Original. Its epoch 2 to 3 tissue
Dice decline triggered the existing moving-target warning; see the
[matched third-epoch audit](status/2026-11-30-candidate-third-epoch-trends.json). Continue the recorded
configuration and evaluate later matched epochs before deciding whether to
extend that candidate to other cohorts. Do not replace archived outcomes with
new candidate results or use test labels to choose these changes.

HBN's 129-case union of source-provenance and alignment review findings remains
unresolved. These cases were retained, not silently excluded. HBN and replacement
ABIDE/ADHD data are not yet eligible under the current dataset registry. Follow
the [data status](curated-data-status.md) and [HBN preparation plan](hbn-readiness-plan.md)
before admitting another cohort.

Use [HANDOFF](../HANDOFF.md) as the entry point, the
[campaign runbook](curated-campaign.md) for training, and the
[portable bundle guide](portable-bundles.md) for transfer. Storage planning must
distinguish current compressed allocation from logical migration size as detailed
in the [capacity audit](storage-capacity-audit.md).

## Subsequent full-model diagnostic

At 00:52 UTC the isolated CPU supervision-path diagnostic completed on the new
HCP candidate's step 1938 snapshot in 158.9 seconds. All observed paths were
finite; the two partial derivatives reconstructed the total within 0.0000000442
relative error. Snapshot bytes were preserved and CUDA remained uninitialized.
See the [measured gradient decomposition](registration-collapse-diagnostic.md#full-model-verification-november-30).
This adds evidence for the suspected moving-target mechanism, not proof of a
causal training failure or successful repair. At 00:55 UTC the actual GPU clients
were AOMIC Agent (epoch 19) and ABCD Agent (epoch 4); the same variant controller
remained active. Original training code was unchanged.

The diagnostic implementation at `abeaa5a` passed
[Core checks](https://github.com/soz223/UniBrain-Agent/actions/runs/46331251439)
on all three Linux/Windows jobs. The subsequent advisory-context adapter passed
35 related local tests and an actual deterministic review of the measured report.
Its own full CI is tracked separately. This review did not invoke an LLM and does
not establish autonomous training repair.
