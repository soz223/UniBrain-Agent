# Independent variant campaigns

Updated 2026-11-29 UTC.

`scripts/run_variant_campaign.py` schedules several paired experiments on one GPU. Each group receives its own next complete epoch, then yields to the next eligible group. Folds advance within a group only after its current fold reaches the configured epoch budget.

For a pair with an existing Original at epoch 15 and a fresh Agent, the first turn trains the Agent through epoch 1. Another pair at epoch 14 receives epoch 15 on its next turn. The Original at epoch 15 retains its existing output, checkpoints, and historical results. Compare records from the same completed epoch during catch-up.

## Commands

```bash
python scripts/run_variant_campaign.py plan campaign.json
python scripts/run_variant_campaign.py validate campaign.json
python scripts/run_variant_campaign.py run campaign.json
```

`plan` reads progress and reports the next turns, ownership conflicts, and failed pairs. `validate` also verifies each worker's code, upstream source, and installed dependencies with that worker's Python interpreter. Both modes are read-only. `run` obtains exclusive leases and delegates each epoch to the existing paired trainer, including its initialization identity checks, GPU availability check, checkpoint resume, and bounded recovery rules.

## Manifest

```json
{
  "version": 1,
  "state_dir": "controller_state",
  "predecessors": [{"lock": "../previous/campaign.lock", "pid": 12345}],
  "releases": {
    "baseline": {
      "code": "../../../code_baseline",
      "source": "../../../sources/reg_unibrain",
      "manifest": "../../../baseline_release.json",
      "sha256": "REPLACE_WITH_MANIFEST_SHA256",
      "commit": "DECLARED_SOURCE_COMMIT"
    },
    "variant": {
      "code": "../../../code_variant",
      "source": "../../../sources/reg_unibrain",
      "manifest": "../../../variant_release.json",
      "sha256": "REPLACE_WITH_MANIFEST_SHA256",
      "commit": "DECLARED_SOURCE_COMMIT"
    }
  },
  "groups": [{
    "name": "hcp_agent_variant",
    "pairs": [{
      "manifest": "../../variants/hcp_agent_variant/round1/paired_manifest.json",
      "sha256": "REPLACE_WITH_PAIR_SHA256",
      "releases": {"original": "baseline", "agent": "variant"},
      "preserved_jobs": {
        "original": {
          "manifest": "../../hcp/round1/paired_manifest.json",
          "sha256": "REPLACE_WITH_ORIGINAL_PAIR_SHA256",
          "job": "original"
        }
      }
    }]
  }],
  "excluded_pairs": [{"variant": "previous_agent", "reason": "Retained failure awaiting diagnosis"}]
}
```

Manifest reference paths are relative to `campaign.json`, unless absolute. Worker `cwd`, `output`, Python executable, training script, and source paths are absolute in the imported pair manifests. Regenerate these paths when migrating and verify the destination releases. An existing Original job can be bound to its original pair manifest with `preserved_jobs`; its complete job dictionary must match exactly. No training arguments are rewritten by this controller. The paired trainer alone adds its resume checkpoint and current step budget.

The `commit` field declares source provenance. Content hashes and dependency fingerprints provide the executable release verification. A separate orchestration checkout can coordinate different immutable worker releases. Its script, paired runner, supervisor, and lifecycle hashes are recorded in controller state; restarting changed orchestration code against that state is rejected.

## Observe validation quality

The advisory observer can read this same variant campaign directly. It verifies
each pair manifest and both arm release-manifest checksums before reading saved
validation reports. Code and dependency verification remains the controller's
`validate` responsibility. The observer does not load weights, inspect test data,
change training, or make provider calls.

```bash
python scripts/monitor_supervision.py CAMPAIGN_JSON --root TRUSTED_INPUT_ROOT --output SEPARATE_OBSERVER_DIRECTORY --once
python scripts/monitor_supervision.py CAMPAIGN_JSON --root TRUSTED_INPUT_ROOT --output SEPARATE_OBSERVER_DIRECTORY --interval 60
```

Choose a trusted root containing the campaign, pair manifests, release manifests
and run reports. Place the observer output outside that root. It records each
arm and matched-epoch comparison separately, binds events to release identities,
and resumes without duplicating unchanged observations. Changed or missing pins
produce explicit errors; other pairs remain observable. Existing single-release
campaigns remain supported.

These are deterministic screening rules for discordant segmentation loss and
overlap, including shrinking supervision targets. They are not causal diagnoses
or automatic repairs. An observer process being alive does not establish healthy
training: inspect its errors and the saved event issues as separate quantities.

## Ownership and failures

Before takeover, the previous controller must have exited and removed its lock. List its PID and lock in `predecessors`. A live PID is conservatively blocking, including PID reuse. This script does not terminate the previous controller or remove its locks. A legacy controller does not understand the new leases and must remain stopped after ownership transfer.

An exclusive controller lock and a sibling lease for every output prevent two cooperating controllers from sharing an Original output, even through different pair manifests. Leases are placed beside output directories so a fresh training directory remains absent until its trainer starts. Existing pair locks, supervisor locks, and live recorded workers also block that pair. Lock files are never silently stolen after a crash.

Full-epoch progress requires both sufficient optimizer steps and a completed validation epoch. A two-step smoke validation does not complete an epoch. Any `failed` or `needs_attention` status is recorded in a persistent quarantine. The controller continues other eligible groups and does not retry the quarantined pair. A repaired experiment needs a reviewed new controller manifest and state directory; failed files and the old controller state remain available.

`controller_state/state.json` records progress, cursor, source manifests, release evidence, and quarantine reasons. `events.jsonl` records starts, completed epochs, failures, and rotation. Status becomes `needs_attention` when unfinished groups are all blocked. A stop returned by the paired trainer stops the campaign.

## Monitoring identity

Register a new variant under a new frontend experiment ID and separate fold run IDs. Keep the existing Original experiment and failed Agent experiment. Reference the existing Original in comparison provenance; do not duplicate its results under a new baseline ID.

W&B monitor names determine run IDs. Use a new variant group, unique per-fold names, and new cursor files. The current monitor publishes dataset, fold, method, and data version in its config; retain additional release, baseline-reference, and intervention provenance in the experiment manifest. Do not imply those extra fields are already displayed by W&B.
