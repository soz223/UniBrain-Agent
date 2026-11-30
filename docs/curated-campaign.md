# Curated cohort campaign

Updated 2026-11-29 UTC. The current campaign uses the approved
`resample_v2_20261123` packages. Old data and old checkpoints remain archived.
Do not resume an old checkpoint against a different image version.

HCP (1113), ABCD (10554) and AOMIC (928) are eligible. ABIDE and ADHD await
replacement sources. HBN has downloaded images but has no approved training
package. See [the data audit](curated-data-status.md) for evidence boundaries.
The [recovery record](curated-recovery-20261129.md) identifies the preserved
failed HCP Agent, the new clipping-matched candidate, and the verified handoff.

## Immutable worker releases

Use a fresh checkout of the recorded training tag on Windows or Linux:

```bash
git clone --config core.autocrlf=false --branch curated-v2-20261129 https://github.com/soz223/UniBrain-Agent.git UniBrain-training
git -C UniBrain-training rev-parse HEAD
```

The detached checkout must resolve to `f10bbcfb4ca980c027a196afd5b25e47db2359e8`.
This is an annotated tag, so `git rev-parse curated-v2-20261129` returns a tag
object; use `HEAD` or `curated-v2-20261129^{}` to identify its code commit.
The tag already includes LF rules for the release's Python and JSON files.
Fresh Windows checkouts with either autocrlf setting and a tag archive were checked:
all 153 release code hashes match, with no CRLF in those files. The recorded Linux
deployment passed the full code, source and dependency release check separately.

An existing Windows working tree may retain CRLF despite new attributes and a
clean Git status. Use a fresh checkout or the verified archive instead of rewriting
an active training tree. The release verifier hashes code bytes exactly; source
files from upstream have their own documented LF normalization. Do not change the
expected release hashes to make a mismatched checkout pass. Keep newer monitoring
and migration tools in a separate checkout from this immutable training code.

Install
`requirements-upstream.txt` in Python 3.10. Bootstrap the pinned original source
with `python scripts/bootstrap.py --source reg_unibrain`. Copy the authorized
prepared dataset trees, including `dataset_registry.json`, templates, masks and
all five original index sets. The registry uses paths relative to its own folder.
On Windows use the environment's `Scripts/python.exe`; on Linux use `bin/python`.
Replace the example paths and GPU UUID with destination values. Dependencies must
also match the release, including the recorded CUDA build of PyTorch.

```bash
python scripts/run_prepared_campaign.py prepare \
  --registry /DATA/dataset_registry.json --output /RUNS/new_campaign \
  --source /CODE/sources/reg_unibrain --gpu GPU_UUID --epochs 1000
```

Use an actual UUID from `nvidia-smi --query-gpu=uuid --format=csv,noheader`.
`prepare` creates a new directory and fifteen pair manifests. This generator
describes a fresh homogeneous f10 campaign; it does not construct the current
mixed-release variant or start training. Its legacy run command is
`python scripts/run_prepared_campaign.py run /RUNS/new_campaign/campaign.json`.
Use a separate output and allocation if launching that experiment. Each pair
has Original and Agent arms on the same GPU, with identical initial model weights,
subject order, data and validation rules. The target is 1000 epochs, with patience 0.
For an independent allocation restricted to particular folds, use `--folds 2 3`
when preparing a separate campaign output.

The f10 Original arm uses the full paper implementation and per-image registration
normalization. Its Agent arm retains those modules and adds the existing anchored
gradient coordinator, training-subject classification-advantage reward, bounded
actions, clipping and bootstrap. This compares the full coordinator configuration;
it is not an isolated ablation of one learned scalar. Better Agent performance
has not been established.

The loader maps the master array and reads the retained indices. It validates
source checksums, family or subject separation, label mapping, templates and
reference validity. A Linux hash cache outside the data avoids rereading the
entire master on every epoch restart. Windows performs fresh hashes. Keep the
audited dataset and metadata immutable after launch; changing either intentionally
invalidates checkpoint identity. Updating a dataset requires a new experiment.

## Current controller layout

The current small-GPU lane is
`/RUNS/experiments/lanes/small_clipmatched_v2/campaign.json`. It uses the separate
variant controller at `c5b4fa9d07dc691db312f7043f923933b63d95a2`. Its HCP group
binds the existing f10 Original outputs to the new Agent release
`d020b440608b831477731584fd7ecd2dfeb28b63`; its AOMIC group keeps both f10 arms.
The new HCP Agent uses model clipping 0, matching Original and its shadow update,
and includes the stable-checkpoint qualification repair. This candidate has its
own outputs and monitoring identity. Better performance has not been established.

`lanes/small/campaign.json` and `lanes/aomic_resume_20261129/campaign.json` are
retired controllers. Preserve their state and logs, and do not restart them.
`lanes/abcd/campaign.json` continues with the legacy controller on its separate
GPU. The master `experiments/campaign.json` is an inventory of the original runs;
it is not another scheduler and does not represent the new HCP variant. Starting
it alongside these lanes would overlap their output ownership.

From a separate checkout of the pinned variant controller, use these exact CLI
forms. `/CODE` and `/RUNS` are destination placeholders:

```bash
python /CODE/controller/scripts/run_variant_campaign.py plan /RUNS/experiments/lanes/small_clipmatched_v2/campaign.json
python /CODE/controller/scripts/run_variant_campaign.py validate /RUNS/experiments/lanes/small_clipmatched_v2/campaign.json
python /CODE/controller/scripts/run_variant_campaign.py run /RUNS/experiments/lanes/small_clipmatched_v2/campaign.json
```

`plan` reads progress and ownership. `validate` verifies every worker release,
upstream source and dependency fingerprint; use it as a launch gate after the
previous owner has exited. Existing leases make validation fail while a controller
is active. Also inspect `blocked_groups`: a validated release can still contain a
failed pair. `run` acquires exclusive ownership and schedules eligible groups.
See [the variant manifest reference](variant-campaign.md) for release bindings,
preserved Original jobs and predecessor ownership requirements.

Each group has its own next unfinished fold and next complete epoch. After one
epoch, the cursor advances to the next eligible group. A group advances to its
next fold after its current pair completes 1000 epochs. For example, an Original
at epoch 15 is skipped while its new Agent completes epoch 1; AOMIC can complete
epoch 17 on the following turn. Compare the two arms at the same completed epoch.
An epoch requires both its optimizer-step budget and completed validation.

The new controller records `controller_state/state.json` and
`controller_state/events.jsonl` beneath its lane. These contain the active group,
cursor, completed turns, release evidence and persistent quarantine. A failed pair
is quarantined; other eligible groups continue. If all unfinished groups are
blocked, the controller returns `needs_attention`. Restarting the same state does
not clear quarantine. A repaired experiment needs a reviewed manifest and new
controller state, with the failed evidence retained.

## Continue and monitor

After a clean service stop, run the same variant `run` command with the same
controller code, campaign manifest and state directory. It resumes each arm's
`last.pt`, including optimizer, RNG, coordinator and within-epoch position. Existing
completed budgets are skipped. The verified AOMIC checkpoint at step 8928 is
32 updates into epoch 17; its next target is 9452, leaving 524 updates. This is a
continuation of the existing AOMIC experiment.

Before restarting, inspect the service and `plan`; confirm the former controller
and workers have exited. Start the existing service if its unit remains available,
or recreate the independent service with the unchanged `run` command. Never start
another owner while the service is active. Controller leases protect every output,
including a shared Original referenced through another pair manifest. Pair and
supervisor locks provide additional checks. A legacy scheduler does not understand
the new leases, so its retired lanes must remain stopped. After a crash, verify
the recorded host, PID and actual process ownership before reviewing stale locks;
the programs do not steal or delete them automatically.

All current jobs retain 1000 epochs, patience 0 and no wall-time budget. There is
no fixed controller-turn limit. GPU contention waits without spending recovery
attempts. Recoverable failures allow at most two consecutive restarts; at least
100 new updates reset that counter. Stability recovery is limited to three
attempts, and the same failed gradient path is not replayed indefinitely. These
are failure safeguards, not validation early stopping or convergence criteria.

The current small lane runs as `unibrain-curated-small-v2.service`, independently
of the PC, VS Code and SSH. User lingering is enabled and its runtime limit is
infinite. The service is transient with `Restart=no`; server reboot or controller
process failure requires a verified restart. A deployment needing automatic
service recovery should define and review that policy separately.

Legacy lanes use `campaign_status.json`; the variant lane uses the controller
state described above. Each pair has
`queue.json`; each arm has `report.json`, `updates.jsonl`, `health.json`,
`supervisor_events.jsonl`, `last.pt` and a validation-selected `best.pt`.
An arm's `budget_exhausted` means it yielded its matched epoch budget.
`needs_attention` is a real failure, not success or convergence.

`scripts/wandb_monitor.py` publishes allowlisted aggregate curves and GPU usage
from a separate process. Its JSON config specifies `path`, `name`, `dataset`,
`method`, `fold`, `group`, `entity` and optional `project`. Credentials remain in
the server's W&B login. It requires no persistent PC connection.

The monitor emits a separate heartbeat every polling interval, including while a
recorded run waits for its turn. `execution/status` distinguishes training,
validation, recorded waiting, missing source access, and diagnostics requiring
attention. A live monitor does not establish a live trainer. Linux worker checks
match the PID's trainer script and output directory; unavailable process evidence
on Windows or a remote shared filesystem remains unknown. GPU metrics require a
verified live worker. Future folds with no report do not create W&B runs. The
heartbeat uses wall time and never advances the optimizer or epoch axes.

Model quality is reported separately through `quality/status`, `quality/issues`
and the numeric `quality/review_recommended` indicator. The same deterministic
supervision rules inspect at most the last five saved validation epochs. A value
of 1 recommends review, 0 means no screening flags in that window, and -1 means
the reader lacks sufficient evidence. Missing history, missing metrics, invalid
history and unavailable source access remain explicit states. A standalone
remote reader without the screening module reports quality as unavailable while
continuing its existing scalar telemetry.

These fields are advisory only. They do not change losses, checkpoints, optimizer
state or scheduling. A running worker can simultaneously have a quality warning;
no flags do not establish anatomical correctness, convergence or superiority.
The quality epoch identifies the most recent completed validation, which can lag
the epoch currently being trained.

On reconnection, the monitor republishes the latest saved validation if that
epoch is absent from its current upload batch. This repairs a stale cloud summary
when the local cursor advanced before the previous process finished uploading.
An already delivered epoch may be logged again with identical values. This is
not an exactly-once guarantee for every optimizer-step event; complete source
logs remain the authoritative record.

Cloud `crashed` status was observed for waiting runs while the monitor service
remained active and uploaded completed validation metrics. The old monitor had no
application logs between events when no GPU worker was present. This is evidence
of a monitoring gap, not confirmation of the cloud timeout mechanism. After
deployment, verify cloud heartbeat timestamps and `execution/status` separately
from training liveness and failures.

Test evaluation is opt-in and never drives coordinator rewards or selection.
Report five-fold means and sample SD only after all relevant folds have results.
Early two-update smoke checks establish execution, not convergence or accuracy.

Recent code provides a read-only status command. It can inspect the older pinned
training release without changing that release:

```bash
python scripts/campaign_status.py /RUNS/experiments/campaign.json
python scripts/campaign_status.py /RUNS/experiments/lanes/abcd/campaign.json --root /RUNS/experiments
```

The explicit trusted root permits a lane to reference shared pair directories;
paths outside that root remain rejected. Worker liveness comes from process
identity, independently of saved `running` text. The master has no scheduler PID
of its own when lanes run it. This status CLI uses the legacy `pairs` manifest
schema; use the variant controller's `plan` and state files for
`small_clipmatched_v2`. Pending folds remain pending; partial fold means are not
final five-fold results.

The monitor API and campaign status also return `agent_state`. Its policy counter
comes from the newest report or update record; a positive counter establishes
recorded policy optimization, not current worker liveness or improved accuracy.
A newer zero counter is retained after a policy reset. The latest recorded
training probe is evaluated with the trainer's eligibility rule: finite
classification loss below 5 and predicted positive fraction strictly between
0.05 and 0.95. This checks collapse on training subjects; it does not establish
validation performance or convergence. Missing probe metrics remain unknown.

`stable_checkpoint.present` only records that `stable.pt` exists. Monitoring does
not load or validate that checkpoint, and its presence does not certify the
current model as stable. Read the latest probe, gradient checks and live worker
health separately. The raw `report.stability.bootstrap` field may retain an
initial false value, or be absent after resume, even when policy updates and later
eligible probes are recorded. The adapter preserves the report and does not use
that field as an activation gate. Existing UI training animations use recorded
gradient policy telemetry, not the raw bootstrap flag.

## Transfer results

Use [portable bundles](portable-bundles.md) for checksummed private HF model and
aggregate-curve exports, or private server-to-server continuation snapshots.
HF model exports deliberately omit optimizer and coordinator state. To continue
the exact experiment, transfer the private run snapshot, immutable code release,
approved data, and regenerate machine-local path manifests. Never mix data
versions or disable identity checks to force a resume.

For the current mixed-release lane, transfer both immutable worker releases,
the pinned controller checkout, upstream source, release manifests, and all
referenced Original and Agent continuation outputs. Regenerate absolute worker
Python, source, `cwd` and output paths for the destination. Recompute pair-manifest
and campaign-manifest hashes from those destination manifests; preserve the
verified code and data hashes. A preserved Original job must still match its
destination source-pair job dictionary exactly.

Changed paths change the campaign hash, so create a new destination controller
state directory and retain the old state as provenance. Do not edit its saved
hash to bypass identity checks. Progress is reconstructed from the transferred
reports and full resume checkpoints. Review failed or quarantined runs explicitly
before including them. Rebuild predecessor ownership metadata for the destination
after confirming source owners are stopped; source-machine PIDs are not destination
ownership evidence. Run `plan`, inspect conflicts and `blocked_groups`, then run
`validate` before starting one independent owner. Keep the old HCP Agent failure
separate from the new candidate, as documented in the [recovery record](curated-recovery-20261129.md).
