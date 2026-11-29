# Curated cohort campaign

Updated 2026-11-29 EST. The current campaign uses the approved
`resample_v2_20261123` packages. Old data and old checkpoints remain archived.
Do not resume an old checkpoint against a different image version.

HCP (1113), ABCD (10554) and AOMIC (928) are eligible. ABIDE and ADHD await
replacement sources. HBN has downloaded images but has no approved training
package. See [the data audit](curated-data-status.md) for evidence boundaries.

## Start on another server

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
python scripts/run_prepared_campaign.py run /RUNS/new_campaign/campaign.json
```

Use an actual UUID from `nvidia-smi --query-gpu=uuid --format=csv,noheader`.
`prepare` creates a new directory and fifteen pair manifests. It does not start
training. Launch `run` in a persistent server session or scheduler allocation.
Within each fold, HCP, AOMIC and ABCD alternate matched epoch budgets. Fold 2
begins after fold 1 reaches its configured target. Each pair has Original and
Agent arms on the same GPU, with identical initial model weights, subject order,
data and validation rules. The default target is 1000 epochs, with patience 0.
For an independent allocation restricted to particular folds, use `--folds 2 3`
when preparing a separate campaign output.

The original arm uses the full paper implementation and per-image registration
normalization. The Agent arm retains those modules and adds the existing anchored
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

## Continue and monitor

Run the same campaign command to continue from each arm's `last.pt`. Optimizer,
RNG, coordinator and progress state are preserved. Live process locks reject a
second scheduler. Investigate a stale lock against its recorded PID before
removing it. GPU contention waits without changing model settings; a genuine
training error preserves its diagnostics and triggers bounded recovery.

`campaign_status.json` identifies the active dataset and fold. Each pair has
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

Cloud `crashed` status was observed for waiting runs while the monitor service
remained active and uploaded completed validation metrics. The old monitor had no
application logs between events when no GPU worker was present. This is evidence
of a monitoring gap, not confirmation of the cloud timeout mechanism. After
deployment, verify cloud heartbeat timestamps and `execution/status` separately
from training liveness and failures.

Test evaluation is opt-in and never drives coordinator rewards or selection.
Report five-fold means and sample SD only after all relevant folds have results.
Early two-update smoke checks establish execution, not convergence or accuracy.

The current deployment uses two lanes under the common experiment root:
`lanes/small/campaign.json` contains HCP and AOMIC; `lanes/abcd/campaign.json`
contains ABCD. Their pair paths refer to the common cohort directories. Each lane
owns a different GPU. Never start the master campaign while either lane is active.
The master lists the same runs and is an inventory, not a third controller.

Recent code provides a read-only status command. It can inspect the older pinned
training release without changing that release:

```bash
python scripts/campaign_status.py /RUNS/experiments/campaign.json
python scripts/campaign_status.py /RUNS/experiments/lanes/small/campaign.json --root /RUNS/experiments
```

The explicit trusted root permits a lane to reference shared pair directories;
paths outside that root remain rejected. Worker liveness comes from process
identity, independently of saved `running` text. The master has no scheduler PID
of its own when lanes run it. Pending folds remain pending; partial fold means
are not final five-fold results.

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
