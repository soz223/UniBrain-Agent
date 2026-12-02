# Memory budgeted GPU sharing

Implemented 1 December 2026. This is an opt in controller for independent
experiments on one physical GPU. Existing serial controllers, deployed worker
releases and running campaigns are unchanged. The default concurrency remains
one. No H100 throughput measurement is claimed.

## Prepare on the destination server

Use a fresh checkout and environment following [deployment](deployment.md).
Bootstrap the pinned UniBrain source and copy the approved dataset registry,
masters, templates and retained splits. Generate manifests on the destination
so interpreter, source, GPU UUID and output paths resolve there. Runtime
manifests and pool credentials remain private.

```bash
python scripts/bootstrap.py --source reg_unibrain
nvidia-smi --query-gpu=index,uuid,name,memory.total --format=csv
python scripts/run_shared_campaign.py prepare --registry /DATA/dataset_registry.json --source /CODE/sources/reg_unibrain --output /RUNS/h100_shared --gpu GPU_UUID --epochs 1000 --max-workers 2 --worker-memory-mib 24576 --reserve-mib 8192
python scripts/run_shared_campaign.py plan /RUNS/h100_shared/shared_campaign.json
python scripts/run_shared_campaign.py inspect /RUNS/h100_shared/shared_campaign.json
python scripts/run_shared_campaign.py validate /RUNS/h100_shared/shared_campaign.json
python scripts/run_shared_campaign.py run /RUNS/h100_shared/shared_campaign.json
```

Replace the placeholder paths and UUID. `prepare` rejects an existing output
directory. It creates the prepared pair manifests and a `shared_campaign.json`
bound to an exact worker release fingerprint. Only approved registry datasets
are included. `--folds 1` limits preparation to one fold if desired. The pair
generator retains its existing training settings; GPU sharing changes resource
scheduling, not loss functions, clipping policy or model architecture.

`plan` reads configuration and recorded progress. `inspect` reads live NVIDIA
telemetry and estimates available slots without allocating GPU memory.
`validate` checks worker releases and output ownership. `run` starts the pool.
Do not run the generated legacy `campaign.json` controller simultaneously.

Each Original, Agent or fold has a separate process and output directory.
Original and Agent can run together, and independent folds can run together.
Workers first complete the existing two update gradient verification, then
resume to an epoch boundary under the existing training supervisor. Paired
initialization identities and completed validation epochs remain checked.
Scheduling rotates pending experiment epochs; it does not change batch size
or combine subjects into a distributed optimizer update.

## Memory admission and ownership

`worker_memory_mib` is a conservative peak budget for one experiment, including
training, validation and Agent diagnostics. `reserve_mib` is global headroom.
The controller caps concurrent workers by all three constraints:

1. The configured `max_workers` limit.
2. Total memory after headroom and complete worker reservations.
3. Current free memory after reserving the part of every active worker's peak
   budget that it has not allocated yet.

A process waiting to load its model already consumes a complete reservation.
The example reserves 24 GiB per worker and 8 GiB of device headroom, with a
maximum of two concurrent workers. A 48 GB device therefore admits only one.
On an 80 GB H100, two can fit if live telemetry permits. Raising the cap to
three does not guarantee three admissions: actual reported capacity and the
measured peak budgets still govern the decision.

These reservations are admission accounting, not hard CUDA memory partitions.
If a worker exceeds its budget, new launches stop. An actual OOM follows the
existing failure handling and quarantines its pair; the controller does not
blindly retry or shrink scientifically meaningful training settings. Measure
peak usage before increasing concurrency. Shared compute may slow individual
experiments; benchmark total completed work per hour.

Only processes descended from this controller's registered worker roots may
share. Ownership checks include user identity, process creation time, a live
controller and a private pool token. Another user's process, an unregistered
process from the same account, ambiguous process ownership, or unavailable
memory telemetry blocks admission. Controller and worker each recheck before
training. PID reuse does not confer ownership.

Per output leases prevent duplicate training owners. A per user GPU lease
prevents two shared controllers from independently reserving the same GPU.
The scheduler never kills foreign processes. If another process starts while
our experiments are already running, new admissions stop; already running
experiments are not forcibly interrupted. User space checks cannot provide an
exclusive device reservation against unrelated users. On Slurm, request an
exclusive GPU allocation and run all shared experiments inside that allocation,
using its assigned GPU UUID. Windows drivers that cannot report per process
GPU memory fail closed; sharing requires supported NVIDIA telemetry.

## Monitoring, shutdown and migration

The state directory contains `shared_state.json`, `shared_events.json`, private
`gpu_pool.json`, and per attempt launcher logs and result files. Training keeps
the usual per experiment `report.json`, `updates.jsonl`, supervisor diagnostics
and checkpoints. `shared_state.json` records active experiments, pending count,
memory headroom, admission reasons and quarantined pairs.

On Linux, termination requests owned workers to checkpoint and allows a bounded
grace period before cleaning up their process trees. Windows uses an owned Job
Object to ensure descendants cannot survive slot release; forced termination
may require resuming the last committed checkpoint. Unrelated processes are
never included in this cleanup. A controller crash leaves conservative leases;
verify the owner and all descendants are gone before manually removing stale
leases. There is no automatic takeover of a live or ambiguous owner.

Existing campaigns are not migrated by this command. Older immutable workers
without the sharing protocol are rejected. Do not copy new code over an active
training release or change checkpoint identity to bypass verification. Start a
new campaign from a compatible pinned release; continuing an older checkpoint
requires a separate, explicitly validated migration. Keep logs and checkpoints
from the existing serial runs.

Verification covers memory accounting, foreign process blocking, PID reuse,
lease conflicts, concurrent independent CPU processes, warmup and resume,
failure isolation and process cleanup on Windows and Linux. These tests do
not measure concurrent full model GPU speed or validate H100 peak memory.
