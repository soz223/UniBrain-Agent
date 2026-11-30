# Training storage capacity audit

## Allocation correction, November 30

The 2026-11-30 00:12 UTC [refresh](status/2026-11-30-storage-capacity.json)
covers the current 15 pairs, using the new HCP candidate instead of the failed
historical Agent. It read only 24 MiB of log tails plus file metadata. All 30
planned arms remain configured for 1000 epochs; no training setting was changed.

The data filesystem is ZFS with inherited `compression=zstd`. Current update logs
have 1.635 GB of logical content but occupy 0.127 GB in allocated blocks, a ratio
of 0.0774. Original logs have a ratio of 0.0632 and Agent logs 0.0945. The
filesystem has 1.989 TB available. Its overall compression ratio is 1.17, which
must not be substituted for the measured log-specific ratio.

The earlier estimate below treated future logs as uncompressed physical growth.
That remains a useful destination-capacity scenario, but overstates measured
current log allocation on this host. If the current weighted allocation ratio
persisted, projected remaining logs plus conservative named-checkpoint growth
and two temporary checkpoint writes would consume about 296 GB, rather than
1.839 TB. This is a conditional scenario, not a reservation or a guarantee that
future compression and shared free space will remain unchanged. No files were
deleted, compressed manually, or rewritten by the audit.

Migration planning must still use logical sizes unless the destination preserves
or independently compresses these files. The current full-budget projection is
1.674 TB of logical update logs and 0.196 TB of named checkpoints, before datasets,
archives and staging. The earlier roughly 3 TB planning recommendation applies
to that conservative uncompressed working-space scenario. It does not establish
an imminent shortage on the currently compressed MAIR filesystem. The audit
script now reports logical and allocated log bytes separately; unsupported
allocation metadata remains null instead of being inferred from file length.

## Earlier uncompressed capacity scenario

Observed November 29, 2026, 06:07 UTC. The aggregate record is [the capacity snapshot](status/2026-11-29-storage-capacity.json). Values below use decimal GB and TB. This was a read only audit of the current MAIR campaign. It did not modify the running release, logs, checkpoints or training settings.

## Measured occupancy

The filesystem reported 2.021 TB free, equivalent to 1,882 GiB, out of 15.857 TB total. This is shared filesystem free space at the observation time, not a reserved allocation or a verified user quota.

The 30 planned arms currently contained 194.7 MB of update logs and 32.586 GB of checkpoint file lengths. The checkpoint files occupied 30.432 GB after counting each inode once. `best.pt` and `stable_best.pt` currently share some inodes. Checkpoint contents were not opened.

The log audit counted complete update records and skipped resume events and incomplete final lines. Each file was bounded at its initial size so appended training records could not make the audit chase a live writer. Reports can lag while an epoch is running: ABCD Original's report still recorded step 2, while its log already contained 6,019 completed updates. Capacity estimates therefore use actual logged steps.

The final full scan read 194,673,045 log bytes, 185.65 MiB, containing 9,459 update records and seven other records. It found no malformed or incomplete records in that snapshot. An earlier exploratory pass read about 191.5 MB, so this investigation read about 386 MB of log content in total. Images and checkpoint contents were not read.

| Log stream | Complete update records measured | Mean bytes per update | Largest observed update |
|:--|--:|--:|--:|
| Original | 7,867 | 19,801 | 19,827 |
| Agent | 1,592 | 24,432 | 24,658 |

The mean is weighted by the observed record count across active runs. Agent measurements include early policy behavior and cannot guarantee the size of all future records.

## Full budget extrapolation

The plan contains 15 dataset and fold pairs, 30 arms, each configured for 1000 epochs. The training counts below come from the preserved pair manifests.

| Dataset | Training counts across five folds | Both arms' planned updates | Projected update logs |
|:--|:--|--:|--:|
| HCP | 646, 669, 679, 688, 657 | 6,678,000 | 147.695 GB |
| AOMIC | 556, 556, 557, 558, 557 | 5,568,000 | 123.145 GB |
| ABCD | 6375, 6364, 6299, 6293, 6331 | 63,324,000 | 1,400.515 GB |
| Total | | 75,570,000 | 1,671.355 GB |

The current mean record sizes imply 1.671 TB of update logs. Using the largest observed record size in each arm gives 1.681 TB. Neither scenario is a mathematical upper bound: future logging, recovery records and policy diagnostics may change.

Original retains `last.pt` and `best.pt`, approximately 4.344 GB per run. Agent can retain `last.pt`, `best.pt`, `stable.pt` and `stable_best.pt`, approximately 8.691 GB per run if all are distinct. Applying the largest observed size for each role to all folds gives 195.522 GB of named checkpoints. This retention policy does not mean one checkpoint per epoch. Additional archived or recovery checkpoints are excluded from that estimate.

| Future capacity calculation | Estimated additional capacity |
|:--|--:|
| Remaining update logs | 1,671.160 GB |
| Named checkpoint growth after existing named occupancy | 165.091 GB |
| Two simultaneous temporary checkpoint writes | 6.519 GB |
| Total additional demand at current mean log size | 1,842.770 GB |
| Free space remaining under this scenario | 178.072 GB |
| Additional reserve for 20 percent more log growth | 334.232 GB |
| Shortfall with that reserve | 156.160 GB |

The 20 percent reserve is a planning scenario, not an observed growth rate. The mean rate scenario leaves roughly 1.1 percent of total filesystem capacity free. It excludes other users, new datasets, stdout growth, immutable diagnostic events, experiment archives, filesystem metadata and migration staging. Existing occupancy is already reflected in free space and is not counted twice. Replacing current named checkpoints is assumed to reclaim their old storage; external hardlinks or additional retention can prevent reclamation.

The current 2.02 TB free is insufficient for comfortable operation of all 30 arms through 1000 epochs with complete logs. The explicit checkpoint scenario and 20 percent log reserve already require about 2.18 TB of future working space, before unrelated growth or migration staging. A practical planning target is at least roughly 3 TB of available working space for the remaining experiment growth and operational margin. This is a rounded capacity recommendation, not a measured exact requirement. Budget the 178 GB logical dataset master payload separately when migrating it. This audit makes no training, scheduling, stopping or retention change.

## Migration implications

The three referenced master arrays were inspected with file metadata only. Their aggregate logical length is 178.293 GB, while their allocated blocks total 32.425 GB. This is consistent with sparse file allocation. A destination that does not preserve sparse extents must be sized by logical lengths rather than current allocated blocks.

| Referenced master | Logical length | Allocated blocks |
|:--|--:|--:|
| HCP | 15.755 GB | 3.982 GB |
| AOMIC | 13.137 GB | 2.233 GB |
| ABCD | 149.401 GB | 26.210 GB |

Future logs and named checkpoints together represent about 1.867 TB. Adding just the three master arrays and direct template arrays raises the migration payload floor to about 2.045 TB before validity masks, split metadata, reference files, archives and staging. This is not a complete dataset export size. No recursive scan of subject images was performed.

Preserve hardlinks and sparse files when the destination filesystem and copy tool support them. Plain copies and object storage uploads must be budgeted for logical payloads; do not assume filesystem link sharing survives a move to Hugging Face. A lossless archive of completed logs could reduce transfer size, but no compression ratio was measured, no live log was compressed, and log semantics were not changed. A second complete staging copy on the source filesystem would require additional space beyond the training projection.

GitHub should continue to contain code, manifests and aggregate status documents. Participant data, family metadata and checkpoints require the authorized private storage route. Hugging Face account capacity, billing and dataset permissions were not audited here. A portable export should record exact source fingerprints and its actual bytes before upload.

## Repeat the audit

```text
python scripts/audit_campaign_storage.py EXPERIMENTS/campaign.json --root EXPERIMENTS
```

The default samples at most 4 MiB from the end of each update log, while obtaining total file size and checkpoint size from metadata. The latest logged step and measured record sizes remain separate from the potentially stale report step.

```text
python scripts/audit_campaign_storage.py EXPERIMENTS/campaign.json --root EXPERIMENTS --full-log-scan
```

The second command was used for the measured snapshot above. It reads complete update logs and is for manual, occasional use only. It is not installed as a frequent monitoring service. Once logs become large, use the bounded default to refresh growth estimates and schedule a full scan only when its disk traffic is justified. Neither command reads image or checkpoint contents, removes or compresses files, changes record formats, or submits GPU work. Output contains aggregate counts and sizes, without subject identifiers, private paths or credentials.
