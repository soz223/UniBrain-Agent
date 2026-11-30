# Portable experiment bundles

Updated: 2026-11-29 UTC. These commands support Windows and Linux. They do not
start training or upload anything unless the corresponding command is invoked.

GitHub holds code, source pins, release checks, tests and operator documentation.
Keep MRI arrays, subject identifiers, access tokens and original checkpoints out
of Git. Each bundle records the exact committed code revision and dependency
versions, uses relative file names and has a SHA256 inventory.

There are two distinct transfers:

1. A model export contains aggregate curves and, optionally, tensor-only weights
   in `safetensors` format. It excludes subject records, original paths, optimizer,
   coordinator and RNG state. It cannot resume the same training experiment.
2. A private continuation snapshot preserves checkpoint, trace and diagnostic
   bytes. These can contain restricted identifiers or old machine paths. Transfer
   it only between authorized storage locations. The HF uploader rejects this type.

Dataset authorization is separate from repository privacy. HCP and ABCD access
does not imply permission to redistribute images or trained artifacts. Use an
approved location and recipient list. A private HF repository is not a substitute
for that review. This tool never uploads datasets or makes a repository public.

## Export a model and aggregate curves

Install optional dependencies in the training environment:

```bash
python -m pip install -r requirements-hub.txt
```

Use a stopped, consistent copy of the run. The exporter rejects a live supervisor
lock, a running report, changing files, symlinks and uncommitted tracked code.
Pass `--code` for the actual training checkout, not an unrelated current checkout.
The source checkpoint must be trusted; the loader uses PyTorch `weights_only=True`
and exports only the `model` tensor dictionary.
Its recorded training implementation hashes must match the selected code checkout
or snapshot. Using current code to describe unrelated older weights is rejected.
For cross-platform checkouts and exact release bytes, follow the
[pinned training checkout instructions](curated-campaign.md#start-on-another-server).
Changing line endings in a live training checkout can invalidate its release.

```bash
python scripts/portable_bundle.py export RUN MODEL_BUNDLE --code TRAINING_CHECKOUT --checkpoint best.pt
python scripts/portable_bundle.py verify MODEL_BUNDLE
```

For an immutable server deployment without `.git`, provide its recorded release
manifest, pinned upstream source and full code commit. The exporter verifies code
bytes, upstream files and installed training dependencies against that manifest:

```bash
python scripts/portable_bundle.py export RUN MODEL_BUNDLE --code CODE_SNAPSHOT --release RELEASE_JSON --source PINNED_UNIBRAIN_SOURCE --commit FULL_CODE_COMMIT --checkpoint best.pt
```

The code commit must come from the deployment record; the release digest verifies
the actual snapshot and does not infer a Git commit from file hashes.

Omit `--checkpoint` to export aggregate curves only. Use `last.pt` when the last
weights are intended; best and last are not interchangeable. `bundle.json`
records the source file name and checksum. `metrics.json` contains the complete
available aggregate validation and training-probe history. No per-subject
predictions or raw execution logs enter this export.

The `experiment` section records a whitelisted dataset, task, fold, original-model
configuration, coordinator, normalization, curated data version, completed steps,
target epochs and evaluation limit. It also records audited split counts and
whether evaluation is partial. A sub-epoch training check or capped validation is
labeled `diagnostic`; missing provenance is `unverified_scope`.
`full_validation_history` means the recorded configuration evaluates the complete
validation split. It does not mean training converged, all folds finished or test
performance was established. Exported weights must match the report's dataset,
fold and model configuration.
When the training report explicitly records `config.model_gradient_clip`, the
export retains that numeric value: zero disables model gradient clipping, while a
positive value is the global L2 norm limit. Weight exports and continuation
snapshots require agreement with the checkpoint identity. A missing or null field
in an older export means the setting was not recorded; it does not imply zero or
one. The exporter never infers it from the coordinator name.
New exports use bundle schema 2. Earlier private snapshots can still be verified
and restored, but model exports without the schema 2 experiment contract must be
regenerated before upload.

`expected_validation_count` is calculated from the recorded configuration and
audited split size. It is not an observed count. Historical trainer reports omitted
the evaluator's count from epoch history, so it cannot be recovered as a measured
quantity. When a report explicitly records `validation_sample_count`,
`validation_full_split_count` or a metric `sample_count`, the exporter retains it.
No metadata field certifies automatically generated masks as manual ground truth.

The model architecture and evaluation contract come from the pinned code and
experiment configuration. Load `model.safetensors` into that same architecture;
this artifact is not a generic Transformers model or a clinical inference package.
Check the dataset version and selected checkpoint before interpreting any metric.

For the unchanged paper architecture with recorded `registration_normalization`
equal to `per_image`, reconstruct the original or Agent-trained model as follows.
Run this from the recorded code checkout after bootstrapping the pinned source:

```bash
python scripts/bootstrap.py --source reg_unibrain
```

```python
from pathlib import Path
from safetensors.torch import load_file
from unibrain_agent.paper_original import build_paper_model

model, config, architecture = build_paper_model(
    Path("sources/reg_unibrain"), registration_normalization="per_image")
model.load_state_dict(load_file("MODEL_BUNDLE/model.safetensors", device="cpu"), strict=True)
model.requires_grad_(False).eval()
```

This loads the full paper model on CPU. Move it to an available GPU separately
and supply the same MRI, image template, tissue template and AAL template used by
the recorded evaluator. Input scaling and registration normalization must match
training. Adapt the constructor for a replaced-module pipeline; matching tensor
names alone does not establish that a different forward method is equivalent.
The Agent coordinator affects training updates, so its optimizer/policy state is
needed for continuation, not for this unchanged model's evaluation forward.

## Optional private Hugging Face storage

### Verified export inventory

Checked 2026-11-29 21:49 UTC in the private `fadefade/UniBrain-Agent` repository.
All four exports use training commit `f10bbcfb4ca980c027a196afd5b25e47db2359e8`.
The weights and curve history can come from different epochs within the same run.

| HCP fold 1 export | Weight epoch / update | Validation history | Pinned revision and manifest SHA256 |
| :--- | :--- | :--- | :--- |
| Original smoke | 0 / 2 | No completed evaluation | `115002eb740dd0c9852ca09b0d2bca7f389208c4` / `c3a0d31cb1a9f2b6de66544b341507e47dc7fd13ae6f77302f9ff2fba0b3ef60` |
| Original first epoch | 1 / 646 | Epoch 1 | `8e8f09f08265818675940cf2eca79394d6bfc8b9` / `b653c466fc4ccb1f18eb9ebf747df321e50e5d89e4835cd8d3c0b4c8b1d695f7` |
| Agent first epoch | 1 / 646 | Epoch 1 | `b5420d8e5c570a056de2710891afcbc9b0ad2f34` / `042fd94d60ecb37ccfc864e8ccb5a494a013ec4721e6ba4727d88c7010e3306a` |
| Original selected weights | 3 / 1,938 | Epochs 1 to 15, ending at update 9,690 | `2190a509fdd285d4095f4e7487d7e140ffea3a60` / `8591176929b79c8b406ea36d484f2b4a584cb946420a78c78104c3151c9d8e72` |

The fourth export's selected epoch 3 weights have recorded validation AUC 0.985879
and accuracy 0.923767. Its epoch 15 history row has AUC 0.992939 and accuracy
0.901345; those later metrics do not describe the exported model weights.
The configured validation split contains 223 subjects. Its count is derived from
configuration and the audited split, not an observed count recorded per epoch.
These exports establish neither convergence nor test or five-fold performance.
Their historical configurations do not explicitly record model gradient clipping.

The fourth pinned download passed manifest verification. The root model card was
updated separately at `65f36c26ad720742ec976fdf2304fcb0a38b2bbf`; exact readback,
repository privacy, its three earlier entries and YAML metadata were verified.
Aggregate receipts are in [the verification record](status/2026-11-29-curated-verification.json).

Authenticate using your own account with `hf auth login`; do not copy another
operator's token or place one in command arguments, Git or the bundle. The upload
defaults to an offline plan and does not access the network:

```bash
python scripts/portable_bundle.py upload MODEL_BUNDLE --repo OWNER/unibrain-models
```

After checking artifact distribution permissions, explicitly execute:

```bash
python scripts/portable_bundle.py upload MODEL_BUNDLE --repo OWNER/unibrain-models --execute
```

The uploader creates a private model repository or checks that an existing one
is private. It uploads only verified export files into a content-addressed
`exports/MANIFEST_SHA256` folder, without deleting earlier experiments. Preserve
the returned full Hub revision and the export's manifest SHA256. To download:

```bash
python scripts/portable_bundle.py download NEW_MODEL_BUNDLE --repo OWNER/unibrain-models --revision HUB_COMMIT --manifest-sha256 MANIFEST_SHA256
```

The downloader requires a full commit rather than a moving branch, verifies all
file hashes, and refuses to overwrite an existing destination. Checksums detect
corruption; obtain the revision and manifest hash from the trusted operator.
The underlying API uses the local HF login or `HF_TOKEN` environment variable.
See the official [upload guide](https://huggingface.co/docs/huggingface_hub/guides/upload)
and [repository API](https://huggingface.co/docs/huggingface_hub/package_reference/hf_api).

Uploads read a separately verified local snapshot, so editing the original bundle
during a network request cannot change the uploaded payload. If a transfer fails,
rerun the same command with the same bundle, revision and manifest hash. Download
and restore publish the destination only after verification; a partial staging
directory is not a usable model or continuation. Downloads may repeat file transfer
after an interruption; the tool does not promise cross-process byte-range resume.

## Move a complete training state

Gracefully stop the owner, wait for checkpointing and keep the original directory.
Do not remove a live lock or export a half-written checkpoint. Use a new bundle:

```bash
python scripts/portable_bundle.py export RUN PRIVATE_BUNDLE --code TRAINING_CHECKOUT --private-resume
python scripts/portable_bundle.py verify PRIVATE_BUNDLE
```

The snapshot checks the committed update trace against `last.pt` and verifies the
validation-selected checkpoint. It includes best/stable/recovery files and retained
resume records when present. It excludes credentials, imaging arrays, predictions,
temporary files and supervisor locks. These exclusions do not sanitize the private
checkpoint or logs; do not distribute the snapshot as a model export.

Copy the entire bundle with SSH, rsync or your institution's approved transfer
service. Record its manifest hash outside the transfer. On the destination:

```bash
python scripts/portable_bundle.py verify PRIVATE_BUNDLE --manifest-sha256 MANIFEST_SHA256
python scripts/portable_bundle.py restore PRIVATE_BUNDLE NEW_RUN --manifest-sha256 MANIFEST_SHA256
```

Restore preserves exact bytes and creates a new directory. Then install the
recorded code and dependencies, obtain the authorized data separately, render a
manifest with new machine paths, and run the existing trainer preflight. Keep
method, split, data hashes and training options unchanged when continuing the
same experiment. Changing the dataset version requires a separately named run
and an explicit initialization decision. A checksum-valid copy alone does not
establish CUDA compatibility or convergence. Perform a bounded save/resume check
before assigning a long job. See [the execution runbook](handoff-runbook.md).

For datasets, transfer only the approved prepared master, split indices,
templates, validity masks and provenance to approved storage. Preserve the
cohort's validation report and retirement markers. Never point a new experiment
at a retired dataset or re-label an old checkpoint as a result on new data.

## Move a complete campaign across GPUs and servers

Run artifact verification from a current maintenance checkout while preserving
the recorded training checkout. The older pinned training release's bundle
validator predates the optional `experiment.model_gradient_clip` field and rejects
the new candidate export as unsupported metadata. Do not remove that field or
change the archived training code to bypass the check. The current validator
supports both formats. A [fresh readback](status/2026-11-30-migration-readback.json)
matched all five private HF manifests to downloaded payloads and reverified every
payload checksum and metadata allowlist on November 30. These model exports still
cannot resume optimizer or coordinator state.

Use the campaign transfer tool for a homogeneous release across datasets, folds
and both arms. Mixed-release variant manifests require per-run continuation
bundles and the [variant migration procedure](curated-campaign.md#transfer-results).
The tool rejects those manifests explicitly. It preserves
existing parameters and rewrites machine paths, rather than generating new defaults
with `run_prepared_campaign.py prepare`. Start with a read-only inventory:

```bash
python scripts/transfer_campaign.py plan /RUNS/current/campaign.json --root /RUNS/current
```

The explicit trusted root also allows lane manifests whose pair paths begin with
`../../`. Prefer the master manifest to include all 15 pairs, or 30 arms, for the
three-cohort five-fold campaign. The inventory reports existing checkpoints,
unstarted runs and locks. A master without its own lock can still have active lanes;
the snapshot command checks every lane, pair, worker and variant-controller lease
beneath the trusted root, including the interval between worker turns.

Stop all lane owners gracefully and wait for complete checkpointing. Use a newer
tools checkout for these commands while pointing `--code` at the unchanged training
snapshot. Do not copy tooling updates into a running pinned training release.

```bash
python scripts/transfer_campaign.py snapshot /RUNS/current/campaign.json --root /RUNS/current --output /TRANSFER/private_campaign --code TRAINING_SNAPSHOT --source PINNED_SOURCE --commit FULL_TRAINING_COMMIT
```

The result is a private collection of paired manifests, the release lock and
individual continuation bundles. It is never a Hugging Face model export. Preserve
the returned SHA256 of `campaign-bundle.json` outside the transfer. Transfer the
collection and approved datasets to the destination using your institution's
authorized storage service. Then restore the entire campaign with one command:

```bash
python scripts/transfer_campaign.py restore /TRANSFER/private_campaign --output /RUNS/migrated --manifest-sha256 CAMPAIGN_SHA256 --registry /DATA/dataset_registry.json --code TRAINING_SNAPSHOT --source PINNED_SOURCE --python /ENV/bin/python --gpu GPU-FIRST-UUID --gpu-for abcd=GPU-SECOND-UUID
```

Here HCP and AOMIC share the first GPU; ABCD uses the second. Omit `--gpu-for` to
place all pairs on one GPU, or repeat it for distinct datasets. The tool verifies
the original code release, checks destination data approval/version, restores each
available checkpoint, and rewrites all paired commands. Unstarted folds remain
unstarted. No trainer or GPU job starts during restore.

`migration.json` lists the exact launch commands. Run each generated
`lanes/laneN/campaign.json` under its own persistent manager. Check assigned GPU
availability first. Do not also launch the master manifest against those same
runs. The original checkpoint identity and data-content checks remain active in
the trainer before any update; a path rewrite does not authorize changing the
dataset, fold, normalization or algorithm. Perform the bounded resume acceptance
check described in the execution runbook before the long continuation.

For HF model exports, export each stopped fold/arm separately. Keep the pair
`(Hub revision, manifest SHA256)` for every dataset/fold/arm in the handoff. The
content-addressed folders retain earlier exports without replacing another fold.
Do not average snapshots from different data versions or call a partially completed
set a five-fold result. Full continuation stays in the private campaign collection.
