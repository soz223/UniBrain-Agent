# Registration collapse diagnostic

`scripts/diagnose_registration_collapse.py` reads an anchored full paper-model
Agent resume checkpoint and its approved prepared data. It creates no optimizer,
does not update the coordinator, and writes only a new diagnostic directory.
The companion `calibrate_reward.py` must be in the same scripts directory.
Recorded code, upstream source, data and checkpoint fingerprints are checked.

For each fixed training sample it records affine determinants and singular values,
forward and inverse grid fractions outside normalized coordinates `[-1, 1]`,
atlas foreground support, ROI input and feature zero counts, and classification
gradients to the image, extraction module and registration module. Gradients are
measured directly, with loss multiplied by `1e20`, and, when applicable, with the
existing normalized CE direction probe. Parameter gradients are not installed;
registered buffers are restored after each forward. No subject identifiers,
classification labels, logits or images appear in the result.

`all_connected=false` means some requested gradients were absent. `exact_zero=true`
means every requested gradient was present, finite and exactly zero. A nonzero
normalized direction despite zero CE gradients supports a numerical saturation
explanation. Empty atlas/ROI input and persistently zero spatial gradients support
a different mechanism; neither pattern alone identifies the earlier update that
caused it. ROI input can be zero while biased feature layers produce nonzero
features, so both are measured.

Use an immutable copy of the failed checkpoint. Point `--code` at its matching
pinned training code, and run the diagnostic from the separate maintenance
checkout. Example variables below must refer to the actual approved artifacts:

```bash
env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
  nice -n 15 /PATH/venv/bin/python scripts/diagnose_registration_collapse.py \
  --code "$pinned_code" --source "$upstream_source" --data "$prepared_hcp" \
  --checkpoint "$failed_checkpoint" --checkpoint-sha256 "$checkpoint_sha256" \
  --output "$new_diagnostic_directory" --device cpu --threads 4 --samples 2
```

The default starts at the checkpoint's next recorded training position. It uses
the recorded epoch permutation and wraps within that permutation if necessary.
For a matched comparison against an earlier checkpoint, pass the same explicit
`--start` ordinal to both commands, keep the fold and data unchanged, and use
separate outputs. `--mode train` is the default; `--mode eval` provides an optional
evaluation-mode control. Images are not augmented. Each case starts with the
checkpoint RNG state. Thus this is not an exact replay of a failed augmented step.

CPU execution uses the same two temporary affine constant allocation adaptations
as the reward calibration. It does not establish native CPU support or reproduce
CUDA random draws. CUDA requires an explicit idle GPU via `--gpu`; availability
is checked before allocation. The default CPU path initializes no CUDA context.
Only a completed `report.json` establishes successful execution. `progress.json`
records intermediate phases; a partial run does not establish absence of collapse.

Focused CPU fixtures distinguish spatial collapse, CE saturation and actual
graph disconnection. These tests do not constitute a full checkpoint diagnosis:

```text
python -m unittest tests.test_registration_collapse_diagnostic -v
```

## Advisory review

The training diagnosis Agent accepts these reports through a nested allowlist.
Only numeric measurements, booleans, fixed metadata enums and generated probe
names reach its context. It distinguishes connected zero gradients, missing
connections, nonfinite gradients, recovered scaled/normalized directions and
unmeasured probes. `empty_roi_support` requires measured zero atlas foreground
and zero ROI input; mostly empty support does not meet that rule. Existing six
qualification fixtures remain unchanged, with additional spatial/privacy tests.

```bash
python scripts/review_training_diagnosis.py --backend rules \
  --report /PRIVATE/diagnostic/report.json --output /PRIVATE/new_advisory_review
```

The rules backend screens evidence deterministically. A configured language model
can explain that evidence under `prompts/training_diagnosis.md`; neither mode
changes a model, loss, checkpoint or running experiment.

## Full CPU evidence, November 29, 2026

Two matched fixed training cases were inspected at checkpoint steps 1938 and
9044, corresponding to completed epochs 3 and 14. Both runs used the full model,
four CPU threads and the documented process-local constant adaptations. They
completed in 115.24 and 119.74 seconds, with CUDA uninitialized and unchanged
input checkpoint checksums.

| Checkpoint step | Anonymous case | Inverse grid outside domain | Smallest singular value across affine stages | Nonzero ROI input entries |
| --- | ---: | ---: | ---: | ---: |
| 1938 | 0 | 59.8953% | 0.571866 | 122351 |
| 1938 | 1 | 64.3526% | 0.569327 | 109234 |
| 9044 | 0 | 99.9715% | 0.00101244 | 100 |
| 9044 | 1 | 99.9373% | 0.00288633 | 183 |

ROI counts refer to tensor entries across regions and voxels, not distinct voxel
or subject counts. The later checkpoint has severely reduced spatial support,
but that support is not empty. Classification gradients to the input, extraction
and registration parameters remain nonzero in both cases, including the scaled
probes. Feature outputs remain nonzero as well; learned biases mean this alone
does not establish useful ROI input.

The subsequent failure was reported at attempted step 9251, after completed step
9250. The retained checkpoint is step 9044 and omits the following 206 completed
updates and the failed attempt. These observations therefore do not reproduce the
later exact-zero gradient event or establish its precise cause. The comparison
also uses fixed unaugmented CPU inputs, not a full CUDA trainer replay.

A real rules review of both reports returns only `geometry_warning`, with
`inspect_geometry` and `automatic_changes_applied=false`. It does not incorrectly
report empty support, disconnected gradients or persistent zero paths. The coarse
geometry warning applies to both checkpoints; the measured support and singular
values describe their different severity. Only anonymous measurements and
generated case ordinals appear in the
[verification record](status/2026-11-29-curated-verification.json).

## Prediction and transferred-target gradient paths

The same isolated runner accepts `--analysis supervision`. It evaluates the
production segmentation loss three ways on one full-model forward: both paths
connected, transferred target detached, and segmentation logits detached. These
local partial derivatives distinguish the prediction and target paths. The
report records each module's norms, connectivity, their cosine where both norms
are nonzero, and the residual of total minus prediction minus target gradients.
The loss values must agree. A zero path is distinguished from a disconnected one.

```sh
python scripts/diagnose_registration_collapse.py \
  --code "$PINNED_CODE" --source "$PINNED_UPSTREAM" --data "$PREPARED_DATA" \
  --checkpoint "$PRIVATE_SNAPSHOT/last.pt" --checkpoint-sha256 "$CHECKPOINT_SHA256" \
  --output "$NEW_DIAGNOSTIC_OUTPUT" --device cpu --threads 2 \
  --samples 1 --start 0 --mode train --analysis supervision
```

Use a verified private snapshot taken while that run is inactive. The diagnostic
retains the existing checkpoint/code/data identity checks, reads training
subjects only, restores model buffers, and performs no optimizer or policy
update. A fresh output directory outside source code, data and checkpoint
folders is required. CPU execution checks that CUDA was never initialized.
Production training and its differentiable target remain unchanged.

This is a local derivative decomposition, not a complete augmented training-step
replay, an Adam update comparison, or proof that target shrinkage caused later
validation changes. Full-model validation is recorded separately from synthetic
chain-rule tests. Four focused tests cover shared and disjoint paths,
multiscale production loss, detached-target rejection and nonfinite loss.

### Full-model verification, November 30

A read-only CPU check at HCP candidate step 1938 completed in 158.9 seconds on
one fixed training sample using all 271,483,811 model parameters. The verified
private snapshot SHA256 is
`5908e1cf50585aa295a9eb861c3f10f9800a78ad2406ba44f297b2143fdd3b23`.
Its bytes were unchanged, CUDA was never initialized, and no optimizer or policy
step occurred. The [aggregate report](status/2026-11-30-supervision-gradient-paths.json)
contains no subject identifiers or source paths.

| Gradient destination | Total L2 norm | Prediction path | Transferred-target path |
|:--|--:|:--|:--|
| Extraction parameters | 0.764942 | Disconnected by architecture | Entire total gradient |
| Registration parameters | 24.390435 | Disconnected by architecture | Entire total gradient |
| Segmentation parameters | 0.995735 | Entire total gradient | Disconnected by architecture |
| Input image | 0.031559 | 0.010380 | 0.030193 |

All observed gradients were finite and nonzero. The three loss values were
identical at 0.139649. Total equals the sum of the two partial paths exactly for
the three parameter groups; the input's relative residual was 0.0000000441.
The input-path cosine was -0.03725. Norms across different parameter groups are
not directly comparable measures of learning effect.

The result matches the pinned architecture: the segmentation network consumes
the raw moving image, while extraction and registration affect its transferred
supervision. Thus their segmentation-loss gradients can move that target. This
is an intended differentiable path, not evidence of an accidental detach.
The observation alone establishes neither harmful shrinkage nor the cause of
validation deterioration. It also does not show what Adam or the learned
coordinator would do on this sample. Production training remains unchanged.

The saved report is accepted by `scripts/review_training_diagnosis.py`. Its
allowlisted Agent context now retains supervision losses, partial gradients and
chain-rule residuals, while excluding identifiers and arbitrary extra fields.
The diagnostic prompt distinguishes structural partial-path disconnections from
classification failures and does not infer a harmful target shift from one
sample. A real report review using `--backend rules --qualify` passed the six
existing qualification fixtures, cited `probe_0`, and applied no training changes.
This verifies the deterministic review route; no language-model review was run.
Thirty-five related local tests passed, including privacy and path interpretation.
