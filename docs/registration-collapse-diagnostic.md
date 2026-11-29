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
