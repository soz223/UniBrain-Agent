# HBN readiness plan

Checked 2026-11-29 UTC. HBN remains disabled for training. Source images and existing annotations were not modified. All probes ran on CPU and wrote only to a separate experiment directory.

## What is ready

The selected download contains 1,719 subjects and 13,752 files, about 227.1 GB. One selected T1w, brain mask, tissue reference, preprocessed anatomical reference and MNI-to-reference transform are available per subject. Sex labels and acquisition site are available. Family information is unavailable in this delivery.

The existing indexed loader can consume the eventual approved master array and five-fold indices. The current cohort builder supports HCP, ABCD and AOMIC; it does not yet provide a production HBN adapter. Running the existing hardcoded one-subject pilot does not prepare the cohort.

## The source-selection problem

For 101 subjects, derivative provenance omits the raw run number. These include 98 CBIC subjects and three CUNY subjects. Acquisition and reconstruction matching leaves two candidate runs for 100 subjects and three runs for one subject. The derivative sidecars contain no scan checksum or timestamp that resolves the ambiguity.

The official HBN FAQ recommends the final run when choosing among repeated scans. That is a scan-quality recommendation, not proof that an existing derivative was generated from that run. [HBN FAQ](https://fcon_1000.projects.nitrc.org/indi/cmi_healthy_brain_network/FAQ.html)

Among these 101 subjects, 99 selected raw images have the same canonical grid as their derivative reference. Two differ in affine by up to approximately 19.7 and 31.0 mm in their matrix entries. All 101 label grids match the derivative reference. Grid agreement alone is insufficient: one sampled matching-grid case has brain-region raw/reference correlation 0.506 for selected run 02, versus 0.896 for the alternative run 01. The alternative was fetched only into memory for comparison; the selected source was not replaced.

A rigid registration probe on that case raised correlation on a common brain mask from 0.492 to 0.788. The transform determinant was 1 and the brain-mask volume ratio was 1.000015. This supports a registration repair route but does not establish acceptable anatomical alignment or prove the source run identity.

## Required implementation

1. Add an HBN source adapter that preserves every selected source, sidecar, checksum and ambiguity flag. Keep selection and annotation provenance separate.
2. Check raw/reference alignment for all subjects. For ambiguous cases, recover an authoritative curation mapping or explicitly register the reference and its annotations to the selected raw scan. Retain unresolved cases for review rather than silently changing scans or exclusions.
3. Reuse the audited `plan_grid` and `normalize_native` functions. Plan the 96³ grid from a brain mask in raw space, normalize the native full-head image, then interpolate image intensities once. Compose reference-to-raw and MNI-to-reference transforms when sampling labels directly onto the final grid. Use nearest-neighbor label interpolation.
4. Map native tissue codes with `[0, 2, 3, 1]`, giving CSF=1, GM=2 and WM=3. Generate validity masks and the existing structured master schema. Preserve all 116 atlas label values in the template and review individual cases with missing small regions or poor overlap.
5. Build five subject-grouped folds, preserving one scan per person. Audit sex, age and site distributions; do not claim family isolation or site holdout. Complete source-label, leakage, geometry, volume-conservation and checksum checks before setting `training_allowed` to true.

The tested atlas transformation has the following portable form. A reference-to-raw transform must be included when needed; ANTs applies the final transform argument first.

```sh
singularity exec -B "$DATA_ROOT" "$FMRIPREP_SIF" antsApplyTransforms \
  -d 3 -i "$AAL_MNI6" -r "$RAW_GRID_96" \
  -t "$REFERENCE_TO_RAW" -t "$MNI6_TO_REFERENCE" \
  -n NearestNeighbor -o "$OUTPUT/atlas96.nii.gz"
```

An identity reference-to-raw mapping is permissible only after alignment verification. The existing one-subject atlas probe used the available fMRIPrep container and the already downloaded AAL template; it did not rerun fMRIPrep.

## Measured cost and storage

An unambiguous subject completed raw-image resampling, tissue remapping and AAL transformation in 7.90 seconds using one CPU thread. The AAL step took 6.28 seconds. Peak process memory was about 494 MiB; all 116 regions were retained, and 96.26% of atlas voxels lay inside the brain mask. A separate rigid-registration probe took 47.8 seconds and about 817 MiB.

Linear extrapolation gives approximately 3.8 CPU hours for the straightforward processing steps across 1,719 subjects. If all 101 ambiguous cases need the measured rigid step, that adds approximately 1.34 CPU hours. These are planning estimates from a small probe, excluding full integrity checks, packing, registration failures, storage contention and review. Two workers could roughly halve compute wall time when storage is not limiting. They do not provide a reliable completion deadline for anatomical review.

The structured master would occupy about 24.33 GB. Retaining individual float32 NPY arrays adds 24.33 GB, and validity masks add 1.52 GB. These three components total approximately 50.19 GB beyond the existing download. Reserve 100 to 150 GB for the complete new delivery, NIfTI references, transformations, diagnostics and working files. The checked data filesystem had about 1.9 TB available; recheck before starting production processing.

## Evidence scope

Local aggregate reports are named `hbn_dryrun.json`, `hbn_alternate_comparison.json`, `hbn_header_mismatches.json`, `hbn_atlas_benchmark.json`, `hbn_registration_timing.json` and `hbn_alignment_review.json`. They record read-only source checks and isolated feasibility probes. No full HBN preprocessing job, final split or HBN training job was started.
