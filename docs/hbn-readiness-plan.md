# HBN readiness plan

Checked 2026-11-29 UTC. HBN remains disabled for training. Source images and existing annotations were not modified. All probes ran on CPU and wrote only to a separate experiment directory.

## What is ready

The selected download contains 1,719 subjects and 13,752 files, about 227.1 GB. One selected T1w, brain mask, tissue reference, preprocessed anatomical reference and MNI-to-reference transform are available per subject. Sex labels and acquisition site are available. Family information is unavailable in this delivery.

The manifest contains 1,719 unique subject identifiers and selected raw-source keys. Recorded receipt hashes are unique across subjects for each of the raw T1, reference T1, brain-mask and tissue-reference roles. This rules out identical recorded files within each role; it does not prove that different identifiers cannot belong to the same individual or relatives, and it is not a new scan of all image payloads. The downloaded phenotype table has no family identifier. Its enrollment year is not an acquisition date or visit identifier, so temporal isolation remains unverified. No HBN fold has been constructed. A future subject-grouped split must retain these family, identity and temporal limits instead of being described as family-aware.

The existing indexed loader can consume the eventual approved master array and five-fold indices. The current cohort builder supports HCP, ABCD and AOMIC; it does not yet provide a production HBN adapter. Running the existing hardcoded one-subject pilot does not prepare the cohort.

## The source-selection problem

For 101 subjects, derivative provenance omits the raw run number. These include 98 CBIC subjects and three CUNY subjects. Acquisition and reconstruction matching leaves two candidate runs for 100 subjects and three runs for one subject. The derivative sidecars contain no scan checksum or timestamp that resolves the ambiguity.

All 1,719 downloaded brain-mask sidecars list exactly one `RawSources` entry. Their preprocessed-image sidecars contain only `SkullStripped: false`. The pinned official catalogue identifies fMRIPrep 25.0.0; its global generated methods text describes one input T1w image. This global text is not a per-subject provenance audit. These files do not establish that the 101 unresolved references average multiple acquisitions, and they do not exclude upstream averaging or renaming before fMRIPrep. Their acquisition provenance remains unknown. [Pinned catalogue](https://github.com/ReproBrainChart/HBN_fMRIPrep-Anat/tree/6b08b40d8b591d7bdaf78e5b3c719ae26b0e89e6)

The official HBN FAQ recommends the final run when choosing among repeated scans. That is a scan-quality recommendation, not proof that an existing derivative was generated from that run. [HBN FAQ](https://fcon_1000.projects.nitrc.org/indi/cmi_healthy_brain_network/FAQ.html)

Among these 101 subjects, 99 selected raw images have the same canonical grid as their derivative reference. Two differ in affine by up to approximately 19.7 and 31.0 mm in their matrix entries. All 101 label grids match the derivative reference. Grid agreement alone is insufficient: one sampled matching-grid case has brain-region raw/reference correlation 0.506 for selected run 02, versus 0.896 for the alternative run 01. The alternative was fetched only into memory for comparison; the selected source was not replaced.

Higher correlation with an alternative scan does not identify a unique source acquisition. Obtain authoritative single-run or multi-run provenance where available. Otherwise, document the derivative as an independently provided anatomical reference and validate its explicit registration to the selected raw image before transferring annotations. A multiple-acquisition reference, if later confirmed, requires this reference-to-selected-raw mapping rather than a forced one-to-one source match.

A rigid registration probe on that case raised correlation on a common brain mask from 0.492 to 0.788. The transform determinant was 1 and the brain-mask volume ratio was 1.000015. This supports a registration repair route but does not establish acceptable anatomical alignment or prove the source run identity.

## Optional reference-input version

An independently named dataset version could use the supplied `desc-preproc_T1w` image as a **preprocessed, non-skull-stripped anatomical reference input**. All 1,719 sidecars declare `SkullStripped: false`, and the six inspected cases visibly retain nonbrain head tissue. The supplied brain and tissue masks share the reference grid for every subject. This supports the option but does not establish complete head coverage or anatomical quality for every volume.

| Version | Model input | Annotation transfer | Supported interpretation |
| :--- | :--- | :--- | :--- |
| Selected raw acquisition | Selected raw T1w | Audited reference-to-selected-raw mapping is required | Joint processing beginning with the selected raw acquisition |
| Preprocessed reference | Supplied non-skull-stripped reference T1w | Brain and tissue masks already share its grid; apply MNI6-to-reference mapping for AAL | Joint processing beginning with an externally preprocessed anatomical reference |

There is no complete HBN AAL delivery yet. Existing MNI6-to-reference transforms and a successful single-case atlas probe support constructing AAL in the reference-based 96³ grid, followed by per-subject quality checks. This option avoids unverified transfer to a different selected raw run. It does not resolve whether upstream curation used a single acquisition, an aggregate, or renaming.

Before approval, verify nonbrain content and field of view across the cohort, reference-mask correspondence, transformed atlas coverage and labels, validity masks, duplicate identities and subject-level folds. Record an explicit input type and `reference_t1w` source role in metadata; the legacy array field `raw_img_np` must not cause the input to be described as raw MRI. Use a distinct dataset version and new experiment identity. Original and Agent must receive the same input version, and its extraction results must be interpreted in the context of upstream preprocessing and mask-based grid planning.

This is an unapproved preparation option. No reference-input package, registry change or training job has been created. The formal selected-raw route still requires reference-to-raw alignment verification.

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

## Executable source audit

`scripts/audit_hbn_sources.py` now builds a private cohort manifest from the existing download inventory. It reads all selected subject records and NIfTI headers, verifies source selection and derivative provenance against the supplied manifests, checks receipt sizes and timestamps, and hashes the small sidecars. Original image payload hashes are retained from matching download receipts; the audit does not reread all image bytes to establish new payload hashes.

```sh
python scripts/audit_hbn_sources.py \
  --source "$HBN_SOURCE" \
  --output "$PRIVATE_AUDIT_DIR/hbn_sources.json" \
  --probe-count 3
```

The output must be outside the source tree and must not already exist. It contains participant identifiers and source locations and belongs in private storage. Console output contains aggregate counts only. The file records native tissue mapping, each source header, unresolved run ambiguity, the required reference-to-raw mapping, and ANTs transform argument order. Every subject remains unapproved for anatomical alignment and training, including subjects whose grids match. The command does not prepare images, create folds, write registry entries or submit training jobs.

The complete 2026-11-29 audit covered 1,719 subjects with zero metadata discrepancies. Two raw/reference canonical grids differed; all label grids matched their derivative reference. Source run ambiguity remained for 101 subjects. Sex counts were 678 female and 1,041 male; site counts were CBIC 782, SI 251, RU 489 and CUNY 197. Three ambiguous-case pixel probes passed finite-value, binary-brain-mask and tissue-code checks; their raw/reference correlations were 0.900, 0.506 and 0.885. These are sampled measurements, not anatomical alignment approvals.

Ten synthetic tests cover label mapping, unresolved provenance, source-path containment, missing files, image-grid disagreement, corrupt tissue values and preservation of the training approval gate.

`scripts/audit_hbn_alignment.py` consumes this manifest to measure every subject's pixels in batches. It uses one CPU worker and one numerical-library thread, pauses after each batch, and retains all cases. The default correlation threshold of 0.8 is a review heuristic. It never approves or excludes a subject automatically.

```sh
python scripts/audit_hbn_alignment.py \
  --source "$HBN_SOURCE" \
  --manifest "$PRIVATE_AUDIT_DIR/hbn_sources.json" \
  --output "$PRIVATE_AUDIT_DIR/alignment_qc" \
  --batch-size 100 --batch-pause-seconds 30
```

The private `subjects.jsonl` records brain-region raw/reference correlation, brain volumes, reference-mask coverage in the raw field of view, and tissue foreground inside the reference brain mask. Grid differences are handled through the recorded affines for measurement only. There is no independent raw-space brain mask in this delivery, so these overlap measurements do not establish brain-segmentation accuracy or anatomical alignment. Low-correlation, coverage and grid issues remain in `review_cases.json`; `summary.json` records completed batches. The command changes no source image or transform and keeps training approval false.

Visual inspection of three orthogonal central slices in six purpose-selected cases found clear spatial discrepancies in one matching-grid case with correlation 0.120 and in both grid-mismatch cases, whose correlations after header-based mapping were 0.138 and 0.110. Their reference-mask volume preservation and field-of-view coverage were still approximately one. Conversely, a matching-grid case with correlation 0.490 showed broadly coincident central-slice structures with prominent intensity differences; two controls near 0.900 also appeared broadly aligned in those slices. These observations support explicit registration review for spatial discrepancies and show why low correlation cannot serve as an automatic exclusion rule. They do not approve complete-volume or cohort-wide alignment. Images and subject mappings remain private.

Three measured cases took 4.61, 4.82 and 6.43 seconds, with peak memory approximately 343 MiB. The four required image roles total approximately 99.1 GB across the cohort. A separate three-case executable pilot completed successfully in 15.0 seconds.

## Completed cohort pixel audit

The full audit completed at 2026-11-29 08:07:13 UTC. All 1,719 selected raw/reference/brain/tissue image sets were read in 9,953.8 seconds, about 2 hours 46 minutes, using one CPU worker and batch pauses. There were no read or computation errors. All image sets passed finite-value, binary-mask and native tissue-code checks; every tissue volume contained the expected codes 0, 1, 2 and 3. Source images, annotations and training approval were unchanged. The [aggregate JSON](hbn-alignment-audit-20261129.json) records counts, distributions, timing and code fingerprints without participant identifiers.

| Source-run provenance | Subjects | Raw/reference CC below 0.8 | Canonical-grid mismatch | Median brain-region CC |
| :--- | ---: | ---: | ---: | ---: |
| Unambiguous by available metadata | 1,618 | 28 | 0 | 0.893303 |
| Unresolved run ambiguity | 101 | 55 | 2 | 0.698715 |
| All selected subjects | 1,719 | 83 | 2 | 0.892410 |

The 83 low-correlation cases constitute 4.83% of the cohort. Low correlation is more frequent in the unresolved group, 55/101 versus 28/1,618, but correlation alone does not establish the cause or justify exclusion. Both grid-mismatch cases also have low correlation. The private review list retains all 101 provenance-ambiguous cases plus the 28 additional low-correlation cases, including 46 ambiguous cases whose correlations exceed the threshold. No case is automatically approved or removed.

The minimum reference-mask volume ratio and raw field-of-view coverage are both approximately 0.9998, and all tissue foreground lies inside the reference brain mask. Those favorable geometric coverage measures coexist with visually confirmed spatial discrepancies in selected cases. They cannot replace anatomical alignment checks. All subjects remain `alignment_approved=false` and `training_allowed=false`; the cohort still needs an explicitly chosen input version, reviewed alignment, AAL construction, a prepared master and audited folds.

## Measured cost and storage

An unambiguous subject completed raw-image resampling, tissue remapping and AAL transformation in 7.90 seconds using one CPU thread. The AAL step took 6.28 seconds. Peak process memory was about 494 MiB; all 116 regions were retained, and 96.26% of atlas voxels lay inside the brain mask. A separate rigid-registration probe took 47.8 seconds and about 817 MiB.

Linear extrapolation gives approximately 3.8 CPU hours for the straightforward processing steps across 1,719 subjects. If all 101 ambiguous cases need the measured rigid step, that adds approximately 1.34 CPU hours. These are planning estimates from a small probe, excluding full integrity checks, packing, registration failures, storage contention and review. Two workers could roughly halve compute wall time when storage is not limiting. They do not provide a reliable completion deadline for anatomical review.

The structured master would occupy about 24.33 GB. Retaining individual float32 NPY arrays adds 24.33 GB, and validity masks add 1.52 GB. These three components total approximately 50.19 GB beyond the existing download. Reserve 100 to 150 GB for the complete new delivery, NIfTI references, transformations, diagnostics and working files. The checked data filesystem had about 1.9 TB available; recheck before starting production processing.

## Evidence scope

Local aggregate reports are named `hbn_dryrun.json`, `hbn_alternate_comparison.json`, `hbn_header_mismatches.json`, `hbn_atlas_benchmark.json`, `hbn_registration_timing.json` and `hbn_alignment_review.json`. They record read-only source checks and isolated feasibility probes. No full HBN preprocessing job, final split or HBN training job was started.

## Header provenance follow-up

At 2026-11-30 00:41 UTC, a read-only audit inspected NIfTI `descrip`, `aux_file`,
`intent_name` and extension counts for all 101 ambiguous subjects and 20
unambiguous controls. Reference descriptions were identical within each group;
no tested reference field contained a run identifier, and no reference had a
header extension. These fields cannot disambiguate the selected raw run. The
[aggregate record](status/2026-11-30-hbn-header-provenance.json) contains counts
only; per-case evidence remains private. This checks the named header fields,
not every possible source of provenance, and changes no training eligibility.
