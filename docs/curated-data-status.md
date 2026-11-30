# Curated cohort status

Checked 2026-11-29 UTC. This is a data readiness record, not a model performance report.

The active data registry is `data_prepared/dataset_registry.json`. The current approved delivery is `data_prepared/resample_v2_20261123/`. Keep this relative layout when moving to another authorized server. Retired datasets and their checkpoints remain archived.

| Cohort | Subjects | Task | Fold 1 train / validation / test | Isolation | Current use |
| :--- | ---: | :--- | :--- | :--- | :--- |
| HCP | 1,113 | Sex classification | 646 / 223 / 244 | Family and subject | Approved delivery |
| ABCD | 10,554 | Sex classification | 6,375 / 2,076 / 2,103 | Family and subject | Approved delivery |
| AOMIC ID1000 | 928 | Sex classification | 556 / 186 / 186 | Subject | Approved delivery |
| HBN | 1,719 downloaded | Planned sex classification | Not constructed | Not yet established | Preparation and spatial validation required |
| ABIDE | Replacement sources pending | Diagnosis | Retired split retained | Requires new delivery audit | Training disabled |
| ADHD | Replacement sources pending | Diagnosis | Retired split retained | Requires new delivery audit | Training disabled |

## Inputs and references

Each approved cohort provides one selected T1w scan per subject, a memory mapped structured `unibrain_master.npy`, and five sets of indices under `rounds/round1` through `round5`. Labels are 0 female and 1 male. Each subject appears once in test, once in validation, and three times in training.

Every image array is 96 × 96 × 96. The input retains nonbrain tissue, but a source brain mask determines the center and extent of the resampling grid. Extraction experiments must disclose this preparation because the input already benefits from a brain location estimate. Voxel spacing can increase beyond the 2 mm base spacing to preserve the complete native brain foreground.

Brain, tissue and AAL references are processing-derived annotations. Tissue classes are 0 background or unannotated, 1 CSF, 2 GM and 3 WM. AAL retains the original noncontiguous 116-region vocabulary. The supplied templates contain the same vocabulary, with background as the additional value.

The shared training templates use fixed public TemplateFlow MNI152NLin2009cAsym T1, brain-mask and tissue-probability images. `resample_v2_20261123/code/prepare_templates.py` computes their grid and intensity normalization from those public images only; it derives tissue labels by probability argmax. No cohort training, validation or test subject enters this template construction. Each cohort's `templates/resample_provenance.json` records the public URLs and source hashes, and all three cohorts have identical template-array hashes.

The AAL spatial bridge uses public SPM Colin27 to public MNI152NLin6Asym registration, followed by the official TemplateFlow MNI6 to MNI2009c transform. The first bridge is recorded by `data_unibrain/hcp_rebuild_20261111/upgrade_template.py` and the shared `templates/template_provenance.json`; the current builder copies the resulting atlas and applies the second transform. The bridge does not fit a cohort-specific average. These fixed public templates are a preparation choice for the present experiments; equality with the original UniBrain repository's template bytes has not been established.

Use each subject's `tissue_valid_mask.npy` when evaluating tissue predictions. Unannotated voxels inside the brain must not count as background. Training retains the original UniBrain transferred-template supervision; these reference masks do not introduce a new subject-level segmentation loss.

## Verification and boundaries

The delivery reports cover every subject and report zero unresolved failures. HCP retains eleven atlas-boundary cases with documented annotation limitations. Their annotations were retained rather than clipped to improve overlap scores.

An independent read-only audit checked all 12,595 subject QC records and all 45 split-index arrays. Recorded raw-image and processed-image hashes have no duplicates within any cohort. Nine subjects per cohort were sampled across train, validation and test: master arrays matched the individual NPY files, stored checksums matched, and each NIfTI image and label volume matched the declared affine and its NPY array. This sampled geometry check does not establish cohort-wide anatomical accuracy.

Sex labels matched their independent source metadata for every subject: HCP unrestricted metadata, ABCD phenotype metadata, and AOMIC participants metadata. HCP had no cross-split overlap in family, mother or father IDs. ABCD had no overlap in family IDs or available genetic-family IDs. Genetic-family metadata were unavailable for 161 ABCD subjects; their recorded family IDs remain present and isolated.

The indexed loader independently checks actual master IDs and labels against the assignment table, all fifteen index arrays, subject and supplied group disjointness, fold coverage, template shapes and geometry, atlas vocabulary, validity-mask structure, and audited checksums. HCP has an audited whole-file checksum, AOMIC an audited row-payload checksum, and ABCD audited row-chunk checksums. The loader verifies these while computing a portable whole-file fingerprint.

Large-file fingerprints may be reused on Linux only while resolved path, size, modification time, change time, inode and device match. Windows rehashes files because memory-mapped writes may leave timestamps unchanged. Store the cache outside the immutable dataset. A resumed run must retain the same data fingerprints.

HCP's new and retired deliveries have identical subject order, classification labels and all fifteen fold-index arrays. Their image preprocessing differs. New comparisons therefore start as separate experiments with identical random initialization for Original and Agent, rather than mixing old and new input versions.

AOMIC has no verified family metadata. Its subject split does not establish family isolation. All cohorts use one selected scan per person; this does not establish temporal generalization or site holdout performance.

## HBN preparation boundary

All 13,752 selected HBN files have downloaded, approximately 227.1 GB. All 1,719 subject inventories and image headers have been checked, and their sex labels match the downloaded official phenotype metadata. Full pixel QC completed on 2026-11-29 at 08:07 UTC with zero read or computation errors. It found 83 cases below the heuristic raw/reference correlation threshold of 0.8 and two canonical-grid mismatches. Sampled visual and registration probes show why these flags require review instead of automatic exclusion. The download record still sets `training_allowed` to false; no approved master array or five-fold delivery exists. See the [executable HBN readiness plan](hbn-readiness-plan.md) and [aggregate audit](hbn-alignment-audit-20261129.json).

Among the 1,719 selected subjects, 101 have an ambiguous raw run number in the derivative provenance. Reference-to-raw alignment must be reviewed before training. Native tissue codes GM=1, WM=2 and CSF=3 must be remapped to the project codes CSF=1, GM=2 and WM=3. These are preparation requirements, not reasons to silently exclude subjects.

## Transfer

Keep the approved master, folds, templates, status and audit records, assignment metadata, and per-subject validity masks together. The indexed loader does not require duplicate full image arrays for each fold. Keep subject and family metadata and controlled-access source images in authorized storage. Public code and aggregate results belong in GitHub; model bundles and private artifact transfers follow the separate migration workflow.

The [early training evidence](curated-early-training-20261129.md) records the first full validation checkpoints and registration-target diagnostics. These early values are separate from data readiness and final five-fold performance.

## Portable preprocessing core

The audited [native resampling core](native-resampling.md) is now in GitHub.
Its grid and normalization results match the retained delivery implementation
on 64 synthetic cases and one real aligned image/mask pair, including the final
resampled intensity bytes. Current datasets were not regenerated. Cohort-specific
annotation transformations, source access and master/fold construction still use
the retained preparation delivery; the shared core alone is not a native-data
rebuild command.
