# Code and data leakage review

Reviewed 1 December 2026. The complete image scan finished at 12:21 EST
(17:21 UTC). This audit covers the current MAIR01 curated campaign and the
approved HCP, ABCD and AOMIC deliveries. It does not certify historical
experiments, other servers, or unavailable biological relationships.

An independent reviewer inspected deployed training code. A separate review
recomputed actual master identities, labels, all 45 index arrays, relationship
components, and image hashes. Training and source datasets were unchanged.
The audit used CPU and read existing files; it did not allocate a GPU.

## Findings

No direct validation or test label path into model gradients, coordinator
rewards or recovery decisions was found in the inspected deployment. Every
fold has disjoint subject indices and supplied groups, complete coverage,
one validation appearance and one test appearance per subject across five
folds. Each subject has three training appearances.

| Cohort | Subjects | Relationship check | Cross partition overlaps | Exact duplicate MRI groups |
| :--- | ---: | :--- | ---: | ---: |
| HCP | 1,113 | 445 connected family groups | 0 | 0 |
| ABCD | 10,554 | 8,874 connected family groups | 0 | 0 |
| AOMIC ID1000 | 928 | Subject identity only | 0 | 0 |

The image check read every `raw_img_np` payload directly from each structured
master array and computed SHA256. There were also zero exact duplicate groups
across cohorts. This establishes exact byte uniqueness for 12,595 images,
not absence of near duplicates or the same scan after different preprocessing.
Master sizes and modification times were unchanged throughout the scan.
The [aggregate evidence record](status/2026-12-01-leakage-review.json) contains
counts and scope without participant identifiers or private source paths.

All master IDs and classification labels match their assignment tables and
source manifests. Source record counts match the masters, source IDs are unique,
and raw source paths are unique within each cohort. Source inventory checks
confirm one selected scan per subject. Sex labels independently match HCP
unrestricted metadata, ABCD phenotype metadata and AOMIC participants metadata.

HCP grouping was recomputed over all 1,206 supplied relationship records,
joining family, mother and father identifiers transitively, including people
outside the selected cohort. There were no missing relationship fields or
duplicate metadata subjects. ABCD grouping was recomputed over all 11,860
phenotype records, joining both recorded and genetic family identifiers.
There were no duplicate or conflicting phenotype subjects. All available
relationships remain within a partition in every fold. Genetic family values
are unavailable for 161 ABCD subjects; recorded family IDs exist for all of
them. AOMIC has no family metadata.

## Deployed code evidence

The inspected releases were `f10bbcfb4ca980c027a196afd5b25e47db2359e8`
for Original and legacy Agent, and
`d020b440608b831477731584fd7ecd2dfeb28b63` for the new HCP Agent.
All 81 and 83 top level Python files respectively matched freshly recomputed
remote SHA256 values in the review copies. References below use the newer
release under `unibrain_agent/`.

1. `prepared_data.py`, lines 180 to 192 and 217 to 261, loads the requested
   split and checks actual subject indices, assignment labels, coverage and
   supplied groups. The training loop reads only `datasets['train']`.
2. `transfer_reward.py`, lines 30 to 56, chooses a reference from training
   subjects, excluding the current index. `replacement_training.py`, lines
   1433 to 1440, retrieves it from the same training dataset. Recovery probes
   are also training subsets. CPU checks passed 600 reference selection cases.
3. `evaluate` in `replacement_training.py` uses evaluation mode and
   `torch.no_grad()`. Model forwards receive the participant image and fixed
   templates. Individual tissue and atlas labels are metric references, not
   forward inputs. Training brain masks supervise extraction.
4. `registration_normalization.py` computes per image statistics without
   updating running statistics. A CPU check verified identical output for an
   image regardless of a preceding image and unchanged normalization state.
5. Checkpoints are selected by validation classification loss. Test evaluation
   is explicit and disabled by default. None of the 40 planned commands in 20
   inspected pair manifests requested it. All 248 current and archived resume
   reports had test evaluation disabled, with no test result field. No
   `test.json` existed in this campaign at inspection.
6. Those commands requested no external weights or previous pipeline
   checkpoint. Seven current run reports recorded matching random
   initialization digests. Resume identity includes fold, data, code,
   normalization and model configuration. The review did not deserialize every
   historical checkpoint to reconstruct all past operations.

The input normalizer computes statistics separately for each native volume.
The fixed template builder uses public MNI images, tissue maps and the AAL
bridge, with no cohort fitted template or normalizer found in that path.

## Boundaries required in the manuscript

1. An existing brain mask determines input centering and field of view.
   This is an auxiliary anatomical preprocessing dependency. Apply it equally
   to comparators and disclose it when reporting extraction performance.
2. Validation has been used repeatedly for method development. Freeze the
   method and selection rule before final test evaluation. Current validation
   improvements are not independent evidence of generalization.
3. Missing family information remains a limitation. These splits do not
   establish unseen site or longitudinal generalization. The audit does not
   establish that no historical experiment ever inspected test results.
4. Tissue and atlas targets are generated references. Their overlap metrics
   measure agreement with those references, not manual annotation accuracy.
5. Legacy AOMIC and ABCD Agent configurations include model gradient clipping
   absent from Original. The new HCP candidate matches that setting. This is
   an optimization confound, not a data leakage finding; do not attribute the
   legacy comparison solely to learned gradient coordination.

## Repeat the portable checks

From a checkout with NumPy installed, point the audit at one prepared cohort:

```bash
python -m unibrain_agent.leakage_audit /DATA/hcp --output /AUDIT/hcp.json
python -m unibrain_agent.leakage_audit /DATA/hcp --hash-images --output /AUDIT/hcp-images.json
```

The first command verifies actual identities, labels, five fold indices,
source records and supplied groups. The second additionally reads image
payloads to detect exact duplicates and nonfinite values. The report is
aggregate only and violations produce a nonzero exit status. Keep output
outside the immutable dataset. Run once per cohort after migration.

The portable command verifies the grouping supplied with a delivery. It does
not replace independent source genealogy checks or the cross cohort hash
comparison performed in this review. Private source metadata and subject
records remain in authorized storage.

Use the [campaign instructions](curated-campaign.md) for pinned training
releases and the [deployment guide](deployment.md) for the application.
Updating monitoring and audit code does not require replacing an active worker
release. Continue to preserve checkpoint identity and exclusive run ownership.

## Executability checks

On December 1, the existing Python suite completed 670 tests with four skips
and no failures. The 11 new leakage regression tests passed separately with
NumPy 1.26.4 and 2.2.6. They include deliberate partition overlap, related
subjects across partitions, duplicate image content, malformed sources,
nonfinite pixels and truncated data. Both NumPy versions are covered in CI.

All 32 frontend tests passed and the static frontend built successfully.
Dependency consistency and CLI startup checks passed. A separately started
backend returned HTTP 200 with the application page, then was shut down.
The portable auditor also passed actual HCP, ABCD and AOMIC split checks on
Linux. These checks verify the audit and application execution paths; they
do not establish convergence or reproduce the paper's final metrics.
