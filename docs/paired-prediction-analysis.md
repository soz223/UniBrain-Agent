# Paired prediction analysis

Updated November 29, 2026. This tool analyzes completed held out predictions. It does not evaluate a checkpoint or access imaging arrays. No current training test set was evaluated while implementing it.

Create a local manifest containing matched report paths, resolved relative to the manifest:

```json
{
  "pairs": [
    {"a": "hcp/round1/agent/report.json", "b": "hcp/round1/original/report.json"},
    {"a": "hcp/round2/agent/report.json", "b": "hcp/round2/original/report.json"}
  ]
}
```

Supply the full prespecified fold and seed set when it is available. A manifest with two folds produces a two fold analysis; the tool does not silently call it five fold validation.

## Input checks

1. Both reports must be complete, with the full audited test split, a valid evaluated checkpoint fingerprint and pinned upstream source provenance. Training must have reached its configured budget or a configured validation patience stop. Smoke caps below the full training budget and limited evaluation are rejected. The paired scheduler's final `max_steps` equal to the complete budget is allowed.
2. Legacy exports require fingerprints for the separate train, validation and test arrays. Prepared cohorts require the master fingerprint and the selected fold's train, validation and test index fingerprints. All recorded data fingerprints must match between the two arms, including template and audit fingerprints when present. Prepared folds must share one master.
3. Dataset, fold, seed, test subjects and labels must match within each pair. Every included fold must use the same matched seed set. The test subject set cannot change across seeds of a fold.
4. A subject may belong to only one test fold in an analysis. Repeated cross validation partitions require separate analysis; their repeated appearances are not averaged together.
5. Each branch must keep its method, budget, normalization, coordinator configuration and pinned upstream source consistent across runs. Branch protocols and source report fingerprints are exported. Verification of the complete trainer code release remains the separate release manifest check.

## Subject bootstrap

```text
python scripts/compare_predictions.py MATCHED_REPORTS.json --output SUBJECT_COMPARISON.json
```

Within a subject's test fold, probabilities are averaged over the matched seeds. AUC, accuracy, balanced accuracy and macro F1 are then calculated on all included subjects. This is a pooled prediction ensemble estimand. It is neither the mean of fold metrics nor the mean performance of individual seeds.

The default interval resamples subjects within each diagnosis or sex class, using the same sampled indices for both arms. These intervals assume subjects are independent sampling units. They do not account for family dependence even if the original data split was family aware.

## Family bootstrap

Keep the family mapping private. CSV input must have `subject_id` and `family_group` columns. JSON input must map subject identifier strings to family group strings. Every analyzed subject needs exactly one supplied mapping. Additional cohort members are allowed in the mapping. Empty values and duplicate subject keys are rejected.

```text
python scripts/compare_predictions.py MATCHED_REPORTS.json --family-metadata PRIVATE_FAMILY_MAPPING.csv --repetitions 2000 --output FAMILY_COMPARISON.json
```

The mapping is read only from the local file. Results contain its SHA256 fingerprint and the number of groups, not family identifiers, subject identifiers or the mapping's path. Do not commit the mapping or predictions containing participant identifiers to a public repository.

Each bootstrap draw samples the observed number of families with replacement and retains all analyzed members of every sampled family. The same draw is used for both methods. Family sizes can differ, so replicate subject counts can differ. The point estimate remains pooled subject performance, not an average of family metrics.

Families represented in multiple held out folds are rejected. This detects a conflict in the supplied test membership. It does not independently verify genealogy or prove that training and validation were family isolated; the report retains the original audit's family isolation declaration for that separate purpose.

Family resampling is not stratified by individual labels because that would split families. A replicate containing only one class has undefined AUC and is excluded from the joint metric intervals. The result reports requested, valid and excluded replicate counts. At least 100 valid replicates are required. These percentile intervals condition on the fitted models, supplied families and draws containing both classes. Few independent families can make inference unreliable regardless of the number of bootstrap draws.

## Interpretation

Differences are always arm A minus arm B. Confidence intervals describe uncertainty under the stated resampling design. They do not include retraining uncertainty, site clustering, selection over many exploratory comparisons, or a correction for multiple metrics. Family resampling cannot repair training leakage. An interval excluding zero does not automatically establish a general clinical or methodological superiority claim.

The ordinary fold mean and sample standard deviation remain a separate descriptive result. Report the estimator, included fold count, seed count, sampling unit and valid bootstrap count alongside a paired interval.
