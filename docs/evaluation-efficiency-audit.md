# Validation efficiency audit

Reviewed November 29, 2026. This is a read-only review of training commit
`f10bbcf` and pinned upstream `utils.py`, SHA256
`1a4c3f4f8b0151e3b6e6c8105a394f49c105211e383f7d428e60a20b44df632a`.
No evaluator, training release, run output or GPU process was changed.

The supplied AOMIC validation snapshots advanced from 32 to 80 of 186 subjects
over 167 seconds, approximately 3.48 seconds per subject in that interval. This
is a progress observation, not an instrumented timing breakdown. The costs below
are visible in source; their contributions to wall time remain unmeasured.

## Confirmed metric contract

The AAL metric averages a fixed list of 116 SPM labels, beginning with 2001,
2002, 2101, 2102 and ending with 9140, 9150, 9160, 9170. It does not compare the
integer range 1 through 116. Model predictions map atlas channel indices back to
those template values before evaluation.

The approved `resample_v2_20261123` HCP, AOMIC and ABCD templates each contained
background plus exactly these 116 labels. One fixed master row per dataset also
contained exactly that vocabulary, with tissue labels 0, 1, 2, 3 and no unknown
AAL label. This was a template and three-row check, not a new cohort-wide audit.
The prepared loader separately checks each accessed reference against its
template vocabulary.

| Metric | Contract that an optimization must retain |
| :--- | :--- |
| Tissue and registration Dice | Mean over fixed labels 1, 2, 3; each class uses `(2 * intersection + 1e-5) / (prediction_count + reference_count + 1e-5)` |
| AAL Dice | Same formula, averaged over all 116 fixed SPM labels, including absent classes |
| Tissue and AAL Jaccard | Per-class `TP / (TP + FP + FN + 1e-7)`, then the same fixed-class mean |
| Both-empty class | Dice equals 1; Jaccard equals 0. Do not harmonize these conventions during a speed change |
| Brain Dice and Jaccard | Operate on the continuous combined extraction mask, not a thresholded mask. Preserve the upstream precision/recall F1 expression and its epsilon placement |
| Validity masking | Tissue predictions and references are zeroed outside validity. Registration validity is transported by nearest sampling. Atlas overlap is not masked by tissue validity. Keep existing diagnostic foreground selections |
| Cohort summary | Compute each subject's metric first, then the arithmetic mean across subjects. Do not replace it with pooled voxel or region counts |
| Registration MI | NumPy two-dimensional histogram with 2,000 bins per axis and its current per-volume ranges, followed by the natural-log mutual information expression |
| Registration CC | Centered correlation with the existing zero-denominator branch. It is not numerically identical to `1 - GCC_loss`, which uses a different variance expression and epsilon |

## Source-visible costs

For the paper pipeline, each subject invokes 125 per-class Dice calculations and
119 per-class Jaccard calculations. The AAL pair accounts for 232 of those 244
calculations. Each scans the complete volume for class membership and reductions.
The upstream list aggregator constructs a CPU `FloatTensor` from scalar results;
with CUDA inputs, this requires scalar transfers to the host. Additional Python
`float` and `item` calls collect individual losses and diagnostic values.
Jaccard also computes an unused true-negative reduction on every class.

MI copies both the warped image and the unchanged image template to CPU for each
subject. Its dense 2,000 by 2,000 histogram has four million entries. The float64
histogram, joint probabilities and product of marginals each require about
30.5 MiB, before other arrays. This is a plausible CPU cost; no GPU or CPU timing
profile was collected to identify it as the dominant cause.

The prepared loader additionally scans each subject's four volumes for finite
values, checks label ranges and computes atlas unique values before copying the
arrays. Training uses that same loader, so this alone does not explain a
validation versus training difference.

## Training-probe and timing asymmetry

The campaign requests a fixed 64-subject training probe for each arm. After
validation, `replacement_training.evaluate` also runs on this probe for Original,
including anatomical overlap, registration MI/CC, losses and diagnostics. Anchored
Agent instead calls `anchored_taskforce.classification_probe`, which collects
classification predictions and CE only. Both paths execute the full model
forward; Original additionally performs the expensive anatomical metrics.

The epoch row is appended only after this training probe, and checkpoint writes
follow it. Validation progress can therefore reach the full subject count while
the report and checkpoint still describe the preceding epoch. That ordering is
confirmed by code; a progress snapshot alone does not identify which operation
is currently taking time or establish a stalled worker.

Report `train_seconds` is accumulated worker wall time from the start of the
training-loop envelope, not a model-optimizer timer. It includes validation,
training probes, gradient diagnostics, policy work and checkpoint operations
within that interval, plus recorded elapsed time retained across resumes. It
excludes preparation before that timer and scheduler waiting between workers.
Its difference between arms cannot isolate optimizer or coordination overhead,
especially with these unequal training-probe costs. A cost comparison must time
model updates, coordination, diagnostics, evaluation and checkpoint I/O separately,
with appropriate device synchronization in an isolated measurement.

A future explicitly versioned comparison could use the classification-only
training probe for both arms with identical subjects and classification semantics.
It would remove Original's extra probe anatomy metrics, so the reporting contract
must record that change. Full validation metrics would remain intact. No current
loop, metric or run was changed by this review.

## Proposed order of work

First, collect per-class prediction counts, reference counts and matching counts
once for each image pair, then reuse them for Dice and Jaccard. An index mapping
must retain the fixed noncontiguous SPM vocabulary and map other values to a
separate ignored-label bucket; casting arbitrary float labels to integers is
not equivalent. Histogram counts avoid materializing a 116 by volume one-hot
array. Preserve upstream float32 arithmetic and class order, and transfer the
result vector to CPU once before the existing mean. Collect other GPU scalar
metrics together where that does not change their arithmetic.

A CPU control compared this count-based calculation with the actual AST-extracted
pinned upstream functions on 24 arrays of shape 5 by 7 by 9. It covered both
vocabularies, background-only arrays, a single foreground class, random labels,
unknown fractional and negative values, NaNs and validity-like zeroing. All
result pairs were exactly equal; maximum absolute difference was zero. The
both-empty Dice and Jaccard conventions were explicitly checked. CUDA remained
uninitialized. This establishes equivalence for these CPU fixtures only, not
full-volume GPU equivalence or a speedup measurement.

Second, cache the unchanged template's CPU array for MI while keeping the
existing `numpy.histogram2d` calculation. Removing duplicate transfers is a
smaller change than replacing the histogram algorithm. Sparse MI or alternate
binning needs separate checks for range selection, constant images, rightmost
bin edges, floating-point accumulation and logarithms. Reducing the bin count
would change the metric and is outside this proposal.

Before adoption, profile an isolated evaluator on an idle GPU and compare every
metric per subject with the pinned evaluator on the same frozen checkpoint and
inputs. Include missing classes, full-volume masks, partial validity and constant
intensity controls. Record numerical tolerances explicitly if GPU reduction order
prevents bitwise equality. Any accepted evaluator change belongs to a new release
and must be applied identically to Original and Agent; current runs and published
metric definitions remain unchanged.

## Live validation stack observation

On 2026-11-29 near 23:56 UTC, a single registered faulthandler diagnostic signal
to the verified candidate worker sampled `evaluate` inside upstream
`mutual_information`, then NumPy `histogram2d` and `histogramdd`. The worker
subsequently completed all 223 validation subjects and the scheduler rotated
normally. This confirms that the sampled execution was evaluating registration
MI. One stack sample cannot quantify its share of runtime or establish that it
is the dominant bottleneck. No evaluator or running configuration was changed.
