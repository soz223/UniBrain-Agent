# HCP coordinator behavior after two epochs

## Later clipping-matched candidate audit

At 2026-11-29 23:29 UTC a separate read-only audit compared all 646 first-epoch
updates from the historical and clipping-matched Agents. The
[new aggregate record](status/2026-11-29-clipmatched-policy-epoch1.json) retains
both groups and missing-field counts. Each group completed 582 policy updates.

| Epoch 1 measurement | Historical Agent | Clipping-matched candidate |
| :--- | ---: | ---: |
| Fully accepted proposals | 518 / 646 | 453 / 646 |
| Partly accepted proposals | 19 / 646 | 33 / 646 |
| Rejected proposals | 109 / 646 | 160 / 646 |
| Mean extraction coefficient | 1.032360 | 1.025976 |
| Mean registration coefficient | 0.100799 | 0.099328 |
| Mean segmentation coefficient | 0.987131 | 0.997733 |
| Mean classification coefficient | 0.957973 | 0.980999 |
| Median absolute reward | 0.00001142 | 0.00002541 |
| Rejected-action median absolute reward | 0.00000513 | 0.00001672 |
| Rejected-action maximum absolute reward | 0.00100505 | 0.00206783 |

The candidate applies real coefficient changes and learns policies, but its null
action discrepancies remain. Disabling model clipping has not removed that
measurement uncertainty. Accepted and rejected updates involve different model
states and subjects, so these summaries are not a matched noise experiment.
The two Agents also follow different trajectories; their differences cannot
isolate learning from exploration or state-dependent shielding.

The candidate does not emit the old clipping-norm field because model clipping
is disabled. This is recorded as zero observations and a null summary, not a
gradient norm of zero. Raw per-task norms remain available. A separate diagnostic
tool now reads the checkpoint clipping value and can test this exact configuration
on an isolated copy; it does not change either running Agent.

## Archived original two-epoch audit

Observed November 29, 2026, 06:21 UTC. This read only review covers fold 1, with 646 updates per epoch for each method. It read 57,183,612 bytes of existing logs and saved only [aggregate statistics](status/2026-11-29-hcp-coordination-behavior.json). No model, checkpoint, participant prediction or test evaluation was used. The snapshot records the active `f10bbcf` implementation fingerprints.

## What the policy applied

The Agent executes real coefficient changes. Reconstructing every recorded coefficient from its softmax share, original coefficient, trust radius and accepted fraction matched within 2.23e-16. Shares describe the proposal and include exploration noise; coefficients below describe the applied objective before gradient clipping. Original coefficients remain 1, 0.1, 1 and 1.

| Task | Epoch 1 mean share | Epoch 1 mean coefficient | Epoch 2 mean share | Epoch 2 mean coefficient |
|:--|--:|--:|--:|--:|
| Extraction | 0.3705 | 1.03236 | 0.0964 | 0.95106 |
| Registration | 0.2791 | 0.10080 | 0.5475 | 0.10688 |
| Segmentation | 0.2311 | 0.98713 | 0.2636 | 0.99416 |
| Classification | 0.1194 | 0.95797 | 0.0925 | 0.95021 |

The second epoch increasingly favors registration. Its mean share across successive approximately quarter epoch blocks rose from 0.440 to 0.518, 0.560 and 0.674. The applied registration coefficient increased by about 6.9 percent on average, while classification decreased by about 5.0 percent. Segmentation's mean coefficient remained slightly below its original value. The anatomical decline therefore cannot be summarized as an observed persistent increase in the segmentation coefficient. These are behavior measurements, not an isolated estimate of the learned policy: exploration and changing observations also influence the recorded actions.

| Execution measurement | Epoch 1 | Epoch 2 |
|:--|--:|--:|
| Fully accepted proposals | 518 / 646 | 485 / 646 |
| Partly accepted proposals | 19 / 646 | 36 / 646 |
| Rejected proposals with original coefficients | 109 / 646 | 125 / 646 |
| Cumulative policy updates at epoch end | 582 | 1,228 |
| Median gradient norm before clipping | 30.52 | 26.46 |
| 95th percentile norm before clipping | 2,377.40 | 7,523.59 |

Gradient clipping to norm one was active on every Agent update in both epochs. In epoch 2, median coefficient weighted individual task norms were 0.84 for extraction, 6.56 for registration, 22.13 for segmentation and 2.07 for classification. These individual norms do not sum to a contribution allocation because task gradients can cancel. Classification also had rare large norms: its unweighted 95th percentile was 8,009.61. Mean gradient magnitude alone would obscure this asymmetry. Original logs do not contain an equivalent coordinator norm series.

## Reward scale and control discrepancy

The reward is a classification advantage on another training subject. The [existing coordination audit](training-coordination-audit.md) describes its reference state and clipping difference from the independent Original experiment.

| Reward measurement | Epoch 1 | Epoch 2 |
|:--|--:|--:|
| Mean signed reward | negative 2.996e-5 | positive 1.472e-4 |
| Median absolute reward | 1.142e-5 | 1.420e-6 |
| Absolute reward at most 1e-6 | 117 / 646 | 295 / 646 |
| Absolute reward at most 1e-5 | 312 / 646 | 433 / 646 |
| Positive / negative / zero rewards | 301 / 332 / 13 | 366 / 223 / 57 |
| Accepted actions: median absolute reward | 1.300e-5 | 1.310e-6 |
| Rejected actions: median absolute reward | 5.131e-6 | 1.905e-6 |
| Rejected actions: 95th percentile absolute reward | 4.757e-4 | 9.264e-4 |
| Rejected actions: maximum absolute reward | 1.005e-3 | 2.508e-3 |

Many second epoch rewards are on a micro scale, but the distribution also has larger tails: absolute reward reaches 0.0121. Thus the statement that all rewards are negligible would be wrong. More concerning, nonzero differences remain when the shield rejects a proposal and restores the original coefficients. In epoch 2 their typical absolute magnitude exceeds that of accepted proposals. The observed null discrepancy is not bounded by the roughly 1e-6 values in the earlier short probe.

The logs cannot identify how much of this discrepancy is floating point sensitivity, GPU nondeterminism or another implementation effect. Accepted and rejected groups contain different training states and subjects, so their distributions are not randomized signal and noise controls. They establish an attribution limitation, not a measured noise corrected policy benefit. Within replay learning, rewards are standardized when minibatch standard deviation exceeds 1e-6. Small raw rewards are therefore not automatically ignored; a centered scale change can magnify unresolved variation. The logs do not record each replay minibatch's standard deviation, so its exact contribution cannot be quantified here.

Source inspection and the existing CPU restoration checks do not identify a random state leak. A later isolated GPU calibration, when a device is idle, can compare repeated shadow evaluations and replay the identical already computed gradient through both optimizer paths. That measurement has not been run here. The current reward receives no new threshold, and the active implementation remains unchanged.

## Recorded policy learning quantities

The same snapshot contains 582 policy learning records per role in epoch 1 and 646 in epoch 2. The quantities below have different definitions and should not be compared as a direct signal to noise ratio.

| Recorded quantity | Epoch 1 | Epoch 2 |
|:--|--:|--:|
| Raw classification advantage, median absolute value | 1.142e-5 | 1.420e-6 |
| Critic TD squared loss, range of four role medians | 0.9615 to 0.9678 | 0.9414 to 0.9566 |
| Extraction actor objective, median | negative 0.1105 | negative 1.1032 |
| Registration actor objective, median | negative 0.1319 | negative 1.2862 |
| Segmentation actor objective, median | positive 0.0184 | negative 1.2296 |
| Classification actor objective, median | negative 0.2452 | negative 1.2843 |

The critic loss is a squared prediction residual against a target containing possibly standardized replay reward plus a discounted target critic term, with discount 0.95. The actor objective is the negative mean critic output evaluated at candidate actions. It is not a measured classification improvement. Separate Q values, bootstrap contributions and replay minibatch reward scales are not logged, so their distributions or relative influence cannot be recovered from these scalar losses.

Actor and critic Adam learning rates are fixed at 5e-4. Comparing that learning rate directly with a raw reward around 1e-6 does not establish that the rate is too large: reward normalization, gradients and optimizer state intervene. Early critic initialization or bootstrapping dominating weak reward information remains a hypothesis. The recorded losses and actor objectives quantify learning activity but do not verify that hypothesis or explain the validation AUC difference. No algorithm change follows from this scale comparison.

## Relation to the observed outcome

| Validation at epoch 2 | Original | Agent |
|:--|--:|--:|
| AUC | 0.982065 | 0.982308 |
| Accuracy | 0.914798 | 0.892377 |
| Classification CE | 0.202756 | 0.458273 |
| Tissue Dice | 0.413611 | 0.345966 |
| Atlas Dice | 0.231580 | 0.201147 |

The AUC difference is about 0.000243, or 0.0243 percentage points. It does not establish Agent superiority in one fold after two epochs. The Agent's own tissue Dice declined from 0.38673 to 0.34597 while segmentation CE fell from 0.16951 to 0.11967 and transferred foreground fraction fell from 0.14604 to 0.11420. This supports the observer's supervision shrinkage risk flag. It does not identify the coefficient policy as the cause.

The evidence shows a functioning and increasingly registration oriented coordinator, an unresolved null reward discrepancy, and weaker anatomical and threshold based classification outcomes at this checkpoint. It does not yet establish that coordination improves generalization or caused the anatomical decline. The independent Original also follows a different clipping trajectory. No algorithm, supervision target or running experiment was changed for this audit.
