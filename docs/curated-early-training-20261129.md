# Curated-cohort training evidence

## Current read-only verification

Snapshot: 2026-11-29 21:24:40 UTC, following an initial read-only observation at 21:19:59 UTC. This supersedes the earlier runtime status below. All results are fold 1 validation results: HCP has 223 validation subjects, AOMIC 186 and ABCD 2,076. No test result field or test output file was found in any of the six run directories; `latest_test` remains null. These are not five-fold means or SDs. The [aggregate snapshot](curated-training-snapshot-20261129-2124.json) preserves every completed validation record, checkpoint metadata, runtime evidence and the failed gradient record. This audit only read training state. A separate orchestration action resumed AOMIC as documented below; the audit itself changed no training process, configuration or checkpoint.

### Runtime state

| Cohort | Arm | Last logged update | Completed validation epoch | Recovery restarts | Observed state |
| :--- | :--- | :--- | :--- | :--- | :--- |
| HCP | Original | 9690 | 15 | 0 | Completed slice; shared lane blocked |
| HCP | Agent | 9250 | 14 | 1 | Failed; no active worker |
| AOMIC | Original | 7939 | 14 | 0 | Active training in independent resumed lane |
| AOMIC | Agent | 7784 | 14 | 0 | Waiting normally in resumed AOMIC lane |
| ABCD | Original | 19125 | 3 | 0 | Completed slice; waiting for Agent |
| ABCD | Agent | 18201 | 2 | 0 | Active training; observed step progression |

The original small lane remains `needs_attention`, and its controller has exited. HCP Original is still waiting behind the failed HCP Agent. Both AOMIC arms were also blocked in the initial 21:20 UTC observation. An independent `aomic_resume_20261129` campaign subsequently resumed their existing fold, checkpoints and 1000-epoch configuration with the same f10bbcf training code. At 21:24:40 UTC, AOMIC Original had an actual worker and advanced from 7,784 to 7,939 updates in epoch 15; its Agent arm was waiting for its turn. ABCD Original is waiting normally while ABCD Agent trains. The ABCD worker was present in process and GPU listings and advanced from 18,056 to 18,201 updates. Both active workers had finite, nonzero required gradients. Normal per-epoch checkpoint resumes are not counted as recovery restarts.

HCP Agent failed after 9,250 completed updates during epoch 15. Its first nonzero worker exit was at 17:43:25 UTC; a checkpoint replay failed again at 17:48:35 UTC. The failed classification gradients to `ext_net`, `reg_net` and the image input were finite but exactly zero. The last successful update record still has finite, nonzero gradients; it must not be substituted for the failed record stored under `report.gradient_verification.last_step`. The existing last/stable/best checkpoints remain present. The shared lane stopped after the repeated failure, so the current supervisor has not achieved sustained automatic recovery for this case.

The 08:05 UTC maintenance slot followed the normal epoch 4 completion. HCP Agent subsequently completed epochs 5 through 14 and entered epoch 15. The later failure and deterioration are not attributed to that maintenance window. Their causal mechanism remains under investigation.

### Latest completed validation

| Cohort | Arm | Epoch | AUC | Accuracy | Brain Dice | Tissue Dice | Atlas Dice |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| HCP | Original | 15 | 0.992939 | 0.901345 | 0.930263 | 0.407392 | 0.308977 |
| HCP | Agent | 14 | 0.959341 | 0.547085 | 0.975722 | 1.850e-09 | 0.000031 |
| AOMIC | Original | 14 | 0.992471 | 0.962366 | 0.960512 | 0.385592 | 0.474502 |
| AOMIC | Agent | 14 | 0.923433 | 0.758065 | 0.982640 | 0.313010 | 0.256467 |
| ABCD | Original | 3 | 0.929968 | 0.852601 | 0.942637 | 0.432061 | 0.460414 |
| ABCD | Agent | 2 | 0.840041 | 0.657996 | 0.966452 | 0.303548 | 0.229677 |

Latest rows can represent different training budgets. In particular, HCP Original is at epoch 15 while Agent last validated at epoch 14; ABCD Original is at epoch 3 while Agent last validated at epoch 2. The comparisons below use the latest common completed epoch instead. Tables report latest checkpoints, not the earlier checkpoints selected by minimum validation classification loss.

### Matched classification results

| Cohort | Arm | Epoch | AUC | Accuracy | Balanced accuracy | Sensitivity | Specificity | Classification loss |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| HCP | Original | 14 | 0.985392 | 0.825112 | 0.806931 | 0.613861 | 1.000000 | 0.568892 |
| HCP | Agent | 14 | 0.959341 | 0.547085 | 0.500000 | 0.000000 | 1.000000 | 3.166008 |
| AOMIC | Original | 14 | 0.992471 | 0.962366 | 0.961601 | 0.943820 | 0.979381 | 0.200306 |
| AOMIC | Agent | 14 | 0.923433 | 0.758065 | 0.747654 | 0.505618 | 0.989691 | 1.526951 |
| ABCD | Original | 2 | 0.910127 | 0.789981 | 0.800930 | 0.674645 | 0.927215 | 0.450586 |
| ABCD | Agent | 2 | 0.840041 | 0.657996 | 0.682422 | 0.400709 | 0.964135 | 1.612102 |

### Matched intermediate results

| Cohort | Arm | Epoch | Brain Dice | Brain Jaccard | Tissue Dice | Tissue Jaccard | Atlas Dice | Atlas Jaccard | Registration MI | Registration CC |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| HCP | Original | 14 | 0.928327 | 0.866464 | 0.427853 | 0.289334 | 0.322942 | 0.213074 | 0.951361 | 0.825827 |
| HCP | Agent | 14 | 0.975722 | 0.952614 | 1.850e-09 | 0.000000 | 0.000031 | 0.000016 | 0.822178 | 0.626923 |
| AOMIC | Original | 14 | 0.960512 | 0.924141 | 0.385592 | 0.262028 | 0.474502 | 0.331905 | 0.985547 | 0.883278 |
| AOMIC | Agent | 14 | 0.982640 | 0.965887 | 0.313010 | 0.193016 | 0.256467 | 0.158964 | 0.892675 | 0.774483 |
| ABCD | Original | 2 | 0.936435 | 0.882716 | 0.433682 | 0.296513 | 0.481576 | 0.339304 | 1.010031 | 0.874352 |
| ABCD | Agent | 2 | 0.966452 | 0.935651 | 0.303548 | 0.188625 | 0.229677 | 0.142259 | 0.881818 | 0.727633 |

All intermediate scores use processing-derived references. In each matched cohort comparison, Agent has higher brain-extraction Dice but lower classification AUC, tissue Dice, atlas Dice and registration CC. The evidence does not support an overall Agent advantage. HCP Agent still has AUC 0.959341 at epoch 14, but sensitivity is zero and balanced accuracy is 0.5: high ranking AUC does not mean its default classification threshold is useful.

### Matched supervision-geometry diagnostics

| Cohort | Arm | Epoch | Affine determinant | Target foreground fraction | Segmentation objective loss | Subject-foreground CE | Foreground-outside fraction |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| HCP | Original | 14 | 0.606641 | 0.146403 | 0.138275 | 2.143850 | 0.002244 |
| HCP | Agent | 14 | 0.000569 | 0.000125 | 0.000946 | 11.933287 | 0.999140 |
| AOMIC | Original | 14 | 0.630589 | 0.167647 | 0.198627 | 2.428644 | 0.002401 |
| AOMIC | Agent | 14 | 0.424857 | 0.113003 | 0.052504 | 5.952193 | 0.037350 |
| ABCD | Original | 2 | 0.558904 | 0.148570 | 0.113006 | 2.013412 | 0.003660 |
| ABCD | Agent | 2 | 0.396338 | 0.105285 | 0.053538 | 6.354457 | 0.060911 |

HCP Agent has nearly zero tissue and atlas overlap while its segmentation-objective loss is also nearly zero. Its mean affine determinant and transferred-target foreground fraction are only 0.000569 and 0.000125, respectively. This is substantial task degeneration, not successful anatomical convergence. AOMIC and ABCD also show smaller transferred targets and worse subject-reference metrics in Agent. These trajectories support investigating the coordination strategy and transferred supervision; they do not by themselves identify a unique cause. The failed HCP gradient check is an additional runtime failure after the deterioration was already visible.

## Archived early observations

The following 08:04 UTC snapshot is retained as historical evidence. Statements about then-active workers or the absence of restarts describe that early observation period only.

Snapshot: 2026-11-29 08:04 UTC. These are full validation results from fold 1 of the approved `resample_v2_20261123` data. HCP has 646 training and 223 validation subjects; AOMIC has 556 training and 186 validation subjects. No test result is reported here. Each row represents one checkpoint, so these values are not five-fold means and have no fold SD.

Both arms retain the full UniBrain components, matched initialization and subject order. The Agent arm uses the existing anchored gradient coordinator. Training remains scheduled for 1000 epochs with patience 0. `budget_exhausted` at an epoch boundary means that arm yielded its scheduled time slice.

## Classification

| Cohort | Arm | Epoch | Validation AUC | Accuracy | Balanced accuracy | Classification loss |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| HCP | Original | 1 | 0.981821 | 0.695067 | 0.663366 | 0.640849 |
| HCP | Agent | 1 | 0.979711 | 0.748879 | 0.722772 | 1.005139 |
| HCP | Original | 2 | 0.982065 | 0.914798 | 0.916166 | 0.202756 |
| HCP | Agent | 2 | 0.982308 | 0.892377 | 0.883745 | 0.458273 |
| HCP | Original | 3 | 0.985879 | 0.923767 | 0.920102 | 0.172687 |
| HCP | Agent | 3 | 0.982876 | 0.910314 | 0.912068 | 0.280618 |
| HCP | Original | 4 | 0.986204 | 0.793722 | 0.772277 | 0.401738 |
| HCP | Agent | 4 | 0.982227 | 0.780269 | 0.757426 | 1.139695 |
| AOMIC | Original | 1 | 0.922738 | 0.795699 | 0.802270 | 0.470955 |
| AOMIC | Agent | 1 | 0.918452 | 0.844086 | 0.845419 | 0.440841 |
| AOMIC | Original | 2 | 0.971736 | 0.897849 | 0.896502 | 0.228088 |
| AOMIC | Agent | 2 | 0.923781 | 0.827957 | 0.823468 | 0.644077 |
| AOMIC | Original | 3 | 0.986911 | 0.930108 | 0.926966 | 0.210896 |
| AOMIC | Agent | 3 | 0.917410 | 0.758065 | 0.749044 | 1.071542 |

The Agent's first-epoch AUC is slightly lower in both cohorts, while threshold-based accuracy is higher. In HCP epoch 2, the AUC difference is only 0.000243 in the Agent's favor; Original has higher accuracy and lower classification loss. The early results do not establish an overall Agent advantage or convergence.

In AOMIC epoch 2, Original improves substantially while Agent improves only slightly in AUC and declines in accuracy. The matched AUC gap is 0.047956 in Original's favor. Both arms continue the scheduled training; these observations do not justify selecting a final method from two epochs.

By AOMIC epoch 3, the AUC gap widens to 0.069501 and Agent accuracy falls to 0.758065. Its classification loss rises even though the run remains operationally stable. Stability and method effectiveness are separate claims.

HCP epoch 4 retains high AUC in both arms, but both have lower accuracy and sensitivity than in epoch 3, with specificity equal to one. Probability calibration and threshold-based outcomes therefore also fluctuate in Original; the observed classification instability is not exclusive to Agent.

Training-probe AUC uses a fixed balanced sample of 64 training subjects. It is not a full-training-set AUC. The corresponding first-epoch values are HCP Original 0.992188, HCP Agent 0.989258, AOMIC Original 0.977539 and AOMIC Agent 0.940430.

## Anatomical references

| Cohort | Arm | Epoch | Brain Dice | Tissue Dice | Atlas Dice | Registration MI | Registration CC |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| HCP | Original | 1 | 0.919274 | 0.416105 | 0.315602 | 0.870553 | 0.814745 |
| HCP | Agent | 1 | 0.928852 | 0.386728 | 0.337641 | 0.989701 | 0.850740 |
| HCP | Original | 2 | 0.924296 | 0.413611 | 0.231580 | 0.869128 | 0.782325 |
| HCP | Agent | 2 | 0.936217 | 0.345966 | 0.201147 | 0.925365 | 0.763847 |
| HCP | Original | 3 | 0.932259 | 0.400007 | 0.285141 | 0.903105 | 0.803187 |
| HCP | Agent | 3 | 0.946660 | 0.301947 | 0.150690 | 0.883122 | 0.715999 |
| HCP | Original | 4 | 0.923808 | 0.420985 | 0.279877 | 0.895822 | 0.785995 |
| HCP | Agent | 4 | 0.949795 | 0.191327 | 0.109341 | 0.844705 | 0.666245 |
| AOMIC | Original | 1 | 0.963413 | 0.388115 | 0.397918 | 0.903943 | 0.860180 |
| AOMIC | Agent | 1 | 0.966259 | 0.435831 | 0.522175 | 1.032980 | 0.919078 |
| AOMIC | Original | 2 | 0.953930 | 0.426266 | 0.446825 | 0.953507 | 0.881606 |
| AOMIC | Agent | 2 | 0.968865 | 0.423194 | 0.496824 | 1.041807 | 0.913151 |
| AOMIC | Original | 3 | 0.952188 | 0.423184 | 0.460460 | 0.965757 | 0.882353 |
| AOMIC | Agent | 3 | 0.968595 | 0.381701 | 0.379985 | 0.969510 | 0.855085 |

These scores compare predictions with processing-derived references. They do not measure agreement with manual annotations. HCP's first-epoch Agent improves brain and atlas Dice but lowers tissue Dice. AOMIC's first-epoch Agent improves all three Dice scores. Both HCP arms have lower atlas Dice in epoch 2; Agent's tissue and atlas Dice are then below Original.

AOMIC's second-epoch Agent retains higher brain and atlas Dice and higher registration MI/CC, but slightly lower tissue Dice. Its classification deficit coexists with stronger results in several intermediate tasks, so the evaluation must retain all task metrics.

## Registration and segmentation diagnostics

| HCP arm | Epoch | Mean affine determinant | Transferred-target foreground fraction | Target/reference Dice | Training-objective segmentation loss in validation | Subject-foreground CE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 1 | 0.838512 | 0.199777 | 0.406869 | 0.230555 | 0.800405 |
| Agent | 1 | 0.605465 | 0.146043 | 0.416765 | 0.169514 | 1.284660 |
| Original | 2 | 0.666982 | 0.159072 | 0.359455 | 0.182475 | 1.667724 |
| Agent | 2 | 0.468650 | 0.114197 | 0.334820 | 0.119667 | 2.584495 |
| Original | 3 | 0.632385 | 0.151089 | 0.384521 | 0.154857 | 1.781176 |
| Agent | 3 | 0.398222 | 0.097006 | 0.284322 | 0.098629 | 3.323997 |
| Original | 4 | 0.593398 | 0.143073 | 0.383836 | 0.148567 | 2.059654 |
| Agent | 4 | 0.325484 | 0.079450 | 0.243459 | 0.088346 | 4.780850 |

Lower segmentation-objective loss does not imply better agreement with the subject's tissue reference. The changing affine determinant and target foreground fraction show that the transferred supervision also changes during joint optimization. Similar contraction appears in Original, so these observations cannot be attributed solely to the Agent. Continue observing all tasks before changing the original baseline.

At epoch 2, the diagnostic foreground-outside fraction is 0.039443 for Agent and 0.003582 for Original. Agent's lower segmentation-objective loss coincides with a smaller determinant, less target foreground and higher subject-foreground cross entropy. This is evidence of a task tradeoff or supervision-geometry problem requiring investigation, rather than evidence that lower loss alone establishes anatomical improvement.

At HCP epoch 3, Agent's foreground-outside fraction rises to 0.104051 while Original is 0.005435. Agent brain Dice improves, but tissue and atlas Dice continue declining despite its high classification AUC. Required gradients remain finite and nonzero. Gradient connectivity therefore does not establish useful optimization of every task, and this run does not demonstrate an overall Agent advantage. The continuing paired runs are retained unchanged for diagnosis.

At HCP epoch 4, Agent's foreground-outside fraction reaches 0.198048, versus Original's 0.004152. Agent retains better extraction Dice but has substantially worse tissue and atlas Dice. Its progressively smaller transferred target and lower segmentation-objective loss coexist with worsening subject-reference cross entropy, reinforcing the need for an isolated causal diagnosis before any method-effectiveness claim.

The approved builder defines `valid = (tissue > 0) | ~brain`. Consequently, positive tissue labels are valid by construction. A fresh check of nine previously audited subjects per cohort, 27 in total, found exact equality with that definition and zero invalid voxels carrying positive tissue labels. This is a construction argument plus sampled verification, not a new exhaustive scan of all 12,595 image volumes. Omitting an additional validity intersection from a diagnostic already restricted to `tissue > 0` cannot explain this discrepancy under that data contract.

At AOMIC epoch 2, Original and Agent respectively have mean affine determinants 0.766744 and 0.599720, target foreground fractions 0.203878 and 0.159465, segmentation-objective losses 0.183770 and 0.128660, and subject-foreground cross entropies 1.299929 and 1.613008. The same lower-loss and smaller-target pattern therefore warrants tracking beyond HCP.

At AOMIC epoch 3, Agent's determinant is 0.508203, target foreground fraction 0.135128, segmentation-objective loss 0.103283 and subject-foreground cross entropy 2.209675. Original's corresponding values are 0.718165, 0.190952, 0.181396 and 1.416886. Agent's tissue and atlas Dice are now also lower than Original. Both cohorts therefore provide concrete examples requiring investigation of gradient coordination and transferred-template geometry, beyond checking for runtime failures or finite gradients.

## Execution evidence

HCP Agent completed 646 first-epoch model updates and 582 policy updates. AOMIC Agent completed 556 model updates and 492 policy updates. Required gradient paths remained finite and nonzero, and no worker restart was observed. Applied task weights changed during training; a shield can reject individual proposals and retain the original weights for that step. Bootstrap qualification controls stable-checkpoint eligibility, not whether the coordinator is called.

The source reports are `hcp/round1/{original,agent}/report.json` and `aomic/round1/{original,agent}/report.json` beneath the experiment root. `updates.jsonl` and `health.json` establish live progress between report saves. The immutable training release is `f10bbcfb4ca980c027a196afd5b25e47db2359e8`. Preserve the recorded histories and distinguish these early observations from final selected results; live `last.pt` and `best.pt` files can advance as training continues.
