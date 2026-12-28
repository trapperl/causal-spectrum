# 159 · Protect does not form better groups than Mean-link or Ward here

**Verdict: fail.** When every grouping answers from the same pooled real counts, T-Protect has slightly **higher** mean loss than both matched rivals: gains of −0.00055 against T-Mean and −0.00015 against T-Ward, where 0.00100 was required. Both point estimates favor the rival, but the bounds do not establish that either rival is better. The broader win is not eligible, because the primary comparison did not pass.

**What the owner's mathematics changed.** The exact swap rule merged nothing: all 256 input patterns had different joint profiles in every rotation, from both the teacher and direct counts. This is therefore a test of the *approximate* extension, which at each merge minimizes the largest question disagreement. That extension did change the groups. It did not lower the mean loss.

This is an internal comparison on reused training data, not independent confirmation. [Protocol](../../desk/159.md) · [Request](../../requests/159-grouping.md) · [Replay data](replay.json) · [Summary data](summary.json)

## 1. Replay came first and matched exactly

T-Protect on fold 3 reproduced 158's `fixed` arm to the integer: all six pair totals, overall 21,901,526,800,797, joint 4,666,733,389,605, changed pairs 1,151 and 1,625, and both support minima of 14.

New matched scores on the replay fold:

| T-Protect against | Gain | Penalty | Lower bound |
|---|---:|---:|---:|
| T-Mean | −0.00024 | 0.00131 | −0.00155 |
| T-Ward | −0.00053 | 0.00158 | −0.00211 |

Both penalties exceed 0.001, so the replay **warned that a 0.001 gain might not be resolvable**. The job continued unchanged, as planned. The replay is not in the pooled result.

## 2. Three rotations and the decision

Gain is rival loss minus T-Protect loss. Positive favors T-Protect.

| Score fold | vs T-Mean | vs T-Ward | Lower bound vs T-Mean | Lower bound vs T-Ward |
|---|---:|---:|---:|---:|
| 0 | −0.00052 | −0.00084 | −0.00205 | −0.00242 |
| 1 | −0.00044 | −0.00015 | −0.00206 | −0.00174 |
| 2 | −0.00070 | +0.00053 | −0.00206 | −0.00078 |
| **Pooled** | **−0.00055** | **−0.00015** | **−0.00206** | **−0.00165** |

T-Mean had lower loss in all three folds. T-Ward had lower loss in two of three. The pooled primary penalties were 0.00150 and 0.00149, so this study could only have resolved gains larger than about 0.0015.

## 3. Ranking of all maps

| Map | Mean Brier loss | Joint 16-way loss | Largest question change from U |
|---|---:|---:|---:|
| T-Mean | 0.70870 | 0.90628 | −0.00145 |
| T-Ward | 0.70910 | 0.90639 | −0.00115 |
| **T-Protect** | 0.70925 | 0.90668 | −0.00128 |
| U, all 256 patterns | 0.71171 | 0.91232 | 0 |
| D-Ward | 0.71327 | 0.90931 | +0.00224 |
| Greedy | 0.71396 | 0.90977 | +0.00303 |
| D-Mean | 0.71434 | 0.91000 | +0.00454 |
| D-Protect | 0.71574 | 0.91101 | +0.00547 |
| Shuffled T-Protect | 0.74131 | 0.92575 | +0.04595 |
| Prior, one group | 0.74268 | 0.92637 | +0.04777 |

The last column is the signed change on the question where the map does worst relative to U. Negative means it beat U on every question.

**Maps built from teacher profiles ranked above every map built from direct counts, with the same answer procedure.** All three also had lower loss than the uncompressed 256-pattern table. In 158 the teacher's *answers* were worse than real counts. Here its profiles still gave better *groups*. This was not a planned decision, so it is a lead for a new test, not a finding with a verdict.

The shuffled map was close to the one-group prior, so which patterns share a group matters a great deal.

## 4. All seven rivals

Descriptive only, since the primary comparison failed.

| Rival | Gain | Broader penalty | Broader lower bound | Fold gains 0 / 1 / 2 |
|---|---:|---:|---:|---|
| T-Mean | −0.00055 | 0.00176 | −0.00231 | −0.00052 / −0.00044 / −0.00070 |
| T-Ward | −0.00015 | 0.00174 | −0.00190 | −0.00084 / −0.00015 / +0.00053 |
| D-Protect | +0.00649 | 0.00330 | +0.00319 | +0.00688 / +0.00496 / +0.00763 |
| D-Mean | +0.00509 | 0.00325 | +0.00184 | +0.00495 / +0.00484 / +0.00549 |
| D-Ward | +0.00402 | 0.00305 | +0.00096 | +0.00482 / +0.00273 / +0.00450 |
| Greedy | +0.00471 | 0.00313 | +0.00158 | +0.00578 / +0.00284 / +0.00551 |
| Shuffled T-Protect | +0.03206 | 0.00560 | +0.02646 | +0.03338 / +0.03168 / +0.03113 |

Without the teacher, Protect also did not come out ahead: D-Protect's gain was −0.00140 against D-Mean and −0.00247 against D-Ward, negative in all three folds for both. No bounds were planned for these two.

## 5. Protection of the worst question

Changes are T-Protect loss minus rival loss, so positive means T-Protect did worse.

| Hidden-sign pair | vs T-Mean | vs T-Ward |
|---|---:|---:|
| 1–2 | +0.00009 | −0.00020 |
| 1–3 | +0.00011 | +0.00002 |
| 1–4 | +0.00114 | +0.00056 |
| 2–3 | +0.00018 | −0.00012 |
| 2–4 | +0.00096 | +0.00026 |
| 3–4 | +0.00083 | +0.00041 |

- T-Protect's worst-question advantage was −0.00018 against T-Mean and +0.00012 against T-Ward. Positive favors T-Protect. Both are tiny, they point in opposite directions, and no statistical claim was planned for them.
- One question was more than 0.001 worse than T-Mean (pair 1–4). None was against T-Ward.
- No rival showed the pattern of lower mean loss for T-Protect with higher worst damage.

## 6. How different the groups were

| Score fold | Min support | Min T / D witness support | Changed pairs vs T-Mean | vs T-Ward | T-Protect group sizes | T-Protect group training windows |
|---|---:|---:|---:|---:|---:|---:|
| 3 (replay) | 14 | 14 / 14 | 1,151 | 1,625 | 9–26 | 333–1,612 |
| 0 | 17 | 17 / 17 | 1,332 | 1,366 | 8–32 | 316–2,115 |
| 1 | 15 | 15 / 15 | 2,018 | 1,791 | 4–34 | 201–2,060 |
| 2 | 14 | 14 / 14 | 1,146 | 1,354 | 9–30 | 513–1,680 |

- The most likely pair answer changed in 13,153 of 92,616 cases against T-Mean and 11,811 against T-Ward. The most likely joint answer changed in 3,809 and 4,341 of 15,436 windows.
- Every map had 16 groups, except the U and prior references. All 256 patterns were supported in every rotation. There were no fallbacks, identical partitions or unmatched budgets.
- Complete group-size and weight lists for every map are in the JSON files.

## 7. Run record

| | |
|---|---|
| Commit | `d6f25cfb879e3fc7a3c739682799a2348f63dc4a` |
| Attempts | One, no retries. All artificial checks and the synthetic pass succeeded first |
| Time | 57.4 s in total, 26.7 s for the private study |
| Peak memory | 164 MiB, one CPU thread, no GPU |
| Payload | 1,344 bytes for each of the eight matched maps, 1,701 with metadata |
| Scored | 7,718 originals, 15,436 windows, 42,000 paired draws per fold |
| Seeds | split 15801, order 15802, shuffle 15803, artificial 15905, bootstrap 15910–15913 |
| Versions | Python 3.12.3, g++ 13.3.0 |

Departures from the protocol: none. The two input files were passed through `TRAIN158` and `MEMBERSHIP158`, as the request allows. The old confirmation, development and final photos were not read.

## Limits

- The bounds cover sampling of held-out photos for the fitted maps. They do not cover retraining, or the choice of this question after seeing 158.
- A failure to resolve a difference does not show the three rules are equal.
- One task, eight visible bits, 16 groups. This says nothing about the exact swap rule or about other uses of it.
