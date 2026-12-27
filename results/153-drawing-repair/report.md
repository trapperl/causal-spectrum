# 153 · Drawing repair: results

**Splitting contexts whose outcomes differ, the owner's mathematics, did the work.** It raised the ink score for a covered piece from 0.1% to 60.9%, and to 13.6% when the evidence was scrambled. The merged roles added a small amount, 0.7 points. The prespecified threshold is met. This shows filling in covered pieces, not drawing quality.

| Model | Ink F1 | 2TP / (2TP + FP + FN) |
|---|---|---|
| **Repaired** | **60.9%** | 192866 / 316522 |
| Same learner, no role questions | 60.2% | 188268 / 312588 |
| Evidence scrambled | 13.6% | 32176 / 236115 |
| Most common spelling for that animal and piece | 5.4% | 11428 / 211623 |
| Frozen, no refinement | 0.1% | 210 / 201621 |

- **Threshold:** above frozen and scrambled, above frozen on 10 of 10 animals (6 needed), and 41,677 ink predictions changed against frozen.
- **Merged roles:** higher on 9 of 10 animals and lower on dog. One run with one seed, so a gap this small is tentative.
- **What the splitting responded to:** 207,180 splits were added. Only 138 were reopened by an answer that turned out wrong. The rest separated contexts where the outcome was still ambiguous. This run does not isolate the value of the 138. An earlier version of this report credited "repeated contradictions" for the whole gain, which Astra corrected.
- **When it answered ink, it was right 83.8% of the time** (96,433 of 115,011). It found 47.9% of the hidden ink (96,433 of 201,511). It left 85,173 ink pixels unanswered and called 19,905 white.

## Limits of the comparisons

- **The counting control is weak.** It knows the animal and the piece but sees none of the surrounding drawing. The repaired learner does. Beating it does not show an advantage over counting that uses the same surroundings.
- **Frozen is nearly silent on ink.** Its first trees ask at most two questions, and it answers only on full agreement. It committed 110 ink pixels in total. The scrambled and no-role controls are more informative.
- **My prediction was wrong.** Before the run I expected a low ink score for every arm except counting, because answers need full agreement. Refinement reached agreement often enough to find nearly half the ink.

## By animal

| Animal | Repaired | No role questions | Scrambled | Most common | Frozen |
|---|---|---|---|---|---|
| bird | 57.8% | 56.9% | 12.5% | 0.0% | 0.1% |
| cat | 58.7% | 57.8% | 15.3% | 0.0% | 0.1% |
| dog | 57.0% | 57.2% | 14.5% | 3.7% | 0.1% |
| frog | 57.9% | 57.0% | 12.1% | 0.0% | 0.0% |
| horse | 62.0% | 61.5% | 14.8% | 2.5% | 0.0% |
| elephant | 60.4% | 59.7% | 14.5% | 2.7% | 0.4% |
| fish | 66.7% | 65.4% | 13.4% | 16.8% | 0.2% |
| giraffe | 60.9% | 60.3% | 10.0% | 0.0% | 0.1% |
| rabbit | 61.2% | 60.8% | 14.5% | 1.9% | 0.0% |
| butterfly | 66.6% | 65.6% | 13.7% | 21.0% | 0.1% |

## Pieces that contain ink

These are 53,773 of the 101,120 covered pieces.

| Model | Ink found | False ink | Ink called white | Ink unanswered |
|---|---|---|---|---|
| Repaired | 96,433 | 15,771 | 19,905 | 85,173 |
| No role questions | 94,134 | 14,591 | 18,466 | 88,911 |
| Scrambled | 16,088 | 12,945 | 49,697 | 135,726 |
| Most common | 5,714 | 3,453 | 195,797 | 0 |
| Frozen | 105 | 5 | 46 | 201,360 |

Total ink in these pieces is 201,511. On blank pieces the repaired learner added 2,807 more false ink pixels.

## Complete drawings

| Model | Attempts | Finished | Failed searches | Exact training copies | Mean best overlap with a training page |
|---|---|---|---|---|---|
| Repaired | 100 | 95 | 5 | 0 | 38.3% |
| No role questions | 100 | 95 | 5 | 0 | 40.0% |
| Frozen | 100 | 100 | 0 | 0 | 36.8% |

Failures were not redrawn. Overlap is ink shared at the same position over total ink, against that animal's training pages for this run only. It does not check shifted or partial copies, or the larger bank that shaped the pieces. Nobody has scored these drawings for recognition, so there is no quality claim.

## Role use

Role questions were used on 63,322 of 101,120 covered pieces, 103,179 times in total. No answer was withheld for an unknown role. The export has 705 joins, 109 with a single role, and 2,492 combinations never seen in training.

## Run

- Revision `4fc6d7957949a51e3c1a3792b1133ea7f55beae8`, run once with no retry. Python 3.12.3, NumPy 2.3.5, CPU only.
- 48 tests passed. The smoke run completed. Everything together took 1 minute 59 seconds, with a peak of 199 MiB in one process.
- Whole numbers only. No gradients or backpropagation.
- Up to 2,048 training and 128 development drawings per animal, first draft seed 153101. No reserved rows.

## Assumptions

- **Development evidence.** Settings for the pieces had already been compared on development drawings that include these.
- The 79 pieces learned from 70,000 drawings per animal, with names. Those include this run's training drawings.
- Most pieces have exactly 8 pixels because they were joined two at a time. The merge thresholds and the limit of 128 roles were supplied, as were the depth and search limits here.
- All ten animals shaped the pieces, so nothing here is about an unfamiliar animal.

Drawings, memories, exports and logs stay on the owner's machine. Aggregate counts are in [summary.json](summary.json).
