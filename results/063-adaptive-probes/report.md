# 063 · Choose the next probe for each pendulum

**Yes, but the benefit is small.** Choosing the second push based on the first got all five hidden properties right for 31.30% of pendulums. The other ways of picking it gave about 28%. Two chosen pushes could not fully replace four.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| Does choosing help after two pulses? | All five right, chosen over swapped choices | +3.27 ± 0.77 | Supported |
|  | All five right, chosen over fixed | +3.22 ± 0.88 | Supported |
|  | All five right, chosen over random | +2.78 ± 0.84 | Supported |
| Does it last after four? (reported) | All five right, chosen over swapped choices | +2.64 ± 0.95 | Supported |
|  | All five right, chosen over fixed | +4.05 ± 0.93 | Supported |
|  | All five right, chosen over random | +3.27 ± 0.76 | Supported |
| Does it help predict a new movement? (reported) | Two pulses, chosen over swapped choices | +2.73 ± 1.53 | Inconclusive |
|  | Two pulses, chosen over fixed | +4.54 ± 1.17 | Supported |
|  | Two pulses, chosen over random | +2.83 ± 1.58 | Inconclusive |
|  | Four pulses, chosen over swapped choices | +2.10 ± 0.88 | Supported |
|  | Four pulses, chosen over fixed | +1.12 ± 0.76 | Inconclusive |
|  | Four pulses, chosen over random | +1.95 ± 0.83 | Supported |
| Can two chosen pulses replace four fixed ones? (separate test) | All five right, no more than 5 points below | −0.44 ± 1.09, bound −2.63 | Met |
|  | New movement predicted, no more than 5 points below | −6.25 ± 1.29, bound −8.83 | **Not met** |

Differences are percentage points, ± one paired standard error over 16 blocks. Supported means better by more than two standard errors, adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Example model](model.json) · [Every outcome](evidence.json) · [Request](../../requests/063-adaptive-probes.md) · [Design](../../binary/CARRY-ACTIVE.md)

## What to notice

- **Fitting the choice to the pendulum is what helped.** Swapped choices uses exactly the same set of pushes, handed to the wrong pendulums. Chosen still did 3.27 points better.
- **The gain was clearest for shoulder friction and the upper rod.** Shoulder friction, the hardest property in 062, rose from 39.26% with fixed pushes to 42.72%.
- **For predicting movement after two pulses, the evidence is mixed.** Chosen beat fixed, but not clearly swapped or random.
- **Better readings matter far more than better choices.** Two fixed pushes with full readings got all five right in 43.99%, well above anything the yes/no readings reached with four.
- **Four chosen pushes were best among the yes/no methods**, at 35.79%.

## The test

This uses the setup from 062: five hidden properties, short pushes from rest, a library of 4,096 known pendulums and yes/no readings. There are 16 possible pushes, all equal in length and effort.

Everyone starts with the same first push. After seeing the response, the learner finds the 48 most similar library pendulums. It then picks the push that would best tell those apart.

| Method | How it picks the next push |
|---|---|
| Chosen | From this pendulum's responses so far |
| Swapped choices | Uses the pushes chosen for a different pendulum |
| Random | At random |
| Fixed | Always the same order |
| Fixed, full readings | The same order, keeping the full numbers |

In block zero the learner used 15 different second pushes across 128 pendulums. The swapped choices were checked there, and each was exactly the previous pendulum's full set.

## Scores

**After two pulses**

| | Chosen | Swapped choices | Random | Fixed | Fixed, full readings |
|---|---:|---:|---:|---:|---:|
| All five together | 31.30% | 28.03% | 28.52% | 28.08% | 43.99% |
| Upper rod length | 94.29% | 92.43% | 92.97% | 91.31% | 99.90% |
| Lower rod length | 88.82% | 87.94% | 87.74% | 88.48% | 99.17% |
| Tip weight | 87.99% | 86.91% | 86.91% | 88.04% | 98.19% |
| Shoulder friction | 42.72% | 39.50% | 39.94% | 39.26% | 45.07% |
| Elbow friction | 83.35% | 81.93% | 81.69% | 80.47% | 93.99% |
| Predicts a new movement | 55.66% | 52.93% | 52.83% | 51.12% | 96.09% |

**After four pulses**

| | Chosen | Swapped choices | Random | Fixed | Fixed, full readings |
|---|---:|---:|---:|---:|---:|
| All five together | 35.79% | 33.15% | 32.52% | 31.74% | 44.73% |
| Upper rod length | 96.39% | 95.75% | 95.17% | 95.51% | 99.95% |
| Lower rod length | 92.38% | 90.87% | 91.16% | 90.97% | 98.83% |
| Tip weight | 90.62% | 89.75% | 89.79% | 90.77% | 97.75% |
| Shoulder friction | 44.09% | 42.04% | 41.36% | 40.43% | 45.75% |
| Elbow friction | 84.18% | 83.15% | 83.11% | 81.88% | 91.46% |
| Predicts a new movement | 63.04% | 60.94% | 61.08% | 61.91% | 97.80% |


## All 62 paired comparisons

Percentage points, ± one standard error. ▼ marks a result significantly worse for the first-named method, ~ marks inconclusive.

**After two pulses**

| | Chosen − Swapped choices | Chosen − Random | Chosen − Fixed | Chosen − Fixed, full readings |
|---|---:|---:|---:|---:|
| All five together | +3.27 ± 0.77 | +2.78 ± 0.84 | +3.22 ± 0.88 | −12.70 ± 0.97 ▼ |
| Upper rod length | +1.86 ± 0.36 | +1.32 ± 0.45 | +2.98 ± 0.41 | −5.62 ± 0.49 ▼ |
| Lower rod length | +0.88 ± 0.58 ~ | +1.07 ± 0.61 ~ | +0.34 ± 0.68 ~ | −10.35 ± 0.61 ▼ |
| Tip weight | +1.07 ± 0.72 ~ | +1.07 ± 0.78 ~ | −0.05 ± 0.73 ~ | −10.21 ± 0.86 ▼ |
| Shoulder friction | +3.22 ± 0.67 | +2.78 ± 0.81 | +3.47 ± 1.04 | −2.34 ± 0.87 ▼ |
| Elbow friction | +1.42 ± 0.71 ~ | +1.66 ± 0.75 | +2.88 ± 0.82 | −10.64 ± 0.80 ▼ |
| Predicts a new movement | +2.73 ± 1.53 ~ | +2.83 ± 1.58 ~ | +4.54 ± 1.17 | −40.43 ± 1.10 ▼ |

**After four pulses**

| | Chosen − Swapped choices | Chosen − Random | Chosen − Fixed | Chosen − Fixed, full readings |
|---|---:|---:|---:|---:|
| All five together | +2.64 ± 0.95 | +3.27 ± 0.76 | +4.05 ± 0.93 | −8.94 ± 0.65 ▼ |
| Upper rod length | +0.63 ± 0.26 | +1.22 ± 0.35 | +0.88 ± 0.33 | −3.56 ± 0.42 ▼ |
| Lower rod length | +1.51 ± 0.44 | +1.22 ± 0.40 | +1.42 ± 0.42 | −6.45 ± 0.55 ▼ |
| Tip weight | +0.88 ± 0.49 ~ | +0.83 ± 0.63 ~ | −0.15 ± 0.50 ~ | −7.13 ± 0.65 ▼ |
| Shoulder friction | +2.05 ± 0.79 | +2.73 ± 0.85 | +3.66 ± 0.94 | −1.66 ± 0.88 ~ |
| Elbow friction | +1.03 ± 0.72 ~ | +1.07 ± 0.69 ~ | +2.29 ± 0.84 | −7.28 ± 0.87 ▼ |
| Predicts a new movement | +2.10 ± 0.88 | +1.95 ± 0.83 | +1.12 ± 0.76 ~ | −34.77 ± 0.80 ▼ |

**Two chosen pulses against four**

| | Two chosen − four fixed | Two chosen − four random | Two chosen − four chosen |
|---|---:|---:|---:|
| All five together | −0.44 ± 1.09 ~ | −1.22 ± 0.88 ~ | −4.49 ± 1.06 ▼ |
| Predicts a new movement | −6.25 ± 1.29 ▼ | −5.42 ± 1.48 ▼ | −7.37 ± 1.10 ▼ |

## Run

| | |
|---|---|
| Status | complete, 16 of 16 blocks, 2,048 new pendulums, 128 per block, 16 separate libraries of 4,096 |
| Reviewed code | `426e32bea3aed0a771d28b2e1f2274bd0b0b49c2` |
| Tests | All 17 passed, none skipped, including CUDA. Run once and shared by studies 061–063 at this revision |
| CPU and CUDA smoke comparison | 1,124,112 integer costs identical, reference digest matched |
| Checks after the run | Totals, rates and paired statistics recomputed for all 16 blocks |
| CPU replay | **Block zero only, as requested.** All 78 scores were identical and the saved model was reproduced exactly. Block 7 is left for the separate reviewer |
| Evidence check | The audit confirmed every outcome in all 16 blocks against the saved results, without new trials |
| Versions | python 3.12.3, numpy 2.3.5, torch 2.16.0+cu132, cuda 13.2, device NVIDIA GeForce RTX 4090 |
| Time | 50.5 s from the start of smoke, 48 s estimated for the full stage |
| Compute, all blocks | 44.31 s wall, 44.33 s CPU |
| Simulation, fitting and scoring, CPU | 15.15 s |
| Ranking candidates, CUDA, including transfers | 29.03 s |
| Parity fixture | 0.14 s |
| Peak memory | 72 MiB CUDA reserved, 952 MiB host |

The replay used the same machine and libraries.

## Limits

- Choosing was tested only with yes/no readings. This run does not show whether it would help with full readings.
- The rule for picking a push was supplied.
- The library's true properties were supplied, and the simulator's own equations make the movement prediction.
- Each push starts from a reset to rest, and new pendulums came from the same ranges as the library.
- The 5-point margin was chosen for this study.
- No correction was made for multiple comparisons.
