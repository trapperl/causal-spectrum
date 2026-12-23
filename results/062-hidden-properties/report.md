# 062 · Identify five hidden properties from short pulses

**Yes, every planned check passed, but the yes/no readings threw away a lot.** After four short pushes, the learner got all five hidden properties right for 32.52% of new pendulums. It predicted a new movement for 62.06%. Using full readings instead gave 44.29% and 98.10%.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| Can it identify the pendulum? | All five right, at least 25% | 666 of 2,048 (32.52%) | Met |
|  | All five right, yes/no readings over shuffled | +32.32 ± 1.06 | Supported |
|  | All five right, yes/no readings over middle guess | +32.13 ± 1.10 | Supported |
| Can it predict a new movement? | At least 50% | 1,271 of 2,048 (62.06%) | Met |
|  | New movement predicted, yes/no readings over shuffled | +61.52 ± 1.15 | Supported |
|  | New movement predicted, yes/no readings over middle guess | +61.82 ± 1.11 | Supported |
| What do yes/no readings cost? (reported) | All five right, yes/no over full readings | −11.77 ± 1.16 | **Adverse** |
|  | New movement predicted, yes/no over full readings | −36.04 ± 1.01 | **Adverse** |
| Do more pulses help? (reported) | All five right, four over one | +9.81 ± 1.00 | Supported |
|  | New movement predicted, four over one | +26.61 ± 1.12 | Supported |

Differences are percentage points, ± one paired standard error over 16 blocks. Supported means better by more than two standard errors, adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Example model](model.json) · [Every outcome](evidence.json) · [Request](../../requests/062-hidden-properties.md) · [Design](../../binary/CARRY-HIDDEN.md)

## What to notice

- **Shoulder friction was the sticking point.** Yes/no readings got it right in 41.46% and full readings in 45.65%, where a guess in the middle gets 29.88%. The other four were right in 83.20% to 95.46% with yes/no readings.
- **Lengths and weight were easy.** Yes/no readings got each right in at least 90.04% of pendulums.
- **Predicting is easier than identifying.** Full readings predicted the new movement in 98.10% of cases but got all five properties right in only 44.29%. Different pendulums can move almost alike.
- **Extra pulses helped the yes/no readings.** With full readings, all five were right about as often after one pulse, 44.43%, as after four, 44.29%.

## The test

Each new pendulum hides five things: two rod lengths, tip weight and friction at both joints. It gets four short pushes of the motor, 0.96 seconds each, starting from rest every time.

The learner has a library of 4,096 other pendulums whose properties it knows, with their responses to the same pushes. It finds the 16 most similar and averages their properties. An answer is right if it is within 15% of the full range for that property.

**Yes/no readings** keep only whether each reading is above the middle value for the library. **Full readings** keep the number. **Shuffled** mixes up which properties belong to which library pendulum. **Middle guess** always answers with the middle of each range.

As a second test, the estimated properties go into the simulator to predict a fifth movement, which must be within 10% for both joint speeds.

## Scores

**After four pulses**

| | Yes/no readings | Full readings | Shuffled | Middle guess |
|---|---:|---:|---:|---:|
| All five together | 32.52% | 44.29% | 0.20% | 0.39% |
| Upper rod length | 95.46% | 100% | 31.84% | 30.27% |
| Lower rod length | 91.26% | 98.97% | 30.71% | 30.57% |
| Tip weight | 90.04% | 97.71% | 29.69% | 30.86% |
| Shoulder friction | 41.46% | 45.65% | 29.83% | 29.88% |
| Elbow friction | 83.20% | 91.41% | 29.05% | 28.86% |
| Predicts a new movement | 62.06% | 98.10% | 0.54% | 0.24% |

**After one pulse**

| | Yes/no readings | Full readings | Shuffled | Middle guess |
|---|---:|---:|---:|---:|
| All five together | 22.71% | 44.43% | 0.24% | 0.39% |
| Upper rod length | 86.23% | 99.95% | 30.96% | 30.27% |
| Lower rod length | 83.69% | 99.12% | 30.32% | 30.57% |
| Tip weight | 81.05% | 97.31% | 28.22% | 30.86% |
| Shoulder friction | 39.31% | 45.56% | 29.98% | 29.88% |
| Elbow friction | 77.44% | 94.78% | 28.71% | 28.86% |
| Predicts a new movement | 35.45% | 94.82% | 0.68% | 0.24% |


## Separate timing check

This ran once after the scored study, on a separate practice library. It is not part of the results above. All matching costs from the four exact methods were identical, so they give the same answers. The straight-line formula is a different and simpler method.

| | One pendulum, ms | 128 pendulums, ms | All five right, of 128 | New movement predicted, of 128 |
|---|---:|---:|---:|---:|
| Current method | 2.236 | 324.708 | 45 | 86 |
| Matrix multiplication | 0.307 | 14.371 | 45 | 86 |
| Packed bits, CPU | 0.198 | 14.975 | 45 | 86 |
| Packed bits, GPU | 0.501 | 14.319 | 45 | 86 |
| Straight-line formula, different answers | 0.186 | 0.642 | 37 | 60 |

Times are medians of 7 on the RTX 4090 and one CPU thread, with yes/no readings from four pulses. They include moving data to and from the GPU, and leave out preparing the library. On the single-pendulum test, the four exact methods got both answers right. The straight-line formula got the five properties right and missed the movement. One small batch is too little to compare accuracy.

For 128 pendulums, the three faster exact methods took about 14 to 15 ms, against 325 ms for the current one. Peak memory was 102 MiB on the GPU and 999 MiB on the host.

## All 44 paired comparisons

Percentage points, ± one standard error. ▼ marks a result significantly worse for the first-named method, ~ marks inconclusive.

**After four pulses**

| | Yes/no readings − Full readings | Yes/no readings − Shuffled | Yes/no readings − Middle guess |
|---|---:|---:|---:|
| All five together | −11.77 ± 1.16 ▼ | +32.32 ± 1.06 | +32.13 ± 1.10 |
| Upper rod length | −4.54 ± 0.50 ▼ | +63.62 ± 1.00 | +65.19 ± 1.18 |
| Lower rod length | −7.71 ± 0.54 ▼ | +60.55 ± 1.18 | +60.69 ± 1.10 |
| Tip weight | −7.67 ± 0.70 ▼ | +60.35 ± 1.10 | +59.18 ± 1.04 |
| Shoulder friction | −4.20 ± 1.18 ▼ | +11.62 ± 1.30 | +11.57 ± 1.11 |
| Elbow friction | −8.20 ± 0.98 ▼ | +54.15 ± 1.24 | +54.35 ± 1.22 |
| Predicts a new movement | −36.04 ± 1.01 ▼ | +61.52 ± 1.15 | +61.82 ± 1.11 |

**After one pulse**

| | Yes/no readings − Full readings | Yes/no readings − Shuffled | Yes/no readings − Middle guess |
|---|---:|---:|---:|
| All five together | −21.73 ± 1.20 ▼ | +22.46 ± 0.78 | +22.31 ± 0.81 |
| Upper rod length | −13.72 ± 0.65 ▼ | +55.27 ± 1.19 | +55.96 ± 1.08 |
| Lower rod length | −15.43 ± 0.90 ▼ | +53.37 ± 1.01 | +53.12 ± 1.05 |
| Tip weight | −16.26 ± 0.80 ▼ | +52.83 ± 1.25 | +50.20 ± 1.46 |
| Shoulder friction | −6.25 ± 1.17 ▼ | +9.33 ± 1.16 | +9.42 ± 1.22 |
| Elbow friction | −17.33 ± 0.85 ▼ | +48.73 ± 0.93 | +48.58 ± 1.08 |
| Predicts a new movement | −59.38 ± 1.42 ▼ | +34.77 ± 1.20 | +35.21 ± 1.13 |

**Four pulses against one, yes/no readings**

| | Four pulses − one pulse |
|---|---:|
| All five together | +9.81 ± 1.00 |
| Predicts a new movement | +26.61 ± 1.12 |

## Run

| | |
|---|---|
| Status | complete, 16 of 16 blocks, 2,048 new pendulums, 128 per block, 16 separate libraries of 4,096 |
| Reviewed code | `426e32bea3aed0a771d28b2e1f2274bd0b0b49c2` |
| Tests | All 17 passed, none skipped, including CUDA. Run once and shared by studies 061–063 at this revision |
| CPU and CUDA smoke comparison | 534,288 integer costs identical, reference digest matched |
| Checks after the run | Totals, rates and paired statistics recomputed for all 16 blocks |
| CPU replay | **Block zero only, as requested.** All 60 scores were identical and the saved model was reproduced exactly. Block 15 is left for the separate reviewer |
| Evidence check | The audit confirmed every outcome in all 16 blocks against the saved results, without new trials |
| Versions | python 3.12.3, numpy 2.3.5, torch 2.16.0+cu132, cuda 13.2, device NVIDIA GeForce RTX 4090 |
| Time | 27.3 s from the start of smoke, 29 s estimated for the full stage |
| Compute, all blocks | 22.32 s wall, 22.32 s CPU |
| Simulation, fitting and scoring, CPU | 8.72 s |
| Ranking candidates, CUDA, including transfers | 13.46 s |
| Parity fixture | 0.14 s |
| Peak memory | 72 MiB CUDA reserved, 940 MiB host |

The replay used the same machine and libraries.

## Limits

- The library's true properties were supplied. This is matching against known examples, not discovering what the properties are.
- **The simulator's own equations make the movement prediction.** That test shows the estimates are useful, not that the learner knows the physics.
- Each push starts from a reset to rest.
- New pendulums came from the same ranges as the library, so nothing outside its experience was tested.
- No correction was made for multiple comparisons.
