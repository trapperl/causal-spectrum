# 067 · Replace 4,096 examples with a small set of rules

**Yes, and the rules were more accurate too.** Sixteen small tables and a push correction, 1,488 bytes in all, replaced a search through 4,096 stored examples. Average error over steps 5–8 was 41.51 mrad, about 2.4 degrees, against 51.97 for the search. Every planned check passed.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| **Can the rules replace the search?** | Average error, steps 5–8, below 100 mrad | 41.51 mrad | Met |
|  | All four angles within 100 mrad at step 8, at least half of pendulums | 807 of 1,024 (78.81%) | Met |
|  | Average error, steps 5–8, against stays still | +138.66 ± 2.00 mrad | Supported |
|  | Average error, steps 5–8, against ignores the push | +63.59 ± 0.76 mrad | Supported |
|  | Average error, steps 5–8, against shuffled | +134.25 ± 2.66 mrad | Supported |
|  | Average error, steps 5–8, no more than 5 mrad worse than search | +10.46 ± 0.64 mrad, bound +9.18 | Met, and supported as a gain |
|  | Average error, steps 5–8, no more than 5 mrad worse than search, same response for all | +9.27 ± 0.59 mrad, bound +8.09 | Met, and supported as a gain |
| | Rules fit in 2,048 bytes | 1,488 bytes | Met |
| | Exported rules reproduce the predictions exactly | 128 of 128 paths | Met |
| **Do they use the choice of push?** | Step 8 error, against the lowest possible for one shared answer (124.46 mrad) | +81.76 ± 1.04 mrad | Supported |
|  | Effect of the last pushes, against ignores the push | +194.11 ± 2.14 mrad | Supported |
| Push effect against the searches (reported) | Effect of the last pushes, against search | −1.99 ± 1.12 mrad | Inconclusive |
|  | Effect of the last pushes, against search, same response for all | −2.32 ± 0.80 mrad | **Adverse** |
| Do older readings help? (reported) | Average error, steps 5–8, against latest reading only | −0.42 ± 0.39 mrad | Inconclusive |
| Are finer rules better? (reported) | Average error, steps 5–8, against finer rules | −3.50 ± 0.48 mrad | **Adverse** |
| Are the rules faster on this CPU? | Median time lower for both 1 and 16 plans | 15 and 94 times faster | Met |

Errors are in milliradians (mrad); 100 mrad is about 5.7 degrees. Each gain is the other method's error minus this one's, ± one paired standard error over 16 blocks, so positive means the learner was better. Supported means better by more than two standard errors, adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Example model](model.json) · [Every prediction](evidence.json) · [Timing](cost.json) · [Request](../../requests/067-integer-rules.md) · [Design](../../binary/RULES.md)

## What to notice

- **More pendulums ended up right.** At step 8 the rules had all angles within 100 mrad for 78.81% of pendulums, against 68.26% for the search. At every step it was 56.54% against 47.56%. Of the 807 that passed step 8, 228 had missed at least one earlier step.
- **They are 61 times smaller** than the search memory in stored arrays, and 15 to 94 times faster to use on this CPU. Learning them took 24 times longer, about 25 ms.
- **Finer rules did better still.** With 32 levels per reading instead of 8, error over steps 5–8 fell to 38.01 mrad and 68.16% of whole paths passed.
- **Older readings did not show a clear benefit.** Using only the latest reading was about as good over steps 5–8. It was better at step 8 and on whole paths, and worse at steps 1 and 4.
- **The push effect is still the weak spot.** On the difference between the two endings, the search with a shared response was better by 2.32 mrad. The difference from the ordinary search was inconclusive.

## The test

This is the test from 066 with a different learner. It sees four quick readings of a new moving double pendulum and a plan of eight pushes, each 0.08 seconds. It gets no more readings and feeds its own predictions back in. After four shared steps the plan splits into four left or four right pushes. All predictions are saved before the simulator plays out either one.

**How the rules work.** There are 16 numbers in the history. Each one has its own table with eight entries, chosen by how large the number is. Every entry says how much to change the angles and speeds. Add up the 16 entries and the correction for the push, and that is the next step. The training examples can then be thrown away.

**Effect of the last pushes** is the difference between the right and left endings at step 8.

| Method | What changes |
|---|---|
| Rules | 16 tables, 8 entries each |
| Finer rules | 32 entries in each table |
| Latest reading only | 4 tables, using only the newest reading |
| Search | The method from 066. Finds the 15 most similar of 4,096 examples at every step |
| Search, same response for all | The same search, with one average push effect for every pendulum |
| Ignores the push | The rules with the same middle correction for both pushes |
| Shuffled | Rules learned from mixed-up outcomes |
| Stays still | Keeps the last angles |

## Scores

**Average error by step, in mrad.** Lower is better. Each step is 0.08 seconds.

|  | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Rules | 21.07 | 35.32 | 39.72 | 38.39 | 39.80 | 41.25 | 42.31 | 42.69 |
| Finer rules | 19.60 | 30.46 | 35.33 | 35.22 | 36.24 | 37.56 | 39.05 | 39.20 |
| Latest reading only | 23.56 | 34.72 | 39.62 | 40.26 | 40.50 | 41.33 | 41.49 | 41.05 |
| Search, same response for all | 24.29 | 37.68 | 45.14 | 47.51 | 48.33 | 50.30 | 51.73 | 52.77 |
| Search | 24.63 | 38.24 | 46.11 | 48.61 | 49.85 | 51.94 | 52.59 | 53.51 |
| Ignores the push | 47.25 | 61.51 | 64.85 | 63.58 | 71.04 | 101.64 | 122.24 | 125.51 |
| Shuffled | 61.15 | 111.62 | 147.61 | 161.87 | 166.90 | 170.10 | 176.16 | 189.91 |
| Stays still | 70.42 | 121.81 | 153.47 | 165.16 | 167.44 | 176.06 | 186.19 | 191.01 |

|  | Steps 5–8 | Effect of the last pushes |
|---|---:|---:|
| Rules | 41.51 | 54.81 |
| Finer rules | 38.01 | 53.64 |
| Latest reading only | 41.09 | 55.07 |
| Search, same response for all | 50.78 | 52.49 |
| Search | 51.97 | 52.82 |
| Ignores the push | 105.11 | 248.92 |
| Shuffled | 175.77 | 142.53 |
| Stays still | 180.18 | 248.92 |

**Success rates.** A pendulum passes only if both joints are within 100 mrad under both plans.

| | Step 1 | Step 2 | Step 4 | Step 8 | Every step | Effect of the last pushes |
|---|---:|---:|---:|---:|---:|---:|
| Rules | 98.44% | 90.33% | 88.96% | 78.81% | 56.54% | 79.69% |
| Finer rules | 98.83% | 93.85% | 92.29% | 85.94% | 68.16% | 83.11% |
| Latest reading only | 96.88% | 91.99% | 88.09% | 84.77% | 62.01% | 79.10% |
| Search, same response for all | 97.07% | 88.77% | 82.42% | 69.24% | 50.20% | 83.50% |
| Search | 96.58% | 87.99% | 81.84% | 68.26% | 47.56% | 79.39% |
| Ignores the push | 85.64% | 63.77% | 63.67% | 0.78% | 0.10% | 0% |
| Shuffled | 64.94% | 33.11% | 15.53% | 0.10% | 0% | 1.27% |
| Stays still | 57.81% | 29.49% | 14.65% | 0.20% | 0% | 0% |

## Size and speed

Measured once after the scored run, on one CPU thread, with separate practice data. Neither method shared work between plans.

| | Rules | Search |
|---|---:|---:|
| Stored arrays, bytes | 1,488 | 90,560 |
| Compact file, bytes | 2,608 | 77,103 |
| Learning, ms, one trial | 24.68 | 1.03 |
| Predicting eight steps for 1 plan, ms, median of 7 | 0.120 | 1.833 |
| Predicting eight steps for 16 plans, ms, median of 7 | 0.193 | 18.090 |

The rules took longer to learn and much less time to use. These times are for this CPU and this code. They say nothing about energy or GPU speed.

## Paired error differences

The other method's error minus the rules' error, in mrad, ± one standard error. ▼ marks a result significantly worse for the rules, ~ marks inconclusive.

| Rules against | Step 1 | Step 2 | Step 3 | Step 4 |
|---|---:|---:|---:|---:|
| Finer rules | −1.47 ± 0.40 ▼ | −4.86 ± 0.42 ▼ | −4.39 ± 0.57 ▼ | −3.17 ± 0.42 ▼ |
| Latest reading only | +2.49 ± 0.25 | −0.60 ± 0.58 ~ | −0.10 ± 0.69 ~ | +1.87 ± 0.53 |
| Search, same response for all | +3.22 ± 0.44 | +2.37 ± 0.75 | +5.42 ± 0.96 | +9.12 ± 0.78 |
| Search | +3.57 ± 0.39 | +2.92 ± 0.71 | +6.40 ± 1.08 | +10.22 ± 0.65 |
| Ignores the push | +26.18 ± 0.74 | +26.19 ± 1.89 | +25.13 ± 1.44 | +25.19 ± 1.19 |
| Shuffled | +40.08 ± 1.50 | +76.30 ± 2.43 | +107.89 ± 3.08 | +123.48 ± 2.44 |
| Stays still | +49.35 ± 1.77 | +86.50 ± 2.64 | +113.75 ± 3.14 | +126.77 ± 2.37 |

| Rules against | Step 5 | Step 6 | Step 7 | Step 8 |
|---|---:|---:|---:|---:|
| Finer rules | −3.56 ± 0.56 ▼ | −3.69 ± 0.63 ▼ | −3.26 ± 0.65 ▼ | −3.50 ± 0.57 ▼ |
| Latest reading only | +0.70 ± 0.48 ~ | +0.08 ± 0.53 ~ | −0.82 ± 0.67 ~ | −1.65 ± 0.45 ▼ |
| Search, same response for all | +8.53 ± 0.67 | +9.05 ± 0.70 | +9.42 ± 0.90 | +10.07 ± 0.97 |
| Search | +10.05 ± 0.69 | +10.69 ± 0.72 | +10.28 ± 0.87 | +10.81 ± 0.97 |
| Ignores the push | +31.24 ± 0.86 | +60.39 ± 0.80 | +79.93 ± 0.80 | +82.81 ± 0.99 |
| Shuffled | +127.09 ± 2.61 | +128.85 ± 2.68 | +133.85 ± 3.04 | +147.21 ± 2.85 |
| Stays still | +127.63 ± 1.96 | +134.81 ± 1.97 | +143.88 ± 2.25 | +148.32 ± 2.46 |

| Rules against | Steps 5–8 | Effect of the last pushes |
|---|---:|---:|
| Finer rules | −3.50 ± 0.48 ▼ | −1.17 ± 0.63 ~ |
| Latest reading only | −0.42 ± 0.39 ~ | +0.27 ± 0.59 ~ |
| Search, same response for all | +9.27 ± 0.59 | −2.32 ± 0.80 ▼ |
| Search | +10.46 ± 0.64 | −1.99 ± 1.12 ~ |
| Ignores the push | +63.59 ± 0.76 | +194.11 ± 2.14 |
| Shuffled | +134.25 ± 2.66 | +87.72 ± 2.30 |
| Stays still | +138.66 ± 2.00 | +194.11 ± 2.14 |

## All 42 paired success rates

Percentage points, ± one standard error. ▼ marks a result significantly worse for the first-named method, ~ marks inconclusive.

| | Step 1 | Step 2 | Step 4 | Step 8 | Every step | Effect of the last pushes |
|---|---:|---:|---:|---:|---:|---:|
| Rules − Latest reading only | +1.56 ± 0.45 | −1.66 ± 1.21 ~ | +0.88 ± 0.90 ~ | −5.96 ± 1.42 ▼ | −5.47 ± 1.53 ▼ | +0.59 ± 1.31 ~ |
| Rules − Finer rules | −0.39 ± 0.36 ~ | −3.52 ± 0.77 ▼ | −3.32 ± 0.73 ▼ | −7.13 ± 0.83 ▼ | −11.62 ± 1.40 ▼ | −3.42 ± 1.13 ▼ |
| Rules − Search | +1.86 ± 0.61 | +2.34 ± 1.05 | +7.13 ± 1.39 | +10.55 ± 1.24 | +8.98 ± 1.95 | +0.29 ± 1.82 ~ |
| Rules − Search, same response for all | +1.37 ± 0.60 | +1.56 ± 1.06 ~ | +6.54 ± 1.30 | +9.57 ± 1.42 | +6.35 ± 2.26 | −3.81 ± 1.30 ▼ |
| Rules − Ignores the push | +12.79 ± 1.10 | +26.56 ± 2.06 | +25.29 ± 1.07 | +78.03 ± 1.30 | +56.45 ± 1.63 | +79.69 ± 1.37 |
| Rules − Shuffled | +33.50 ± 1.77 | +57.23 ± 1.53 | +73.44 ± 1.54 | +78.71 ± 1.25 | +56.54 ± 1.65 | +78.42 ± 1.45 |
| Rules − Stays still | +40.62 ± 2.12 | +60.84 ± 1.47 | +74.32 ± 1.92 | +78.61 ± 1.27 | +56.54 ± 1.65 | +79.69 ± 1.37 |

## Run

| | |
|---|---|
| Status | complete, 16 of 16 blocks, 1,024 new pendulums and 2,048 paths, 64 pendulums per block, 16 separate training sets of 4,096 |
| Reviewed code | `4abafaea1da1bd07a7b2b912a9fb3e5402f0c5ca` |
| Tests | All 16 passed, none skipped, including CUDA |
| CPU and CUDA smoke comparison | 894,736 integer costs identical, reference digest matched |
| Checks after the run | Totals, rates and paired statistics recomputed for all 16 blocks |
| CPU replay | **Block zero only, as requested.** All 48 scores were identical and the saved model was reproduced exactly. Block 5 is left for the separate reviewer |
| Evidence check | The audit recomputed every score and every error table from the raw predictions in all 16 blocks, without new trials |
| Exported rules | Restored from the published file without the training data. They reproduced all 128 paths in block zero exactly, speeds included |
| Versions | python 3.12.3, numpy 2.3.5, torch 2.16.0+cu132, cuda 13.2, device NVIDIA GeForce RTX 4090 |
| Time | 8.0 s from the start of smoke, 14 s estimated for the full stage |
| Compute, all blocks | 4.30 s wall, 4.29 s CPU |
| Simulation, fitting, rules and scoring, CPU | 3.91 s |
| Memory searches for the two comparison methods, CUDA, including transfers | 0.26 s |
| Parity fixture | 0.13 s |
| Peak memory | 68 MiB CUDA reserved, 795 MiB host |

The replay used the same machine and libraries.

## Limits

- **Eight steps is 0.64 seconds.** The run does not show that errors stay small for longer.
- The learner only predicts. It did not choose any pushes or control a pendulum.
- There were only two pushes, of one strength, and the last four were always all left or all right.
- New pendulums came from the same ranges as the training set, so nothing outside its experience was tested.
- Each reading adds its own correction separately. The rules cannot capture effects that depend on two readings together, except through repeated steps.
- Only angles are scored. The predicted speeds feed the next step but are not scored.
- Learning and running the rules uses only whole numbers. The simulator, sensor conversion and analysis use ordinary decimals.
- The 100 mrad, 5 mrad and 2,048 byte limits were chosen for this study.
- No correction was made for multiple comparisons.
