# 068 · Can one precise reading replace a short history?

**No. Finer levels only helped when the learner kept its history.** With just the newest reading, going from 8 levels to 32 made the forecast worse. Average error over steps 5–8 was 48.67 mrad for the new rules and 41.33 for the slightly smaller ones from 067. The planned replacement test failed. The new rules still beat both searches on average error.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| **Can it stand in for the bigger rules?** | Average error, steps 5–8, below 100 mrad | 48.67 mrad | Met |
|  | All four angles within 100 mrad at step 8, at least half of pendulums | 698 of 1,024 (68.16%) | Met |
|  | Average error, steps 5–8, against stays still | +136.35 ± 1.78 mrad | Supported |
|  | Average error, steps 5–8, against ignores the push | +60.56 ± 0.94 mrad | Supported |
|  | Exactly 1,536 bytes of rules, and an exact replay | 1,536 bytes, 128 of 128 paths | Met |
|  | Average error, steps 5–8, no more than 5 mrad worse than four, coarse | −7.34 ± 0.59 mrad, bound −8.51 | **Not met**, **adverse** |
|  | Average error, steps 5–8, no more than 5 mrad worse than four, fine | −9.81 ± 0.56 mrad, bound −10.93 | **Not met**, **adverse** |
| **Do finer levels and history help?** | Finer levels, with only the newest reading | −6.84 ± 0.40 mrad | **Adverse** |
|  | Finer levels, with four readings | +2.47 ± 0.48 mrad | Supported |
|  | History, with coarse levels | +0.50 ± 0.37 mrad | Inconclusive |
|  | History, with fine levels | +9.81 ± 0.56 mrad | Supported |
|  | Extra benefit of finer levels when history is kept | +9.31 ± 0.43 mrad | Supported |
| **Does it use the choice of push?** | Step 8 error, against the lowest possible for one shared answer (126.65 mrad) | +75.27 ± 1.24 mrad | Supported |
|  | Push effect, against ignores the push | +199.42 ± 2.09 mrad | Supported |
| **Is its push effect better on both joints?** | Shoulder, against search, same response for all | −3.08 ± 0.86 mrad | **Adverse**, **not met** |
|  | Elbow, against search, same response for all | +3.41 ± 0.89 mrad | Supported |
| Against search (reported) | Average error, steps 5–8, against search | +4.38 ± 0.58 mrad | Supported |
|  | Average error, steps 5–8, against search, same response for all | +3.13 ± 0.57 mrad | Supported |
| Does it learn faster than four, coarse? | Lower median time | 8.75 against 25.39 ms | Met |
| Is it faster to use than search? | Lower median time for 1 and 16 plans | 16 and 80 times faster | Met |

Errors are in milliradians (mrad); 100 mrad is about 5.7 degrees. Each gain is the other method's error minus this one's, ± one paired standard error over 16 blocks, so positive means the learner was better. Supported means better by more than two standard errors, adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Example model](model.json) · [Every prediction](evidence.json) · [Timing](cost.json) · [Request](../../requests/068-compact-rules.md) · [Design](../../binary/HORIZON.md)

## What to notice

- **Finer was worse with one reading and better with four.** With only the newest reading, finer levels added 6.84 mrad of error over steps 5–8. With four readings they removed 2.47.
- **The smallest rules did well.** Newest, coarse takes 384 bytes and had 41.83 mrad of error, about the same as four, coarse. It got 60.64% of whole paths right, against 51.37% for newest, fine.
- **The best was four, fine**, with 38.86 mrad and 67.38% of whole paths, at 6,096 bytes.
- **The trouble builds up.** At step 1, newest, fine was better than newest, coarse. By step 4 it was worse.
- **The push effect did not improve on both joints.** Against search with a shared response, the elbow was better and the shoulder worse. One shared answer for both plans could pass step 8 on at most 68 of 1,024 pendulums. Newest, fine passed 698.

## The test

This is the eight-step test from 067. The learner sees a new moving double pendulum, gets a plan of eight pushes, and then predicts every step from its own predictions. After four shared steps the plan splits into four left or four right pushes. All predictions are saved before the simulator plays out either one.

The rules are small tables. Each reading picks one entry from its own table, and the entries and a push correction add up to the next step. This study compares all four combinations of two choices: use only the newest reading or the last four, and sort each value into 8 levels or 32.

| Method | Readings used | Levels per reading | Size, bytes |
|---|---|---:|---:|
| **Newest, fine** | Newest only | 32 | 1,536 |
| Newest, coarse | Newest only | 8 | 384 |
| Four, coarse, the main rules from 067 | Last four | 8 | 1,488 |
| Four, fine | Last four | 32 | 6,096 |

It also compares two searches through 4,096 stored examples, the same rules ignoring the push, and staying still.

**Push effect** is the difference between the two endings at step 8.

## Scores

**Average error by step, in mrad.** Lower is better. Each step is 0.08 seconds.

|  | 1 | 2 | 4 | 8 |
|---|---:|---:|---:|---:|
| Newest, fine | 22.38 | 36.84 | 44.36 | 51.38 |
| Four, fine | 19.71 | 32.30 | 37.40 | 39.79 |
| Four, coarse | 20.80 | 35.94 | 39.63 | 41.89 |
| Newest, coarse | 23.41 | 35.77 | 41.98 | 42.01 |
| Search, same response for all | 24.65 | 40.24 | 48.65 | 54.35 |
| Search | 25.01 | 40.89 | 50.43 | 54.88 |
| Ignores the push | 47.61 | 64.06 | 69.47 | 128.97 |
| Stays still | 72.81 | 127.04 | 169.78 | 197.98 |

|  | Steps 5–8 | Push effect, both joints | Push effect, shoulder | Push effect, elbow |
|---|---:|---:|---:|---:|
| Newest, fine | 48.67 | 53.88 | 57.32 | 50.44 |
| Four, fine | 38.86 | 54.01 | 58.09 | 49.92 |
| Four, coarse | 41.33 | 55.17 | 58.48 | 51.86 |
| Newest, coarse | 41.83 | 54.61 | 56.73 | 52.49 |
| Search, same response for all | 51.79 | 54.04 | 54.24 | 53.85 |
| Search | 53.05 | 55.99 | 54.62 | 57.37 |
| Ignores the push | 109.23 | 253.30 | 228.29 | 278.31 |
| Stays still | 185.02 | 253.30 | 228.29 | 278.31 |

**Success rates.** A pendulum passes only if both joints are within 100 mrad under both plans.

| | Step 1 | Step 2 | Step 4 | Step 8 | Every step | Push effect |
|---|---:|---:|---:|---:|---:|---:|
| Newest, fine | 97.85% | 89.75% | 83.50% | 68.16% | 51.37% | 82.81% |
| Four, fine | 99.02% | 92.97% | 91.89% | 84.08% | 67.38% | 82.91% |
| Four, coarse | 97.56% | 90.23% | 90.14% | 79.39% | 57.62% | 80.47% |
| Newest, coarse | 96.78% | 90.33% | 86.52% | 82.32% | 60.64% | 78.91% |
| Search, same response for all | 96.00% | 86.04% | 81.64% | 68.07% | 45.21% | 80.86% |
| Search | 95.90% | 85.45% | 78.91% | 64.84% | 43.26% | 76.76% |
| Ignores the push | 85.64% | 62.01% | 57.42% | 0.78% | 0% | 0% |
| Stays still | 55.08% | 29.10% | 16.02% | 0% | 0% | 0% |

## Size and speed

Measured after the scored run on one CPU thread with separate practice data. Times are medians of 7. No work was shared between plans.

| | Stored arrays, bytes | Compact file, bytes | Learning, ms | 1 plan, ms | 16 plans, ms |
|---|---:|---:|---:|---:|---:|
| Newest, fine | 1,536 | 2,881 | 8.75 | 0.123 | 0.236 |
| Four, fine | 6,096 | 10,132 | 27.41 | 0.114 | 0.255 |
| Four, coarse | 1,488 | 2,595 | 25.39 | 0.112 | 0.214 |
| Newest, coarse | 384 | 814 | 7.25 | 0.107 | 0.143 |
| Search | 90,560 | 77,104 | 1.07 | 1.943 | 18.791 |

Newest, fine took 8.2 times longer to learn than search. By these medians it makes that back after 5 single predictions or 1 batch of 16. The four kinds of rules take similar time to use. These times are for this CPU and this code, and say nothing about energy or GPU speed.

## Paired error differences

The other method's error minus the error of newest, fine, in mrad, ± one standard error. ▼ marks a result significantly worse for newest, fine, ~ marks inconclusive.

| Newest, fine, against | Step 1 | Step 2 | Step 4 | Step 8 |
|---|---:|---:|---:|---:|
| Four, fine | −2.67 ± 0.44 ▼ | −4.54 ± 0.71 ▼ | −6.96 ± 0.86 ▼ | −11.60 ± 0.66 ▼ |
| Four, coarse | −1.59 ± 0.53 ▼ | −0.90 ± 0.79 ~ | −4.73 ± 0.55 ▼ | −9.50 ± 0.70 ▼ |
| Newest, coarse | +1.03 ± 0.51 | −1.07 ± 0.58 ~ | −2.38 ± 0.52 ▼ | −9.37 ± 0.49 ▼ |
| Search, same response for all | +2.26 ± 0.42 | +3.40 ± 0.65 | +4.29 ± 0.94 | +2.97 ± 0.80 |
| Search | +2.63 ± 0.43 | +4.05 ± 0.65 | +6.07 ± 0.96 | +3.50 ± 0.86 |
| Ignores the push | +25.23 ± 0.47 | +27.22 ± 1.17 | +25.11 ± 1.33 | +77.58 ± 1.21 |
| Stays still | +50.43 ± 1.10 | +90.20 ± 2.00 | +125.42 ± 2.67 | +146.60 ± 1.93 |

| Newest, fine, against | Steps 5–8 | Push effect, both joints | Push effect, shoulder | Push effect, elbow |
|---|---:|---:|---:|---:|
| Four, fine | −9.81 ± 0.56 ▼ | +0.13 ± 0.36 ~ | +0.78 ± 0.45 ~ | −0.52 ± 0.47 ~ |
| Four, coarse | −7.34 ± 0.59 ▼ | +1.29 ± 0.54 | +1.16 ± 0.51 | +1.42 ± 0.87 ~ |
| Newest, coarse | −6.84 ± 0.40 ▼ | +0.73 ± 0.95 ~ | −0.59 ± 0.69 ~ | +2.05 ± 1.57 ~ |
| Search, same response for all | +3.13 ± 0.57 | +0.16 ± 0.63 ~ | −3.08 ± 0.86 ▼ | +3.41 ± 0.89 |
| Search | +4.38 ± 0.58 | +2.12 ± 1.52 ~ | −2.70 ± 1.99 ~ | +6.93 ± 1.30 |
| Ignores the push | +60.56 ± 0.94 | +199.42 ± 2.09 | +170.97 ± 2.53 | +227.87 ± 1.78 |
| Stays still | +136.35 ± 1.78 | +199.42 ± 2.09 | +170.97 ± 2.53 | +227.87 ± 1.78 |

## All 42 paired success rates

Percentage points, ± one standard error. ▼ marks a result significantly worse for the first-named method, ~ marks inconclusive.

| | Step 1 | Step 2 | Step 4 | Step 8 | Every step | Push effect |
|---|---:|---:|---:|---:|---:|---:|
| Newest, fine − Four, coarse | +0.29 ± 0.43 ~ | −0.49 ± 1.03 ~ | −6.64 ± 0.93 ▼ | −11.23 ± 1.40 ▼ | −6.25 ± 1.52 ▼ | +2.34 ± 1.17 |
| Newest, fine − Newest, coarse | +1.07 ± 0.65 ~ | −0.59 ± 0.74 ~ | −3.03 ± 0.72 ▼ | −14.16 ± 1.49 ▼ | −9.28 ± 1.26 ▼ | +3.91 ± 1.15 |
| Newest, fine − Four, fine | −1.17 ± 0.44 ▼ | −3.22 ± 1.01 ▼ | −8.40 ± 1.05 ▼ | −15.92 ± 1.58 ▼ | −16.02 ± 2.12 ▼ | −0.10 ± 0.61 ~ |
| Newest, fine − Search, same response for all | +1.86 ± 0.54 | +3.71 ± 0.90 | +1.86 ± 0.92 | +0.10 ± 1.57 ~ | +6.15 ± 1.58 | +1.95 ± 1.23 ~ |
| Newest, fine − Ignores the push | +12.21 ± 0.97 | +27.73 ± 1.63 | +26.07 ± 2.01 | +67.38 ± 1.32 | +51.37 ± 1.27 | +82.81 ± 1.18 |
| Newest, fine − Stays still | +42.77 ± 1.90 | +60.64 ± 2.14 | +67.48 ± 1.26 | +68.16 ± 1.34 | +51.37 ± 1.27 | +82.81 ± 1.18 |
| Newest, fine − Search | +1.95 ± 0.42 | +4.30 ± 0.69 | +4.59 ± 1.34 | +3.32 ± 1.79 ~ | +8.11 ± 1.47 | +6.05 ± 1.70 |

## Run

| | |
|---|---|
| Status | complete, 16 of 16 blocks, 1,024 new pendulums and 2,048 paths, 64 pendulums per block, 16 separate training sets of 4,096 |
| Reviewed code | `f5e62e558cc3d578c3ff6ad92db5ac381eebcd43` |
| Tests | All 20 passed, none skipped, including CUDA. Run separately before each of 068 and 069 |
| CPU and CUDA smoke comparison | 894,736 integer costs identical, reference digest matched |
| Checks after the run | Totals, rates and paired statistics recomputed for all 16 blocks |
| CPU replay | **Block zero only, as requested.** All 48 scores were identical and the saved model was reproduced exactly. Block 12 is left for the separate reviewer |
| Evidence check | The audit recomputed every score and every error table and planned comparison from the raw predictions in all 16 blocks, without new trials |
| Exported rules | A separate program using only standard Python rebuilt all 128 paths in block zero from 1,536 bytes of rules, speeds included. Every value matched |
| Versions | python 3.12.3, numpy 2.3.5, torch 2.16.0+cu132, cuda 13.2, device NVIDIA GeForce RTX 4090 |
| Time | 7.9 s from the start of smoke, 13 s estimated for the full stage |
| Compute, all blocks | 4.15 s wall, 4.14 s CPU |
| Simulation, fitting, rules and scoring, CPU | 3.72 s |
| Memory searches for comparison, CUDA, including transfers | 0.30 s |
| Parity fixture | 0.14 s |
| Peak memory | 60 MiB CUDA reserved, 794 MiB host |

The replay used the same machine and libraries.

## Limits

- **Eight steps is 0.64 seconds.** Study 069 tests longer.
- The last four pushes were always all left or all right.
- This run shows that finer levels hurt with one reading. It does not show why.
- The learner only predicts. It did not choose any pushes or control a pendulum.
- There were only two pushes, of one strength.
- New pendulums came from the same ranges as the training set, so nothing outside its experience was tested.
- Only angles are scored. The predicted speeds feed the next step but are not scored.
- Learning and running the rules uses only whole numbers. The simulator, sensor conversion and analysis use ordinary decimals.
- The 100 mrad, 50% and 5 mrad limits were chosen for these studies.
- No correction was made for multiple comparisons.
