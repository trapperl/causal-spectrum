# 066 · Predict eight steps ahead on its own

**Yes, it can keep going on its own.** After four readings the learner got no more, and fed its own predictions back in for eight steps. Average error over the last four steps was 53.32 mrad, about 3 degrees, when it had nothing but its own predictions to work from. One planned check failed again: it did no better than assuming every pendulum responds to the motor alike.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| **Can it keep going on its own predictions?** | Average error, steps 5–8, below 100 mrad | 53.32 mrad | Met |
|  | All four angles within 100 mrad at step 8, at least half of pendulums | 677 of 1,024 (66.11%) | Met |
|  | Average error, steps 5–8, against first guess repeated | +233.89 ± 3.89 mrad | Supported |
|  | Average error, steps 5–8, against stays still | +127.78 ± 2.36 mrad | Supported |
|  | Average error, steps 5–8, against keeps going | +654.93 ± 13.79 mrad | Supported |
|  | Average error, steps 5–8, against ignores the push | +59.75 ± 0.80 mrad | Supported |
| **Does it use the choice of push?** | Step 8 error, against the lowest possible for one shared answer (125.09 mrad) | +69.93 ± 1.48 mrad | Supported |
|  | Effect of the last pushes, against first guess repeated | +79.92 ± 2.07 mrad | Supported |
|  | Effect of the last pushes, against ignores the push | +195.72 ± 1.51 mrad | Supported |
| **Does it beat one shared motor response?** | Average error, steps 5–8, against same response for all | −1.65 ± 0.29 mrad | **Adverse**, **not met** |
|  | Effect of the last pushes, against same response for all | −0.79 ± 1.21 mrad | Inconclusive, **not met** |
| What does going without readings cost? (reported) | Average error, steps 5–8, against gets new readings | −33.07 ± 1.11 mrad | **Adverse** |
| Is it close to full numbers? | Average error, steps 5–8, no more than 5 mrad worse | −0.86 ± 0.53 mrad, bound −1.91 | Met, difference inconclusive |

Errors are in milliradians (mrad); 100 mrad is about 5.7 degrees. Each gain is the other method's error minus this one's, ± one paired standard error over 16 blocks, so positive means the learner was better. Supported means better by more than two standard errors, adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Example model](model.json) · [Every prediction](evidence.json) · [Request](../../requests/066-integer-rollout.md) · [Design](../../binary/ROLLOUT.md)

## What to notice

- **Errors grew quickly at first, then slowly.** Average error went from 25.62 mrad at step 1 to 49.80 at step 4 and 55.17 at step 8.
- **It is less reliable over a whole path.** All angles were within 100 mrad at step 8 for 66.11% of pendulums, but at every step for only 44.63%. Of the 677 that passed step 8, 220 had missed at least one earlier step.
- **It used the choice of push.** Any method that gives one answer for both final pushes must be off by at least 125.09 mrad on average at step 8. It could pass step 8 on at most 96 of 1,024 pendulums. The learner passed 677.
- **New readings would still help a lot.** With them, error over steps 5–8 was 20.26 mrad, and 99.41% passed step 8.
- **The shared response won again on movement**, by 1.65 mrad over steps 5–8. It also won on movement in 065. On the effect of the last pushes the difference here was inconclusive, where in 065 the shared response won.
- **Bits stayed close to full numbers.** Full numbers were better at steps 1 to 5, by up to 2.91 mrad, and on the effect of the last pushes. Differences at steps 6 to 8 were inconclusive.

## The test

The learner sees four quick readings of a new moving double pendulum and a plan of eight pushes, each lasting 0.08 seconds. Then the sensors go dark. It predicts the next reading, adds it to its history, and repeats. From step 5 on, everything it works from is its own prediction.

After four shared steps the plan splits in two: four left pushes or four right pushes. The learner predicts both. All predictions are saved before the simulator plays out either one.

Its memory holds 4,096 other pendulums, each seen for a single 0.08 second step. It never saw an eight-step example.

**Effect of the last pushes** is the difference between the right and left endings at step 8.

| Method | What changes |
|---|---|
| On its own | The learner, using only its own predictions after the first four readings |
| Gets new readings | Sees the real reading after each prediction. It has an unfair advantage and is only for comparison |
| Full numbers | Compares actual numbers instead of bits |
| Same response for all | Uses one average push effect for every pendulum at each step |
| Ignores the push | Pools both halves of the memory |
| Stays still | Keeps the last angles |
| First guess repeated | Looks up the memory once and never updates its history |
| Keeps going | Assumes each joint keeps its last speed |

## Scores

**Average error by step, in mrad.** Lower is better. Each step is 0.08 seconds.

|  | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| On its own | 25.62 | 40.31 | 46.54 | 49.80 | 50.49 | 53.63 | 54.01 | 55.17 |
| Gets new readings | 25.62 | 26.01 | 26.54 | 25.02 | 23.74 | 22.12 | 18.14 | 17.03 |
| Full numbers | 25.04 | 39.19 | 44.61 | 46.89 | 48.33 | 52.76 | 53.35 | 55.42 |
| Same response for all | 25.55 | 40.01 | 45.97 | 48.87 | 49.26 | 51.42 | 52.36 | 53.64 |
| Ignores the push | 50.31 | 70.51 | 74.71 | 78.45 | 83.22 | 109.26 | 128.13 | 131.71 |
| Stays still | 71.34 | 122.06 | 152.98 | 163.83 | 166.94 | 176.70 | 188.00 | 192.78 |
| First guess repeated | 25.62 | 64.74 | 115.66 | 164.75 | 211.47 | 259.79 | 311.09 | 366.51 |
| Keeps going | 94.75 | 229.83 | 358.14 | 464.80 | 558.96 | 655.42 | 756.87 | 861.77 |

|  | Steps 5–8 | Effect of the last pushes |
|---|---:|---:|
| On its own | 53.32 | 54.47 |
| Gets new readings | 20.26 | 23.23 |
| Full numbers | 52.47 | 52.79 |
| Same response for all | 51.67 | 53.68 |
| Ignores the push | 113.08 | 250.18 |
| Stays still | 181.11 | 250.18 |
| First guess repeated | 287.22 | 134.38 |
| Keeps going | 708.26 | 250.18 |

**Success rates.** A pendulum passes only if both joints are within 100 mrad under both plans.

| | Step 1 | Step 2 | Step 4 | Step 8 | Every step | Effect of the last pushes |
|---|---:|---:|---:|---:|---:|---:|
| On its own | 95.70% | 86.62% | 80.47% | 66.11% | 44.63% | 78.22% |
| Gets new readings | 95.70% | 95.41% | 97.17% | 99.41% | 85.55% | 98.34% |
| Full numbers | 96.48% | 87.40% | 81.93% | 64.84% | 46.88% | 79.30% |
| Same response for all | 95.90% | 86.91% | 80.27% | 69.43% | 46.29% | 81.05% |
| Ignores the push | 73.73% | 59.18% | 53.22% | 0.49% | 0% | 0% |
| Stays still | 55.76% | 30.86% | 17.68% | 0.10% | 0% | 0% |
| First guess repeated | 95.70% | 63.96% | 19.82% | 0.39% | 0% | 8.98% |
| Keeps going | 42.68% | 17.38% | 4.69% | 0% | 0% | 0% |

## Shared work

Both plans begin the same way, so the learner looks up its memory 11 times per pendulum instead of 16. The tests confirm that the answers are identical. This is a count of lookups. It does not show a speedup.

## Paired error differences

The other method's error minus the learner's, in mrad, ± one standard error. ▼ marks a result significantly worse for the learner, ~ marks inconclusive.

| On its own against | Step 1 | Step 2 | Step 3 | Step 4 |
|---|---:|---:|---:|---:|
| Gets new readings | 0, same by design | −14.30 ± 0.77 ▼ | −20.00 ± 0.88 ▼ | −24.77 ± 1.20 ▼ |
| Full numbers | −0.58 ± 0.28 ▼ | −1.12 ± 0.42 ▼ | −1.94 ± 0.48 ▼ | −2.91 ± 0.52 ▼ |
| Same response for all | −0.06 ± 0.23 ~ | −0.31 ± 0.27 ~ | −0.57 ± 0.29 ~ | −0.93 ± 0.36 ▼ |
| Ignores the push | +24.69 ± 0.92 | +30.20 ± 1.39 | +28.17 ± 1.24 | +28.65 ± 1.41 |
| Stays still | +45.73 ± 1.35 | +81.75 ± 1.84 | +106.44 ± 3.28 | +114.03 ± 3.17 |
| First guess repeated | 0, same by design | +24.43 ± 1.46 | +69.12 ± 2.89 | +114.95 ± 3.21 |
| Keeps going | +69.14 ± 2.45 | +189.52 ± 4.85 | +311.60 ± 7.18 | +415.00 ± 8.83 |

| On its own against | Step 5 | Step 6 | Step 7 | Step 8 |
|---|---:|---:|---:|---:|
| Gets new readings | −26.75 ± 1.24 ▼ | −31.51 ± 1.05 ▼ | −35.87 ± 1.29 ▼ | −38.14 ± 1.54 ▼ |
| Full numbers | −2.16 ± 0.63 ▼ | −0.87 ± 0.70 ~ | −0.66 ± 0.63 ~ | +0.25 ± 0.62 ~ |
| Same response for all | −1.23 ± 0.42 ▼ | −2.21 ± 0.25 ▼ | −1.65 ± 0.40 ▼ | −1.53 ± 0.64 ▼ |
| Ignores the push | +32.73 ± 1.27 | +55.63 ± 0.84 | +74.12 ± 0.81 | +76.54 ± 0.95 |
| Stays still | +116.45 ± 2.96 | +123.07 ± 2.32 | +133.99 ± 2.23 | +137.61 ± 2.44 |
| First guess repeated | +160.98 ± 4.00 | +206.16 ± 4.16 | +257.08 ± 3.95 | +311.35 ± 4.17 |
| Keeps going | +508.47 ± 11.14 | +601.79 ± 13.08 | +702.86 ± 14.65 | +806.61 ± 16.49 |

| On its own against | Steps 5–8 | Effect of the last pushes |
|---|---:|---:|
| Gets new readings | −33.07 ± 1.11 ▼ | −31.24 ± 0.93 ▼ |
| Full numbers | −0.86 ± 0.53 ~ | −1.67 ± 0.79 ▼ |
| Same response for all | −1.65 ± 0.29 ▼ | −0.79 ± 1.21 ~ |
| Ignores the push | +59.75 ± 0.80 | +195.72 ± 1.51 |
| Stays still | +127.78 ± 2.36 | +195.72 ± 1.51 |
| First guess repeated | +233.89 ± 3.89 | +79.92 ± 2.07 |
| Keeps going | +654.93 ± 13.79 | +195.72 ± 1.51 |

## All 42 paired success rates

Percentage points, ± one standard error. ▼ marks a result significantly worse for the first-named method, ~ marks inconclusive.

| | Step 1 | Step 2 | Step 4 | Step 8 | Every step | Effect of the last pushes |
|---|---:|---:|---:|---:|---:|---:|
| On its own − First guess repeated | +0.00 ± 0.00 ~ | +22.66 ± 1.80 | +60.64 ± 1.96 | +65.72 ± 1.44 | +44.63 ± 1.84 | +69.24 ± 1.72 |
| On its own − Ignores the push | +21.97 ± 1.15 | +27.44 ± 1.71 | +27.25 ± 1.96 | +65.62 ± 1.43 | +44.63 ± 1.84 | +78.22 ± 1.53 |
| On its own − Stays still | +39.94 ± 1.75 | +55.76 ± 1.28 | +62.79 ± 1.61 | +66.02 ± 1.39 | +44.63 ± 1.84 | +78.22 ± 1.53 |
| On its own − Keeps going | +53.03 ± 1.95 | +69.24 ± 1.30 | +75.78 ± 1.38 | +66.11 ± 1.40 | +44.63 ± 1.84 | +78.22 ± 1.53 |
| On its own − Full numbers | −0.78 ± 0.38 ▼ | −0.78 ± 0.74 ~ | −1.46 ± 0.73 ~ | +1.27 ± 0.99 ~ | −2.25 ± 0.92 ▼ | −1.07 ± 0.93 ~ |
| On its own − Same response for all | −0.20 ± 0.42 ~ | −0.29 ± 0.66 ~ | +0.20 ± 0.89 ~ | −3.32 ± 0.73 ▼ | −1.66 ± 1.15 ~ | −2.83 ± 1.60 ~ |
| On its own − Gets new readings | +0.00 ± 0.00 ~ | −8.79 ± 1.08 ▼ | −16.70 ± 1.22 ▼ | −33.30 ± 1.35 ▼ | −40.92 ± 1.62 ▼ | −20.12 ± 1.43 ▼ |

## Run

| | |
|---|---|
| Status | complete, 16 of 16 blocks, 1,024 new pendulums and 2,048 paths, 64 pendulums per block, 16 separate memories of 4,096 |
| Reviewed code | `970c5054b0e0a993df5a1020b89e9ad572765113` |
| Tests | All 17 passed, none skipped, including CUDA |
| CPU and CUDA smoke comparison | 2,008,848 integer costs identical, reference digest matched |
| Checks after the run | Totals, rates and paired statistics recomputed for all 16 blocks |
| CPU replay | **Block zero only, as requested.** All 48 scores were identical and the saved model was reproduced exactly. Block 13 is left for the separate reviewer |
| Evidence check | The audit recomputed every score and every error table from the raw predictions in all 16 blocks, without new trials |
| Versions | python 3.12.3, numpy 2.3.5, torch 2.16.0+cu132, cuda 13.2, device NVIDIA GeForce RTX 4090 |
| Time | 12.1 s from the start of smoke, 18 s estimated for the full stage |
| Compute, all blocks | 8.25 s wall, 8.24 s CPU |
| Simulation, fitting and scoring, CPU | 7.38 s |
| Searching the memory, CUDA, including transfers | 0.74 s |
| Parity fixture | 0.13 s |
| Peak memory | 68 MiB CUDA reserved, 803 MiB host |

The replay used the same machine and libraries.

## Limits

- **Eight steps is 0.64 seconds.** The run does not show that errors stay small for longer.
- The learner only predicts. It did not choose any pushes or control a pendulum.
- There were only two pushes, of one strength, and the last four were always all left or all right.
- New pendulums came from the same ranges as the memory, so nothing outside its experience was tested.
- Only angles are scored. The predicted speeds feed the next step but are not scored.
- The simulator, sensor conversion and full-number comparison use ordinary decimals. Only the learner is integer-only. This run shows no speed or energy advantage.
- The 100 mrad and 5 mrad limits were chosen for this study.
- No correction was made for multiple comparisons.
