# 069 · Can the rules keep going for 32 steps?

**The planned rules could not.** After 32 steps, or 2.56 seconds, all angles were within 100 mrad for only 18.75% of pendulums. The target was half. Three other sets of rules held up much better, and all four drifted off course at some point on most paths.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| **Can it keep going for 32 steps?** | Average error, steps 25–32, below 100 mrad | 96.02 mrad | Met |
|  | All four angles within 100 mrad at step 32, at least half of pendulums | 48 of 256 (18.75%) | **Not met** |
|  | Average error, steps 25–32, against stays still | +104.91 ± 2.93 mrad | Supported |
|  | Average error, steps 25–32, against ignores the push | +48.31 ± 1.45 mrad | Supported |
| **How much does error grow?** | Steps 25–32 minus steps 5–8, newest, fine | +46.02 ± 1.43 mrad | Grew |
|  | Steps 25–32 minus steps 5–8, four, fine | +18.29 ± 0.77 mrad | Grew |
|  | Steps 25–32 minus steps 5–8, four, coarse | +21.48 ± 0.90 mrad | Grew |
|  | Steps 25–32 minus steps 5–8, newest, coarse | +19.19 ± 0.97 mrad | Grew |
| What does going without readings cost? (reported) | Average error, steps 25–32, against gets new readings | −76.49 ± 2.00 mrad | **Adverse** |
| **Do finer levels and history help?** | Finer levels, with only the newest reading | −33.26 ± 1.61 mrad | **Adverse** |
|  | Finer levels, with four readings | +7.02 ± 1.11 mrad | Supported |
|  | History, with coarse levels | −1.51 ± 1.60 mrad | Inconclusive |
|  | History, with fine levels | +38.76 ± 1.89 mrad | Supported |
|  | Extra benefit of finer levels when history is kept | +40.28 ± 1.96 mrad | Supported |
| **Does it use the choice of push?** | Step 32 error, against the lowest possible for one shared answer (141.80 mrad) | +45.09 ± 3.45 mrad | Supported |
|  | Push effect, against ignores the push | +126.73 ± 7.91 mrad | Supported |
| **Is its push effect better on both joints?** | Shoulder, against search, same response for all | −38.51 ± 7.04 mrad | **Adverse**, **not met** |
|  | Elbow, against search, same response for all | −17.52 ± 3.34 mrad | **Adverse**, **not met** |

Errors are in milliradians (mrad); 100 mrad is about 5.7 degrees. Each gain is the other method's error minus this one's, ± one paired standard error over 16 blocks, so positive means the learner was better. Supported means better by more than two standard errors, adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Example model](model.json) · [Every prediction](evidence.json) · [Request](../../requests/069-long-rollout.md) · [Design](../../binary/HORIZON.md)

## What to notice

- **Error grew about twice as much for the planned rules.** It rose by 46.02 mrad between steps 5–8 and steps 25–32. The other three rose by 18.29 to 21.48.
- **Four, fine held up best.** Its error over steps 25–32 was 57.26 mrad, and 54.69% passed step 32. It was a comparison here, so this is a lead to test rather than a planned success.
- **The smallest rules came close.** Newest, coarse passed step 32 for 51.56%, using 384 bytes.
- **Hardly any path was right the whole way.** Four, fine stayed within 100 mrad at all 32 steps for 27 of 256 pendulums, newest, fine for 3. For newest, fine that was too few to tell apart from staying still.
- **History mattered only with fine levels.** It cut late error by 38.76 mrad with 32 levels. With 8 levels the difference was inconclusive.
- **Drift is the problem, not the single step.** Given a real reading after every step, the same rules had 19.53 mrad of error over steps 25–32 and passed step 32 for 255 of 256.
- **It used the pushes, but poorly.** It beat the lowest error possible for one shared answer. On the push effect it was worse than search with a shared response on both joints. One shared answer could pass step 32 on at most 15 pendulums, and newest, fine passed 48.

## The test

This is 068 made four times longer. The learner sees a new moving double pendulum, gets a plan of 32 pushes, and then predicts every step from its own predictions, for 2.56 seconds. After four shared steps, two plans always push in opposite directions. Each holds a push for four steps at a time and changes direction at least twice. All predictions are saved before the simulator plays out either plan.

| Method | Readings used | Levels per reading | Size, bytes |
|---|---|---:|---:|
| **Newest, fine** | Newest only | 32 | 1,536 |
| Newest, coarse | Newest only | 8 | 384 |
| Four, coarse, the main rules from 067 | Last four | 8 | 1,488 |
| Four, fine | Last four | 32 | 6,096 |

It also compares a search through 4,096 stored examples, the same rules ignoring the push, and staying still. **Gets new readings** is newest, fine with the real reading supplied after each prediction. It has an unfair advantage and is only there to show the cost of drifting.

**Push effect** is the difference between the two endings at step 32, always second plan minus first.

## Scores

**Average error by step, in mrad.** Lower is better. Each step is 0.08 seconds.

|  | 1 | 2 | 4 | 8 | 12 | 16 | 20 | 24 | 28 | 32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Newest, fine | 22.64 | 35.38 | 44.09 | 55.01 | 65.98 | 78.39 | 82.35 | 87.34 | 96.75 | 96.71 |
| Four, fine | 19.70 | 32.98 | 35.99 | 40.21 | 46.04 | 47.54 | 50.35 | 53.79 | 55.93 | 60.09 |
| Four, coarse | 21.84 | 36.52 | 39.94 | 44.14 | 48.99 | 52.48 | 55.69 | 60.56 | 63.70 | 65.92 |
| Newest, coarse | 24.70 | 35.01 | 40.50 | 44.51 | 47.65 | 54.34 | 55.40 | 58.67 | 62.12 | 64.23 |
| Search, same response for all | 24.84 | 39.51 | 48.87 | 57.52 | 62.88 | 65.56 | 71.98 | 70.93 | 77.37 | 78.03 |
| Gets new readings | 22.64 | 21.48 | 19.56 | 16.38 | 15.41 | 16.64 | 17.31 | 18.14 | 18.68 | 17.72 |
| Ignores the push | 47.97 | 65.53 | 68.57 | 131.74 | 139.33 | 144.41 | 153.71 | 150.37 | 153.58 | 154.86 |
| Stays still | 71.38 | 124.25 | 172.93 | 200.03 | 206.13 | 188.55 | 186.99 | 200.05 | 206.68 | 205.10 |

|  | Steps 5–8 | Steps 25–32 | Push effect, both joints | Push effect, shoulder | Push effect, elbow |
|---|---:|---:|---:|---:|---:|
| Newest, fine | 50.00 | 96.02 | 156.87 | 191.65 | 122.09 |
| Four, fine | 38.97 | 57.26 | 100.43 | 117.82 | 83.04 |
| Four, coarse | 42.79 | 64.28 | 108.59 | 130.06 | 87.12 |
| Newest, coarse | 43.57 | 62.76 | 103.87 | 123.61 | 84.13 |
| Search, same response for all | 54.54 | 76.69 | 128.86 | 153.14 | 104.57 |
| Gets new readings | 17.30 | 19.53 | 32.38 | 28.82 | 35.95 |
| Ignores the push | 111.22 | 144.33 | 283.60 | 283.32 | 283.88 |
| Stays still | 189.12 | 200.93 | 283.60 | 283.32 | 283.88 |

**Success rates.** A pendulum passes only if both joints are within 100 mrad under both plans.

| | Step 8 | Step 16 | Step 24 | Step 32 | Every step | Push effect |
|---|---:|---:|---:|---:|---:|---:|
| Newest, fine | 67.97% | 29.69% | 23.05% | 18.75% | 1.17% | 19.14% |
| Four, fine | 82.81% | 67.58% | 59.38% | 54.69% | 10.55% | 37.89% |
| Four, coarse | 76.56% | 60.16% | 49.22% | 45.31% | 3.91% | 32.03% |
| Newest, coarse | 76.95% | 62.89% | 54.30% | 51.56% | 6.25% | 40.23% |
| Search, same response for all | 69.92% | 49.22% | 38.67% | 36.72% | 2.73% | 26.17% |
| Gets new readings | 100% | 100% | 100% | 99.61% | 89.84% | 95.70% |
| Ignores the push | 0.39% | 0% | 0.39% | 0.78% | 0% | 0% |
| Stays still | 0% | 0% | 0% | 0% | 0% | 0% |

**Never missed so far.** Pendulums, of 256, with every angle within 100 mrad at every step up to this one. This is stricter than passing a single step.

| | Step 8 | Step 16 | Step 24 | Step 32 |
|---|---:|---:|---:|---:|
| Newest, fine | 133 | 35 | 8 | 3 |
| Four, fine | 165 | 87 | 51 | 27 |
| Four, coarse | 140 | 64 | 24 | 10 |
| Newest, coarse | 148 | 70 | 34 | 16 |


## Paired error differences

The other method's error minus the error of newest, fine, in mrad, ± one standard error. ▼ marks a result significantly worse for newest, fine, ~ marks inconclusive.

| Newest, fine, against | Step 1 | Step 2 | Step 4 | Step 8 | Step 12 |
|---|---:|---:|---:|---:|---:|
| Four, fine | −2.94 ± 0.57 ▼ | −2.40 ± 1.02 ▼ | −8.10 ± 1.33 ▼ | −14.81 ± 1.63 ▼ | −19.94 ± 1.84 ▼ |
| Four, coarse | −0.80 ± 0.64 ~ | +1.14 ± 1.28 ~ | −4.15 ± 1.30 ▼ | −10.87 ± 1.73 ▼ | −16.99 ± 2.35 ▼ |
| Newest, coarse | +2.05 ± 0.83 | −0.37 ± 0.93 ~ | −3.59 ± 1.25 ▼ | −10.50 ± 1.36 ▼ | −18.33 ± 1.70 ▼ |
| Search, same response for all | +2.20 ± 0.43 | +4.12 ± 1.32 | +4.78 ± 1.31 | +2.50 ± 1.37 ~ | −3.11 ± 1.96 ~ |
| Gets new readings | 0, same by design | −13.90 ± 0.84 ▼ | −24.52 ± 1.49 ▼ | −38.63 ± 1.42 ▼ | −50.58 ± 2.23 ▼ |
| Ignores the push | +25.33 ± 1.55 | +30.15 ± 3.23 | +24.48 ± 2.50 | +76.73 ± 1.56 | +73.34 ± 2.00 |
| Stays still | +48.74 ± 2.36 | +88.86 ± 3.94 | +128.84 ± 5.51 | +145.01 ± 3.92 | +140.15 ± 4.71 |

| Newest, fine, against | Step 16 | Step 20 | Step 24 | Step 28 | Step 32 |
|---|---:|---:|---:|---:|---:|
| Four, fine | −30.85 ± 2.19 ▼ | −32.00 ± 2.71 ▼ | −33.55 ± 1.98 ▼ | −40.83 ± 2.53 ▼ | −36.62 ± 3.47 ▼ |
| Four, coarse | −25.91 ± 1.79 ▼ | −26.66 ± 3.67 ▼ | −26.78 ± 2.43 ▼ | −33.05 ± 2.79 ▼ | −30.79 ± 4.34 ▼ |
| Newest, coarse | −24.05 ± 1.42 ▼ | −26.95 ± 2.62 ▼ | −28.67 ± 1.52 ▼ | −34.64 ± 2.22 ▼ | −32.48 ± 2.66 ▼ |
| Search, same response for all | −12.83 ± 1.34 ▼ | −10.37 ± 1.38 ▼ | −16.41 ± 2.19 ▼ | −19.38 ± 1.89 ▼ | −18.68 ± 1.58 ▼ |
| Gets new readings | −61.75 ± 2.31 ▼ | −65.04 ± 2.85 ▼ | −69.20 ± 2.49 ▼ | −78.07 ± 2.64 ▼ | −78.98 ± 3.97 ▼ |
| Ignores the push | +66.02 ± 1.83 | +71.36 ± 3.14 | +63.03 ± 2.01 | +56.83 ± 2.28 | +58.15 ± 3.24 |
| Stays still | +110.16 ± 4.25 | +104.64 ± 5.63 | +112.70 ± 3.44 | +109.93 ± 2.79 | +108.40 ± 4.44 |

| Newest, fine, against | Steps 5–8 | Steps 25–32 | Push effect, both joints | Push effect, shoulder | Push effect, elbow |
|---|---:|---:|---:|---:|---:|
| Four, fine | −11.04 ± 1.11 ▼ | −38.76 ± 1.89 ▼ | −56.44 ± 7.00 ▼ | −73.83 ± 11.05 ▼ | −39.04 ± 5.21 ▼ |
| Four, coarse | −7.21 ± 1.16 ▼ | −31.75 ± 2.24 ▼ | −48.28 ± 9.02 ▼ | −61.59 ± 15.09 ▼ | −34.96 ± 6.58 ▼ |
| Newest, coarse | −6.43 ± 1.13 ▼ | −33.26 ± 1.61 ▼ | −53.00 ± 5.27 ▼ | −68.05 ± 8.09 ▼ | −37.95 ± 5.50 ▼ |
| Search, same response for all | +4.54 ± 0.71 | −19.34 ± 1.40 ▼ | −28.01 ± 4.31 ▼ | −38.51 ± 7.04 ▼ | −17.52 ± 3.34 ▼ |
| Gets new readings | −32.70 ± 0.95 ▼ | −76.49 ± 2.00 ▼ | −124.49 ± 7.49 ▼ | −162.84 ± 11.35 ▼ | −86.14 ± 6.29 ▼ |
| Ignores the push | +61.22 ± 1.06 | +48.31 ± 1.45 | +126.73 ± 7.91 | +91.67 ± 12.59 | +161.79 ± 11.23 |
| Stays still | +139.12 ± 3.88 | +104.91 ± 2.93 | +126.73 ± 7.91 | +91.67 ± 12.59 | +161.79 ± 11.23 |

## All 42 paired success rates

Percentage points, ± one standard error. ▼ marks a result significantly worse for the first-named method, ~ marks inconclusive.

| | Step 8 | Step 16 | Step 24 | Step 32 | Every step | Push effect |
|---|---:|---:|---:|---:|---:|---:|
| Newest, fine − Four, coarse | −8.59 ± 3.51 ▼ | −30.47 ± 3.01 ▼ | −26.17 ± 3.08 ▼ | −26.56 ± 3.93 ▼ | −2.73 ± 1.27 ▼ | −12.89 ± 3.63 ▼ |
| Newest, fine − Newest, coarse | −8.98 ± 2.61 ▼ | −33.20 ± 3.86 ▼ | −31.25 ± 3.02 ▼ | −32.81 ± 4.47 ▼ | −5.08 ± 1.82 ▼ | −21.09 ± 3.65 ▼ |
| Newest, fine − Four, fine | −14.84 ± 3.74 ▼ | −37.89 ± 3.89 ▼ | −36.33 ± 2.44 ▼ | −35.94 ± 5.15 ▼ | −9.38 ± 1.89 ▼ | −18.75 ± 3.18 ▼ |
| Newest, fine − Search, same response for all | −1.95 ± 3.31 ~ | −19.53 ± 3.74 ▼ | −15.62 ± 2.49 ▼ | −17.97 ± 2.34 ▼ | −1.56 ± 1.21 ~ | −7.03 ± 2.85 ▼ |
| Newest, fine − Ignores the push | +67.58 ± 2.23 | +29.69 ± 2.52 | +22.66 ± 3.01 | +17.97 ± 2.34 | +1.17 ± 0.63 ~ | +19.14 ± 2.45 |
| Newest, fine − Stays still | +67.97 ± 2.27 | +29.69 ± 2.52 | +23.05 ± 2.95 | +18.75 ± 2.28 | +1.17 ± 0.63 ~ | +19.14 ± 2.45 |
| Newest, fine − Gets new readings | −32.03 ± 2.27 ▼ | −70.31 ± 2.52 ▼ | −76.95 ± 2.95 ▼ | −80.86 ± 2.32 ▼ | −88.67 ± 1.53 ▼ | −76.56 ± 2.94 ▼ |

## Run

| | |
|---|---|
| Status | complete, 16 of 16 blocks, 256 new pendulums and 512 paths, 16 pendulums per block, 16 separate training sets of 4,096 |
| Reviewed code | `f5e62e558cc3d578c3ff6ad92db5ac381eebcd43` |
| Tests | All 20 passed, none skipped, including CUDA. Run separately before each of 068 and 069 |
| CPU and CUDA smoke comparison | 2,107,152 integer costs identical, reference digest matched |
| Checks after the run | Totals, rates and paired statistics recomputed for all 16 blocks |
| CPU replay | **Block zero only, as requested.** All 48 scores were identical and the saved model was reproduced exactly. Block 4 is left for the separate reviewer |
| Evidence check | The audit recomputed every score and every error table and planned comparison from the raw predictions in all 16 blocks, without new trials |
| Exported rules | A separate program using only standard Python rebuilt all 32 paths in block zero from 1,536 bytes of rules, speeds included. Every value matched |
| Versions | python 3.12.3, numpy 2.3.5, torch 2.16.0+cu132, cuda 13.2, device NVIDIA GeForce RTX 4090 |
| Time | 7.1 s from the start of smoke, 12 s estimated for the full stage |
| Compute, all blocks | 3.39 s wall, 3.38 s CPU |
| Simulation, fitting, rules and scoring, CPU | 2.94 s |
| Memory searches for comparison, CUDA, including transfers | 0.32 s |
| Parity fixture | 0.12 s |
| Peak memory | 24 MiB CUDA reserved, 791 MiB host |

The replay used the same machine and libraries.

## Limits

- **There are fewer pendulums than in 068**, 256 instead of 1,024, so small differences are harder to see.
- Error grew for all four sets of rules. Nothing here shows it would stay bounded for longer.
- Every plan followed the same pattern of four-step holds.
- The learner only predicts. It did not choose any pushes or control a pendulum.
- There were only two pushes, of one strength.
- New pendulums came from the same ranges as the training set, so nothing outside its experience was tested.
- Only angles are scored. The predicted speeds feed the next step but are not scored.
- Learning and running the rules uses only whole numbers. The simulator, sensor conversion and analysis use ordinary decimals.
- The 100 mrad, 50% and 5 mrad limits were chosen for these studies.
- No correction was made for multiple comparisons.
