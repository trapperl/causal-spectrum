# 016 · Can the pilot recall regimes it has seen before?

**Supported.** When an earlier regime returned, the pilot usually recognized it, stopped probing sooner and spent more time at its goal. In this study memory also beat passive learning.

| Evidence fixed before the run | Result | Outcome |
|---|---:|---|
| Last three windows on target, memory over adaptive | +19.97 ± 0.76 | Supported |
| Last three windows free of probes, memory over adaptive | +46.63 ± 0.73 | Supported |
| Last three windows with a correct recall, at least 50% | 95.40% | Met |
| Changing worlds that ever recalled a learned regime, at least 50% | 98.70% | Met |
| Reported separately: changed worlds on target, memory over passive | +4.02 ± 0.38 | Supported |

Gains are percentage points, ± one paired block standard error over 16 blocks. Supported means above two standard errors, adverse means below minus two.

Pattern in changing worlds: A B C B A B. Each world is one flight of 128 commands with four goals, and every probe uses up a command. A quarter of the worlds are stable controls.

[Summary](summary.json) · [Smoke](smoke.json) · [Saved model](model.json) · [Request](../../requests/016-regime-memory.md) · [Design](../../binary/PATROL.md)

## What to notice

- Every recall fell in the three return windows. 2 of 1,152 of those windows had a wrong one.
- Memory and passive reached about as many targets, −0.39 ± 0.60, which is inconclusive. Memory's gain was in staying on target.
- Without memory, adaptive did worse than never relearning in the return windows, −11.18 ± 0.53. It spent most of that time probing.

## Time at the goal

On target means within one pixel of the current goal, counting steps spent probing.

| Pilot | All worlds | Changing | Stable | Within half a pixel | Targets reached | On target at the deadline |
|---|---:|---:|---:|---:|---:|---:|
| Frozen: never relearns | 31.44% | 17.26% | 73.97% | 18.35% | 69.87% | 44.68% |
| Clock: probes on a fixed schedule | 16.70% | 10.65% | 34.86% | 8.35% | 72.66% | 47.17% |
| Full: 16 probes after a surprise | 28.38% | 13.18% | 73.97% | 16.52% | 69.68% | 38.43% |
| Passive: learns from ordinary flying | 44.11% | 34.15% | 73.97% | 25.37% | 92.43% | 71.88% |
| Adaptive: probes until confident | 35.28% | 22.39% | 73.97% | 20.43% | 81.15% | 57.03% |
| Memory: adaptive plus recall | 47.12% | 38.17% | 73.97% | 27.65% | 92.04% | 75.10% |

## Recovering after a change

| Pilot | On target, steps 0–5 | Steps 8–13 | Last three changes, steps 0–13 | Alarm within 4 steps | Stable worlds with an alarm |
|---|---:|---:|---:|---:|---:|
| Frozen: never relearns | 9.99% | 19.90% | 18.11% | 0% | 0% |
| Clock: probes on a fixed schedule | 1.56% | 3.96% | 2.05% | 0% | 0% |
| Full: 16 probes after a surprise | 10.02% | 1.48% | 2.73% | 88.33% | 0% |
| Passive: learns from ordinary flying | 14.09% | 27.94% | 19.26% | 81.88% | 0% |
| Adaptive: probes until confident | 11.22% | 14.17% | 6.93% | 85.57% | 0% |
| Memory: adaptive plus recall | 15.01% | 36.50% | 26.90% | 89.17% | 0% |

Frozen and clock have no alarm. Low scores soon after a change partly reflect probing in progress.

## Learning and its cost

Changing worlds only. Forecasts are next-step predictions within a quarter pixel. Free time is the share of commands not spent on probes.

| Pilot | Forecasts | Free time | Free, last three changes | Tracked within 1 pixel | Tracking spot check |
|---|---:|---:|---:|---:|---:|
| Frozen: never relearns | 38.50% | 100% | 100% | 100% | 100% |
| Clock: probes on a fixed schedule | 30.89% | 75.00% | 74.70% | 100% | 100% |
| Full: 16 probes after a surprise | 76.95% | 37.47% | 10.72% | 100% | 100% |
| Passive: learns from ordinary flying | 66.27% | 100% | 100% | 100% | 100% |
| Adaptive: probes until confident | 75.63% | 56.26% | 22.56% | 100% | 100% |
| Memory: adaptive plus recall | 80.99% | 76.03% | 69.19% | 100% | 100% |

## Memory audit

| | Count | Share |
|---|---:|---:|
| Change windows with any recall | 1,099 of 1,920 | 57.24% |
| With a correct recall | 1,099 of 1,920 | 57.24% |
| With a correct recall of a learned regime | 737 of 1,920 | 38.39% |
| With a wrong recall | 2 of 1,920 | 0.10% |
| Last three windows with any recall | 1,099 of 1,152 | 95.40% |
| Last three with a correct recall | 1,099 of 1,152 | 95.40% |
| Last three with a wrong recall | 2 of 1,152 | 0.17% |
| Changing worlds that ever recalled a learned regime | 379 of 384 | 98.70% |
| Changing worlds that ever recalled wrongly | 2 of 384 | 0.52% |

A window is the 14 steps from a change. A correct recall means the stored regime's identity matched. It does not show how accurate the stored fit was.

## All 72 paired comparisons

▼ marks adverse (18) and ~ marks inconclusive (8). Everything else is a supported gain. Passive and frozen never probe, so losing to them on free time is certain by design.

| | All worlds | Changing | Stable | Reached | Late | Last three | Forecast | Free | Last free |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Adaptive − clock | +18.58 ± 0.31 | +11.74 ± 0.42 | +39.11 ± 0.38 | +8.50 ± 1.14 | +10.21 ± 0.53 | +4.88 ± 0.53 | +44.73 ± 0.51 | −18.74 ± 0.45 ▼ | −52.14 ± 0.86 ▼ |
| Adaptive − full | +6.91 ± 0.30 | +9.21 ± 0.39 | +0.00 ± 0.00 ~ | +11.47 ± 0.90 | +12.68 ± 0.55 | +4.20 ± 0.50 | −1.32 ± 0.44 ▼ | +18.79 ± 0.45 | +11.84 ± 0.70 |
| Adaptive − passive | −8.82 ± 0.35 ▼ | −11.76 ± 0.47 ▼ | +0.00 ± 0.00 ~ | −11.28 ± 0.77 ▼ | −13.78 ± 0.69 ▼ | −12.33 ± 0.83 ▼ | +9.35 ± 0.50 | −43.74 ± 0.45 ▼ | −77.44 ± 0.70 ▼ |
| Adaptive − frozen | +3.84 ± 0.28 | +5.12 ± 0.37 | +0.00 ± 0.00 ~ | +11.28 ± 0.95 | −5.74 ± 0.49 ▼ | −11.18 ± 0.53 ▼ | +37.13 ± 0.60 | −43.74 ± 0.45 ▼ | −77.44 ± 0.70 ▼ |
| Memory − adaptive | +11.84 ± 0.37 | +15.78 ± 0.49 | +0.00 ± 0.00 ~ | +10.89 ± 0.70 | +22.34 ± 0.74 | +19.97 ± 0.76 | +5.36 ± 0.34 | +19.77 ± 0.43 | +46.63 ± 0.73 |
| Memory − passive | +3.02 ± 0.29 | +4.02 ± 0.38 | +0.00 ± 0.00 ~ | −0.39 ± 0.60 ~ | +8.56 ± 1.11 | +7.63 ± 0.82 | +14.71 ± 0.34 | −23.97 ± 0.14 ▼ | −30.81 ± 0.35 ▼ |
| Memory − full | +18.75 ± 0.19 | +25.00 ± 0.25 | +0.00 ± 0.00 ~ | +22.36 ± 0.57 | +35.02 ± 0.57 | +24.17 ± 0.48 | +4.04 ± 0.26 | +38.56 ± 0.18 | +58.47 ± 0.41 |
| Memory − frozen | +15.68 ± 0.31 | +20.91 ± 0.42 | +0.00 ± 0.00 ~ | +22.17 ± 0.64 | +16.60 ± 0.59 | +8.79 ± 0.57 | +42.48 ± 0.47 | −23.97 ± 0.14 ▼ | −30.81 ± 0.35 ▼ |

## Run

| | |
|---|---|
| Status | complete, 16 of 16 blocks, 512 worlds |
| Reviewed code | `0056c069b75333095ac8aa23f6478eed0c4dc9de` |
| Tests | All 35 passed, none skipped, including CUDA. One test run was shared by 014–018, as requested |
| CPU and CUDA smoke comparison | 1,922,500 planning costs identical, reference digest matched |
| CPU replay after the run | **All 16 blocks matched.** Every score was identical and the saved model was reproduced exactly, with no use of the allowed tolerances |
| Timing block | 1.11 s, 28.7 worlds per second |
| Time | 24.4 s from the start of smoke, 30 s estimated for the full stage |
| Initial fitting, CPU | 2.85 s |
| Vision in flight, CPU | 1.71 s |
| Online learning, CPU | 3.44 s |
| Planning, CUDA, including transfers | 6.07 s, 31% of the time |
| Simulation, rendering and scoring, CPU | 4.30 s |
| All blocks | 19.45 s wall, 19.44 s CPU, 26.3 worlds per second |
| Peak memory | 26 MiB CUDA reserved, 814 MiB host |

The replay ran on the same machine and libraries, so a replay elsewhere is still worthwhile.

## Limits

- The world changes in ways the learner's model can represent. This does not test discovering a new kind of physics.
- The regimes and their return pattern were engineered for these studies, and the images are synthetic.
- The rules for when to probe and when to recall were set by hand, not learned.
- No correction was made for multiple comparisons.
