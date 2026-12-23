# 015 · When do dedicated probes repay their cost?

**Stopping early helped a little, but dedicated probes did not repay their cost.** Adaptive beat the full 16-probe rule on both required measures. Against passive learning it lost heavily on time at the goal, even though it predicted motion better.

| Evidence fixed before the run | Result | Outcome |
|---|---:|---|
| Changed worlds on target, adaptive over full | +1.23 ± 0.27 | Supported |
| Free time, adaptive over full | +9.98 ± 0.30 | Supported |
| **Do probes pay?** Changed worlds on target, adaptive over passive | −18.41 ± 0.51 | **Adverse** |
| Reported separately: forecasts, adaptive over passive | +7.79 ± 0.39 | Supported |

Gains are percentage points, ± one paired block standard error over 16 blocks. Supported means above two standard errors, adverse means below minus two.

Pattern in changing worlds: A B C D E F. Each world is one flight of 128 commands with four goals, and every probe uses up a command. A quarter of the worlds are stable controls.

[Summary](summary.json) · [Smoke](smoke.json) · [Saved model](model.json) · [Request](../../requests/015-probe-cost.md) · [Design](../../binary/PATROL.md)

## What to notice

- **Better predictions did not mean better flying.** Adaptive's forecasts beat passive's by +7.79 ± 0.39, but it gave up 53% of its commands to probing.
- Full predicted slightly better than adaptive, −1.07 ± 0.33 for adaptive.
- No regime ever returns here. Memory never recalled anything and matched adaptive exactly.

## Time at the goal

On target means within one pixel of the current goal, counting steps spent probing.

| Pilot | All worlds | Changing | Stable | Within half a pixel | Targets reached | On target at the deadline |
|---|---:|---:|---:|---:|---:|---:|
| Frozen: never relearns | 28.21% | 12.76% | 74.55% | 15.29% | 59.13% | 31.35% |
| Clock: probes on a fixed schedule | 15.38% | 8.68% | 35.46% | 7.95% | 63.87% | 43.07% |
| Full: 16 probes after a surprise | 29.39% | 14.34% | 74.55% | 16.81% | 65.82% | 40.77% |
| Passive: learns from ordinary flying | 44.12% | 33.98% | 74.55% | 25.25% | 88.87% | 65.48% |
| Adaptive: probes until confident | 30.31% | 15.57% | 74.55% | 17.26% | 71.19% | 38.96% |
| Memory: adaptive plus recall | 30.31% | 15.57% | 74.55% | 17.26% | 71.19% | 38.96% |

## Recovering after a change

| Pilot | On target, steps 0–5 | Steps 8–13 | Last three changes, steps 0–13 | Alarm within 4 steps | Stable worlds with an alarm |
|---|---:|---:|---:|---:|---:|
| Frozen: never relearns | 6.39% | 6.07% | 2.93% | 0% | 0% |
| Clock: probes on a fixed schedule | 2.28% | 4.76% | 2.06% | 0% | 0% |
| Full: 16 probes after a surprise | 4.69% | 0.43% | 0.90% | 97.81% | 0% |
| Passive: learns from ordinary flying | 12.69% | 25.27% | 14.45% | 92.71% | 0% |
| Adaptive: probes until confident | 6.46% | 1.00% | 2.30% | 88.80% | 0% |
| Memory: adaptive plus recall | 6.46% | 1.00% | 2.30% | 88.80% | 0% |

Frozen and clock have no alarm. Low scores soon after a change partly reflect probing in progress.

## Learning and its cost

Changing worlds only. Forecasts are next-step predictions within a quarter pixel. Free time is the share of commands not spent on probes.

| Pilot | Forecasts | Free time | Free, last three changes | Tracked within 1 pixel | Tracking spot check |
|---|---:|---:|---:|---:|---:|
| Frozen: never relearns | 13.98% | 100% | 100% | 100% | 100% |
| Clock: probes on a fixed schedule | 33.38% | 75.00% | 80.61% | 100% | 100% |
| Full: 16 probes after a surprise | 72.05% | 36.77% | 7.39% | 100% | 100% |
| Passive: learns from ordinary flying | 63.19% | 100% | 100% | 100% | 100% |
| Adaptive: probes until confident | 70.98% | 46.74% | 13.69% | 100% | 100% |
| Memory: adaptive plus recall | 70.98% | 46.74% | 13.69% | 100% | 100% |

## Memory audit

| | Count | Share |
|---|---:|---:|
| Change windows with any recall | 0 of 1,920 | 0% |
| With a correct recall | 0 of 1,920 | 0% |
| With a correct recall of a learned regime | 0 of 1,920 | 0% |
| With a wrong recall | 0 of 1,920 | 0% |
| Last three windows with any recall | 0 of 1,152 | 0% |
| Last three with a correct recall | 0 of 1,152 | 0% |
| Last three with a wrong recall | 0 of 1,152 | 0% |
| Changing worlds that ever recalled a learned regime | 0 of 384 | 0% |
| Changing worlds that ever recalled wrongly | 0 of 384 | 0% |

A window is the 14 steps from a change. A correct recall means the stored regime's identity matched. It does not show how accurate the stored fit was.

## All 72 paired comparisons

▼ marks adverse (27) and ~ marks inconclusive (16). Everything else is a supported gain. Passive and frozen never probe, so losing to them on free time is certain by design.

| | All worlds | Changing | Stable | Reached | Late | Last three | Forecast | Free | Last free |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Adaptive − clock | +14.93 ± 0.37 | +6.88 ± 0.45 | +39.09 ± 0.42 | +7.32 ± 1.16 | −3.76 ± 0.45 ▼ | +0.24 ± 0.23 ~ | +37.60 ± 0.27 | −28.26 ± 0.26 ▼ | −66.92 ± 0.14 ▼ |
| Adaptive − full | +0.92 ± 0.21 | +1.23 ± 0.27 | +0.00 ± 0.00 ~ | +5.37 ± 0.74 | +0.56 ± 0.19 | +1.40 ± 0.20 | −1.07 ± 0.33 ▼ | +9.98 ± 0.30 | +6.30 ± 0.13 |
| Adaptive − passive | −13.81 ± 0.38 ▼ | −18.41 ± 0.51 ▼ | +0.00 ± 0.00 ~ | −17.68 ± 1.02 ▼ | −24.27 ± 0.72 ▼ | −12.15 ± 0.54 ▼ | +7.79 ± 0.39 | −53.26 ± 0.26 ▼ | −86.31 ± 0.12 ▼ |
| Adaptive − frozen | +2.10 ± 0.29 | +2.80 ± 0.39 | +0.00 ± 0.00 ~ | +12.06 ± 1.22 | −5.07 ± 0.39 ▼ | −0.63 ± 0.31 ▼ | +57.00 ± 0.34 | −53.26 ± 0.26 ▼ | −86.31 ± 0.12 ▼ |
| Memory − adaptive | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ |
| Memory − passive | −13.81 ± 0.38 ▼ | −18.41 ± 0.51 ▼ | +0.00 ± 0.00 ~ | −17.68 ± 1.02 ▼ | −24.27 ± 0.72 ▼ | −12.15 ± 0.54 ▼ | +7.79 ± 0.39 | −53.26 ± 0.26 ▼ | −86.31 ± 0.12 ▼ |
| Memory − full | +0.92 ± 0.21 | +1.23 ± 0.27 | +0.00 ± 0.00 ~ | +5.37 ± 0.74 | +0.56 ± 0.19 | +1.40 ± 0.20 | −1.07 ± 0.33 ▼ | +9.98 ± 0.30 | +6.30 ± 0.13 |
| Memory − frozen | +2.10 ± 0.29 | +2.80 ± 0.39 | +0.00 ± 0.00 ~ | +12.06 ± 1.22 | −5.07 ± 0.39 ▼ | −0.63 ± 0.31 ▼ | +57.00 ± 0.34 | −53.26 ± 0.26 ▼ | −86.31 ± 0.12 ▼ |

## Run

| | |
|---|---|
| Status | complete, 16 of 16 blocks, 512 worlds |
| Reviewed code | `0056c069b75333095ac8aa23f6478eed0c4dc9de` |
| Tests | All 35 passed, none skipped, including CUDA. One test run was shared by 014–018, as requested |
| CPU and CUDA smoke comparison | 1,922,500 planning costs identical, reference digest matched |
| CPU replay after the run | **All 16 blocks matched.** Every score was identical and the saved model was reproduced exactly, with no use of the allowed tolerances |
| Timing block | 1.17 s, 27.4 worlds per second |
| Time | 25.6 s from the start of smoke, 31 s estimated for the full stage |
| Initial fitting, CPU | 2.86 s |
| Vision in flight, CPU | 1.71 s |
| Online learning, CPU | 4.35 s |
| Planning, CUDA, including transfers | 6.27 s, 30% of the time |
| Simulation, rendering and scoring, CPU | 4.30 s |
| All blocks | 20.59 s wall, 20.58 s CPU, 24.9 worlds per second |
| Peak memory | 26 MiB CUDA reserved, 814 MiB host |

The replay ran on the same machine and libraries, so a replay elsewhere is still worthwhile.

## Limits

- The world changes in ways the learner's model can represent. This does not test discovering a new kind of physics.
- The regimes and their return pattern were engineered for these studies, and the images are synthetic.
- The rules for when to probe and when to recall were set by hand, not learned.
- No correction was made for multiple comparisons.
