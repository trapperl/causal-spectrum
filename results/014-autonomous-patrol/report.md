# 014 · When should a pilot stop to learn?

**Supported, but learning without stopping was much better.** Reacting to surprises beat both a fixed schedule and never relearning. Yet the passive pilot, which kept flying to its goal and learned from ordinary commands, was on target far more often than the one that stopped to probe.

| Evidence fixed before the run | Result | Outcome |
|---|---:|---|
| Changed worlds on target, adaptive over clock | +26.51 ± 0.41 | Supported |
| Changed worlds on target, adaptive over frozen | +11.20 ± 0.39 | Supported |
| Stable worlds with an alarm, at most 5% | 1 of 128 (0.78%) | Met |
| Reported separately: adaptive over passive | −17.88 ± 0.43 | **Adverse** |

Gains are percentage points, ± one paired block standard error over 16 blocks. Supported means above two standard errors, adverse means below minus two.

Pattern in changing worlds: A B C A. Each world is one flight of 128 commands with four goals, and every probe uses up a command. A quarter of the worlds are stable controls.

[Summary](summary.json) · [Smoke](smoke.json) · [Saved model](model.json) · [Request](../../requests/014-autonomous-patrol.md) · [Design](../../binary/PATROL.md)

## What to notice

- Only one of the three changes is a return to an earlier regime, so recall could rarely help. Memory still gained +7.96 ± 0.38 over adaptive in changing worlds, but trailed passive by 9.92 ± 0.33.
- All four pilots that react to surprises had an alarm in exactly one of the 128 stable worlds.

## Time at the goal

On target means within one pixel of the current goal, counting steps spent probing.

| Pilot | All worlds | Changing | Stable | Within half a pixel | Targets reached | On target at the deadline |
|---|---:|---:|---:|---:|---:|---:|
| Frozen: never relearns | 41.47% | 30.41% | 74.66% | 24.72% | 75.34% | 54.64% |
| Clock: probes on a fixed schedule | 20.14% | 15.09% | 35.28% | 9.90% | 89.16% | 58.40% |
| Full: 16 probes after a surprise | 46.41% | 37.03% | 74.55% | 27.32% | 95.90% | 45.75% |
| Passive: learns from ordinary flying | 63.28% | 59.48% | 74.66% | 36.91% | 99.85% | 80.91% |
| Adaptive: probes until confident | 49.84% | 41.61% | 74.55% | 28.84% | 95.07% | 54.39% |
| Memory: adaptive plus recall | 55.81% | 49.56% | 74.55% | 32.73% | 97.17% | 62.65% |

## Recovering after a change

| Pilot | On target, steps 0–5 | Steps 8–13 | Last three changes, steps 0–13 | Alarm within 4 steps | Stable worlds with an alarm |
|---|---:|---:|---:|---:|---:|
| Frozen: never relearns | 14.77% | 14.12% | 14.44% | 0% | 0% |
| Clock: probes on a fixed schedule | 12.43% | 11.00% | 11.80% | 0% | 0% |
| Full: 16 probes after a surprise | 25.71% | 1.20% | 12.08% | 91.84% | 0.78% |
| Passive: learns from ordinary flying | 48.51% | 36.46% | 41.85% | 90.71% | 0.78% |
| Adaptive: probes until confident | 26.88% | 13.01% | 18.29% | 89.93% | 0.78% |
| Memory: adaptive plus recall | 27.03% | 19.47% | 21.45% | 89.93% | 0.78% |

Frozen and clock have no alarm. Low scores soon after a change partly reflect probing in progress.

## Learning and its cost

Changing worlds only. Forecasts are next-step predictions within a quarter pixel. Free time is the share of commands not spent on probes.

| Pilot | Forecasts | Free time | Free, last three changes | Tracked within 1 pixel | Tracking spot check |
|---|---:|---:|---:|---:|---:|
| Frozen: never relearns | 49.49% | 100% | 100% | 100% | 100% |
| Clock: probes on a fixed schedule | 39.99% | 75.00% | 90.83% | 100% | 100% |
| Full: 16 probes after a surprise | 87.94% | 61.86% | 13.82% | 100% | 100% |
| Passive: learns from ordinary flying | 86.22% | 100% | 100% | 100% | 100% |
| Adaptive: probes until confident | 86.65% | 71.43% | 32.45% | 100% | 100% |
| Memory: adaptive plus recall | 88.88% | 80.81% | 49.78% | 100% | 100% |

## Memory audit

| | Count | Share |
|---|---:|---:|
| Change windows with any recall | 378 of 1,152 | 32.81% |
| With a correct recall | 378 of 1,152 | 32.81% |
| With a correct recall of a learned regime | 0 of 1,152 | 0% |
| With a wrong recall | 0 of 1,152 | 0% |
| Last three windows with any recall | 378 of 1,152 | 32.81% |
| Last three with a correct recall | 378 of 1,152 | 32.81% |
| Last three with a wrong recall | 0 of 1,152 | 0% |
| Changing worlds that ever recalled a learned regime | 0 of 384 | 0% |
| Changing worlds that ever recalled wrongly | 0 of 384 | 0% |

A window is the 14 steps from a change. A correct recall means the stored regime's identity matched. It does not show how accurate the stored fit was.

## All 72 paired comparisons

▼ marks adverse (22) and ~ marks inconclusive (10). Everything else is a supported gain. Passive and frozen never probe, so losing to them on free time is certain by design.

| | All worlds | Changing | Stable | Reached | Late | Last three | Forecast | Free | Last free |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Adaptive − clock | +29.70 ± 0.32 | +26.51 ± 0.41 | +39.27 ± 0.46 | +5.91 ± 0.78 | +2.01 ± 1.05 ~ | +6.49 ± 0.70 | +46.66 ± 0.52 | −3.57 ± 0.33 ▼ | −58.38 ± 0.42 ▼ |
| Adaptive − full | +3.43 ± 0.32 | +4.58 ± 0.43 | −0.01 ± 0.01 ~ | −0.83 ± 0.41 ▼ | +11.81 ± 0.99 | +6.21 ± 0.53 | −1.29 ± 0.21 ▼ | +9.58 ± 0.38 | +18.63 ± 0.55 |
| Adaptive − passive | −13.43 ± 0.32 ▼ | −17.88 ± 0.43 ▼ | −0.11 ± 0.11 ~ | −4.79 ± 0.46 ▼ | −23.45 ± 1.53 ▼ | −23.56 ± 0.87 ▼ | +0.43 ± 0.24 ~ | −28.57 ± 0.33 ▼ | −67.55 ± 0.36 ▼ |
| Adaptive − frozen | +8.37 ± 0.29 | +11.20 ± 0.39 | −0.11 ± 0.11 ~ | +19.73 ± 0.80 | −1.11 ± 0.97 ~ | +3.85 ± 0.55 | +37.17 ± 0.45 | −28.57 ± 0.33 ▼ | −67.55 ± 0.36 ▼ |
| Memory − adaptive | +5.97 ± 0.29 | +7.96 ± 0.38 | +0.00 ± 0.00 ~ | +2.10 ± 0.38 | +6.47 ± 0.41 | +3.16 ± 0.20 | +2.23 ± 0.14 | +9.38 ± 0.31 | +17.34 ± 0.23 |
| Memory − passive | −7.47 ± 0.25 ▼ | −9.92 ± 0.33 ▼ | −0.11 ± 0.11 ~ | −2.69 ± 0.26 ▼ | −16.98 ± 1.67 ▼ | −20.40 ± 0.95 ▼ | +2.66 ± 0.20 | −19.19 ± 0.19 ▼ | −50.22 ± 0.40 ▼ |
| Memory − full | +9.40 ± 0.31 | +12.53 ± 0.41 | −0.01 ± 0.01 ~ | +1.27 ± 0.38 | +18.27 ± 1.23 | +9.37 ± 0.64 | +0.94 ± 0.17 | +18.96 ± 0.24 | +35.96 ± 0.60 |
| Memory − frozen | +14.34 ± 0.24 | +19.15 ± 0.31 | −0.11 ± 0.11 ~ | +21.83 ± 0.70 | +5.35 ± 1.16 | +7.01 ± 0.67 | +39.39 ± 0.40 | −19.19 ± 0.19 ▼ | −50.22 ± 0.40 ▼ |

## Run

| | |
|---|---|
| Status | complete, 16 of 16 blocks, 512 worlds |
| Reviewed code | `0056c069b75333095ac8aa23f6478eed0c4dc9de` |
| Tests | All 35 passed, none skipped, including CUDA. One test run was shared by 014–018, as requested |
| CPU and CUDA smoke comparison | 1,922,500 planning costs identical, reference digest matched |
| CPU replay after the run | **All 16 blocks matched.** Every score was identical and the saved model was reproduced exactly, with no use of the allowed tolerances |
| Timing block | 1.07 s, 29.8 worlds per second |
| Time | 23.9 s from the start of smoke, 29 s estimated for the full stage |
| Initial fitting, CPU | 2.85 s |
| Vision in flight, CPU | 1.72 s |
| Online learning, CPU | 2.95 s |
| Planning, CUDA, including transfers | 6.25 s, 33% of the time |
| Simulation, rendering and scoring, CPU | 4.29 s |
| All blocks | 19.11 s wall, 19.10 s CPU, 26.8 worlds per second |
| Peak memory | 26 MiB CUDA reserved, 815 MiB host |

The replay ran on the same machine and libraries, so a replay elsewhere is still worthwhile.

## Limits

- The world changes in ways the learner's model can represent. This does not test discovering a new kind of physics.
- The regimes and their return pattern were engineered for these studies, and the images are synthetic.
- The rules for when to probe and when to recall were set by hand, not learned.
- No correction was made for multiple comparisons.
