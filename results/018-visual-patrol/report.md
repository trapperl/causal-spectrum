# 018 · Does memory survive a new view, changed appearance and missing frames?

**Supported.** Recall still worked with a moved camera, changed appearance and missing frames, and memory again beat passive learning.

| Evidence fixed before the run | Result | Outcome |
|---|---:|---|
| Changed worlds on target, memory over adaptive | +13.92 ± 0.31 | Supported |
| Last three windows on target, memory over adaptive | +16.41 ± 0.61 | Supported |
| Forecasts, memory over frozen | +33.66 ± 0.67 | Supported |
| Hidden frames tracked within one pixel by memory, at least 70% | 82.91% | Met |
| Reported separately: changed worlds on target, memory over passive | +4.02 ± 0.64 | Supported |
| Reported separately: last three windows with a wrong recall | 3 of 1,152 (0.26%) | |

Gains are percentage points, ± one paired block standard error over 16 blocks. Supported means above two standard errors, adverse means below minus two.

Pattern in changing worlds: A B C B A B, with camera moves, altered brightness and width, and eight hidden frames per changing world. Each world is one flight of 128 commands with four goals, and every probe uses up a command. A quarter of the worlds are stable controls.

[Summary](summary.json) · [Smoke](smoke.json) · [Saved model](model.json) · [Request](../../requests/018-visual-patrol.md) · [Design](../../binary/PATROL.md)

## What to notice

- Memory did not help with the hidden frames themselves. It tracked 82.91% against 82.68% for adaptive. Its gain came from recognizing returned regimes.
- Memory and passive reached about as many targets, +0.39 ± 0.64, which is inconclusive.
- Recall used motion evidence only. The camera and appearance were worked out afresh in each frame.

## Time at the goal

On target means within one pixel of the current goal, counting steps spent probing.

| Pilot | All worlds | Changing | Stable | Within half a pixel | Targets reached | On target at the deadline |
|---|---:|---:|---:|---:|---:|---:|
| Frozen: never relearns | 31.33% | 16.87% | 74.73% | 18.45% | 69.87% | 44.29% |
| Clock: probes on a fixed schedule | 16.42% | 9.99% | 35.71% | 8.27% | 70.90% | 44.09% |
| Full: 16 probes after a surprise | 28.01% | 12.44% | 74.73% | 16.35% | 67.72% | 37.45% |
| Passive: learns from ordinary flying | 40.95% | 29.69% | 74.73% | 23.13% | 88.72% | 66.36% |
| Adaptive: probes until confident | 33.52% | 19.79% | 74.73% | 19.29% | 77.88% | 51.46% |
| Memory: adaptive plus recall | 43.96% | 33.71% | 74.73% | 25.54% | 89.11% | 68.85% |

## Recovering after a change

| Pilot | On target, steps 0–5 | Steps 8–13 | Last three changes, steps 0–13 | Alarm within 4 steps | Stable worlds with an alarm |
|---|---:|---:|---:|---:|---:|
| Frozen: never relearns | 9.39% | 19.66% | 18.35% | 0% | 0% |
| Clock: probes on a fixed schedule | 2.34% | 3.07% | 2.48% | 0% | 0% |
| Full: 16 probes after a surprise | 8.58% | 1.36% | 2.42% | 84.43% | 0% |
| Passive: learns from ordinary flying | 12.04% | 21.95% | 15.58% | 76.77% | 0% |
| Adaptive: probes until confident | 10.21% | 9.90% | 5.77% | 85.78% | 0% |
| Memory: adaptive plus recall | 13.17% | 28.57% | 22.18% | 87.55% | 0% |

Frozen and clock have no alarm. Low scores soon after a change partly reflect probing in progress.

## Learning and its cost

Changing worlds only. Forecasts are next-step predictions within a quarter pixel. Free time is the share of commands not spent on probes.

| Pilot | Forecasts | Free time | Free, last three changes | Tracked within 1 pixel | Hidden frames tracked |
|---|---:|---:|---:|---:|---:|
| Frozen: never relearns | 38.63% | 100% | 100% | 96.66% | 46.52% |
| Clock: probes on a fixed schedule | 26.87% | 75.00% | 75.20% | 97.08% | 53.35% |
| Full: 16 probes after a surprise | 62.44% | 37.33% | 13.44% | 98.87% | 82.00% |
| Passive: learns from ordinary flying | 55.09% | 100% | 100% | 98.52% | 76.27% |
| Adaptive: probes until confident | 63.21% | 51.55% | 22.62% | 98.92% | 82.68% |
| Memory: adaptive plus recall | 72.29% | 70.89% | 63.70% | 98.93% | 82.91% |

## Memory audit

| | Count | Share |
|---|---:|---:|
| Change windows with any recall | 1,053 of 1,920 | 54.84% |
| With a correct recall | 1,051 of 1,920 | 54.74% |
| With a correct recall of a learned regime | 695 of 1,920 | 36.20% |
| With a wrong recall | 3 of 1,920 | 0.16% |
| Last three windows with any recall | 1,053 of 1,152 | 91.41% |
| Last three with a correct recall | 1,051 of 1,152 | 91.23% |
| Last three with a wrong recall | 3 of 1,152 | 0.26% |
| Changing worlds that ever recalled a learned regime | 366 of 384 | 95.31% |
| Changing worlds that ever recalled wrongly | 2 of 384 | 0.52% |

A window is the 14 steps from a change. A correct recall means the stored regime's identity matched. It does not show how accurate the stored fit was.

## All 72 paired comparisons

▼ marks adverse (17) and ~ marks inconclusive (9). Everything else is a supported gain. Passive and frozen never probe, so losing to them on free time is certain by design.

| | All worlds | Changing | Stable | Reached | Late | Last three | Forecast | Free | Last free |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Adaptive − clock | +17.10 ± 0.30 | +9.79 ± 0.38 | +39.03 ± 0.38 | +6.98 ± 1.15 | +6.82 ± 0.60 | +3.29 ± 0.39 | +36.34 ± 0.57 | −23.45 ± 0.28 ▼ | −52.59 ± 0.41 ▼ |
| Adaptive − full | +5.51 ± 0.24 | +7.35 ± 0.32 | +0.00 ± 0.00 ~ | +10.16 ± 0.81 | +8.53 ± 0.61 | +3.35 ± 0.45 | +0.77 ± 0.51 ~ | +14.23 ± 0.30 | +9.18 ± 0.60 |
| Adaptive − passive | −7.43 ± 0.42 ▼ | −9.90 ± 0.56 ▼ | +0.00 ± 0.00 ~ | −10.84 ± 0.74 ▼ | −12.06 ± 1.06 ▼ | −9.80 ± 0.73 ▼ | +8.12 ± 0.70 | −48.45 ± 0.28 ▼ | −77.38 ± 0.42 ▼ |
| Adaptive − frozen | +2.19 ± 0.23 | +2.92 ± 0.30 | +0.00 ± 0.00 ~ | +8.01 ± 0.81 | −9.77 ± 0.71 ▼ | −12.58 ± 0.47 ▼ | +24.58 ± 0.72 | −48.45 ± 0.28 ▼ | −77.38 ± 0.42 ▼ |
| Memory − adaptive | +10.44 ± 0.23 | +13.92 ± 0.31 | +0.00 ± 0.00 ~ | +11.23 ± 0.62 | +18.67 ± 0.53 | +16.41 ± 0.61 | +9.08 ± 0.35 | +19.33 ± 0.23 | +41.08 ± 0.55 |
| Memory − passive | +3.01 ± 0.48 | +4.02 ± 0.64 | +0.00 ± 0.00 ~ | +0.39 ± 0.64 ~ | +6.61 ± 1.29 | +6.60 ± 0.97 | +17.20 ± 0.59 | −29.11 ± 0.28 ▼ | −36.30 ± 0.36 ▼ |
| Memory − full | +15.95 ± 0.28 | +21.27 ± 0.37 | +0.00 ± 0.00 ~ | +21.39 ± 0.77 | +27.20 ± 0.77 | +19.76 ± 0.64 | +9.85 ± 0.51 | +33.56 ± 0.31 | +50.26 ± 0.65 |
| Memory − frozen | +12.63 ± 0.32 | +16.84 ± 0.42 | +0.00 ± 0.00 ~ | +19.24 ± 0.59 | +8.91 ± 0.89 | +3.83 ± 0.81 | +33.66 ± 0.67 | −29.11 ± 0.28 ▼ | −36.30 ± 0.36 ▼ |

## Run

| | |
|---|---|
| Status | complete, 16 of 16 blocks, 512 worlds |
| Reviewed code | `0056c069b75333095ac8aa23f6478eed0c4dc9de` |
| Tests | All 35 passed, none skipped, including CUDA. One test run was shared by 014–018, as requested |
| CPU and CUDA smoke comparison | 1,922,500 planning costs identical, reference digest matched |
| CPU replay after the run | **All 16 blocks matched.** Every score was identical and the saved model was reproduced exactly, with no use of the allowed tolerances |
| Timing block | 2.62 s, 12.2 worlds per second |
| Time | 52.2 s from the start of smoke, 59 s estimated for the full stage |
| Initial fitting, CPU | 2.88 s |
| Vision in flight, CPU | 22.02 s |
| Online learning, CPU | 3.96 s |
| Planning, CUDA, including transfers | 7.60 s, 17% of the time |
| Simulation, rendering and scoring, CPU | 8.04 s |
| All blocks | 45.57 s wall, 45.58 s CPU, 11.2 worlds per second |
| Peak memory | 26 MiB CUDA reserved, 815 MiB host |

The replay ran on the same machine and libraries, so a replay elsewhere is still worthwhile.

## Limits

- The world changes in ways the learner's model can represent. This does not test discovering a new kind of physics.
- The regimes and their return pattern were engineered for these studies, and the images are synthetic.
- The rules for when to probe and when to recall were set by hand, not learned.
- No correction was made for multiple comparisons.
