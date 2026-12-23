# 017 · Do familiar motors fool the memory?

**Supported.** The memory was almost never fooled by regimes with familiar motors but different physics. It hardly recalled anything here, which is the right behavior, so it also gave no benefit. Passive learning was clearly better.

| Evidence fixed before the run | Result | Outcome |
|---|---:|---|
| Last three windows with a wrong recall, at most 5% | 1 of 1,152 (0.09%) | Met |
| Changing worlds that ever recalled wrongly, at most 10% | 1 of 384 (0.26%) | Met |
| Changed worlds on target, memory minus adaptive | +0.03 ± 0.03 | |
| The same gain minus two standard errors, above −3 | −0.03 | Met |
| Positive control from [016](../016-regime-memory/report.md): correct recall in the last three windows, at least 50% | 95.40% | Met |
| Positive control from 016: ever recalled a learned regime, at least 50% | 98.70% | Met |
| Reported separately: changed worlds on target, memory over passive | −12.86 ± 0.45 | **Adverse** |

Gains are percentage points, ± one paired block standard error over 16 blocks. Supported means above two standard errors, adverse means below minus two.

Pattern in changing worlds: A B C D E F, where D, E and F reuse the motors of B, A and C with different physics. Each world is one flight of 128 commands with four goals, and every probe uses up a command. A quarter of the worlds are stable controls.

[Summary](summary.json) · [Smoke](smoke.json) · [Saved model](model.json) · [Request](../../requests/017-false-recall.md) · [Design](../../binary/PATROL.md)

## What to notice

- The memory made 1 recall in 1,920 change windows, and it was wrong. Memory and adaptive were otherwise nearly identical.
- In the last three windows, never relearning beat adaptive, −12.13 ± 0.87 for adaptive. Adaptive spent most of that time probing.

## Time at the goal

On target means within one pixel of the current goal, counting steps spent probing.

| Pilot | All worlds | Changing | Stable | Within half a pixel | Targets reached | On target at the deadline |
|---|---:|---:|---:|---:|---:|---:|
| Frozen: never relearns | 31.09% | 16.52% | 74.80% | 17.17% | 69.04% | 44.09% |
| Clock: probes on a fixed schedule | 14.50% | 7.60% | 35.21% | 7.48% | 62.99% | 40.04% |
| Full: 16 probes after a surprise | 27.56% | 11.81% | 74.80% | 15.73% | 63.77% | 32.91% |
| Passive: learns from ordinary flying | 41.78% | 30.78% | 74.80% | 23.81% | 90.14% | 73.24% |
| Adaptive: probes until confident | 32.12% | 17.89% | 74.80% | 18.24% | 73.19% | 50.88% |
| Memory: adaptive plus recall | 32.14% | 17.92% | 74.80% | 18.25% | 73.24% | 50.93% |

## Recovering after a change

| Pilot | On target, steps 0–5 | Steps 8–13 | Last three changes, steps 0–13 | Alarm within 4 steps | Stable worlds with an alarm |
|---|---:|---:|---:|---:|---:|
| Frozen: never relearns | 9.83% | 15.28% | 14.61% | 0% | 0% |
| Clock: probes on a fixed schedule | 1.32% | 3.02% | 1.15% | 0% | 0% |
| Full: 16 probes after a surprise | 7.77% | 1.29% | 1.72% | 93.12% | 0% |
| Passive: learns from ordinary flying | 12.29% | 27.86% | 17.75% | 87.14% | 0% |
| Adaptive: probes until confident | 9.05% | 9.88% | 2.49% | 88.33% | 0% |
| Memory: adaptive plus recall | 9.05% | 9.90% | 2.50% | 88.33% | 0% |

Frozen and clock have no alarm. Low scores soon after a change partly reflect probing in progress.

## Learning and its cost

Changing worlds only. Forecasts are next-step predictions within a quarter pixel. Free time is the share of commands not spent on probes.

| Pilot | Forecasts | Free time | Free, last three changes | Tracked within 1 pixel | Tracking spot check |
|---|---:|---:|---:|---:|---:|
| Frozen: never relearns | 23.29% | 100% | 100% | 100% | 100% |
| Clock: probes on a fixed schedule | 30.40% | 75.00% | 74.33% | 100% | 100% |
| Full: 16 probes after a surprise | 75.82% | 37.47% | 8.33% | 100% | 100% |
| Passive: learns from ordinary flying | 65.34% | 100% | 100% | 100% | 100% |
| Adaptive: probes until confident | 74.93% | 54.32% | 14.35% | 100% | 100% |
| Memory: adaptive plus recall | 74.93% | 54.34% | 14.40% | 100% | 100% |

## Memory audit

| | Count | Share |
|---|---:|---:|
| Change windows with any recall | 1 of 1,920 | 0.05% |
| With a correct recall | 0 of 1,920 | 0% |
| With a correct recall of a learned regime | 0 of 1,920 | 0% |
| With a wrong recall | 1 of 1,920 | 0.05% |
| Last three windows with any recall | 1 of 1,152 | 0.09% |
| Last three with a correct recall | 0 of 1,152 | 0% |
| Last three with a wrong recall | 1 of 1,152 | 0.09% |
| Changing worlds that ever recalled a learned regime | 0 of 384 | 0% |
| Changing worlds that ever recalled wrongly | 1 of 384 | 0.26% |

A window is the 14 steps from a change. A correct recall means the stored regime's identity matched. It does not show how accurate the stored fit was.

## All 72 paired comparisons

▼ marks adverse (26) and ~ marks inconclusive (15). Everything else is a supported gain. Passive and frozen never probe, so losing to them on free time is certain by design.

| | All worlds | Changing | Stable | Reached | Late | Last three | Forecast | Free | Last free |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Adaptive − clock | +17.62 ± 0.27 | +10.29 ± 0.34 | +39.60 ± 0.36 | +10.21 ± 0.84 | +6.86 ± 0.49 | +1.33 ± 0.19 | +44.54 ± 0.43 | −20.68 ± 0.21 ▼ | −59.98 ± 0.30 ▼ |
| Adaptive − full | +4.56 ± 0.25 | +6.08 ± 0.34 | +0.00 ± 0.00 ~ | +9.42 ± 1.34 | +8.59 ± 0.44 | +0.77 ± 0.23 | −0.89 ± 0.36 ▼ | +16.85 ± 0.22 | +6.02 ± 0.17 |
| Adaptive − passive | −9.66 ± 0.34 ▼ | −12.89 ± 0.45 ▼ | +0.00 ± 0.00 ~ | −16.94 ± 0.80 ▼ | −17.99 ± 0.99 ▼ | −15.27 ± 0.60 ▼ | +9.60 ± 0.33 | −45.68 ± 0.21 ▼ | −85.65 ± 0.18 ▼ |
| Adaptive − frozen | +1.03 ± 0.36 | +1.37 ± 0.48 | +0.00 ± 0.00 ~ | +4.15 ± 1.08 | −5.40 ± 0.70 ▼ | −12.13 ± 0.87 ▼ | +51.64 ± 0.21 | −45.68 ± 0.21 ▼ | −85.65 ± 0.18 ▼ |
| Memory − adaptive | +0.02 ± 0.02 ~ | +0.03 ± 0.03 ~ | +0.00 ± 0.00 ~ | +0.05 ± 0.05 ~ | +0.03 ± 0.03 ~ | +0.02 ± 0.02 ~ | +0.00 ± 0.00 ~ | +0.02 ± 0.02 ~ | +0.05 ± 0.05 ~ |
| Memory − passive | −9.65 ± 0.33 ▼ | −12.86 ± 0.45 ▼ | +0.00 ± 0.00 ~ | −16.89 ± 0.79 ▼ | −17.96 ± 0.99 ▼ | −15.25 ± 0.59 ▼ | +9.60 ± 0.33 | −45.66 ± 0.22 ▼ | −85.60 ± 0.20 ▼ |
| Memory − full | +4.58 ± 0.26 | +6.11 ± 0.34 | +0.00 ± 0.00 ~ | +9.47 ± 1.34 | +8.61 ± 0.45 | +0.79 ± 0.23 | −0.88 ± 0.36 ▼ | +16.86 ± 0.22 | +6.07 ± 0.19 |
| Memory − frozen | +1.05 ± 0.36 | +1.40 ± 0.48 | +0.00 ± 0.00 ~ | +4.20 ± 1.08 | −5.37 ± 0.71 ▼ | −12.11 ± 0.86 ▼ | +51.64 ± 0.21 | −45.66 ± 0.22 ▼ | −85.60 ± 0.20 ▼ |

## Run

| | |
|---|---|
| Status | complete, 16 of 16 blocks, 512 worlds |
| Reviewed code | `0056c069b75333095ac8aa23f6478eed0c4dc9de` |
| Tests | All 35 passed, none skipped, including CUDA. One test run was shared by 014–018, as requested |
| CPU and CUDA smoke comparison | 1,922,500 planning costs identical, reference digest matched |
| CPU replay after the run | **All 16 blocks matched.** Every score was identical and the saved model was reproduced exactly, with no use of the allowed tolerances |
| Timing block | 1.13 s, 28.4 worlds per second |
| Time | 25.0 s from the start of smoke, 30 s estimated for the full stage |
| Initial fitting, CPU | 2.85 s |
| Vision in flight, CPU | 1.73 s |
| Online learning, CPU | 3.99 s |
| Planning, CUDA, including transfers | 6.10 s, 31% of the time |
| Simulation, rendering and scoring, CPU | 4.26 s |
| All blocks | 19.98 s wall, 19.98 s CPU, 25.6 worlds per second |
| Peak memory | 26 MiB CUDA reserved, 814 MiB host |

The replay ran on the same machine and libraries, so a replay elsewhere is still worthwhile.

## Limits

- The world changes in ways the learner's model can represent. This does not test discovering a new kind of physics.
- The regimes and their return pattern were engineered for these studies, and the images are synthetic.
- The rules for when to probe and when to recall were set by hand, not learned.
- No correction was made for multiple comparisons.
