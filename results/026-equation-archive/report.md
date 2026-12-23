# 026 · Can a glider remember its old physics and reject a stale equation?

**Every planned check passed.** After one probe the learner recalled the right old equation in 89.65% of returning worlds, and its forecasts improved by 21.16 points over using only its four current equations. It seldom trusted an old equation that did harm.

**Recall is not free.** When the physics had changed slightly, occasional false recalls cost a little accuracy. Searching all eight equations at once was also slightly better on returning worlds.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| Was the archive filled? | All four early shapes covered, at least 12 of 16 blocks | 16 of 16 | Met |
| Does one probe recall the right physics? | Correct recalls on returning worlds, at least 80% | 918 of 1,024 (89.65%) | Met |
| | Forecasts on returning worlds, gate over active | +21.16 ± 1.83 | Supported |
| | Gate over cold | +38.28 ± 1.82 | Supported |
| | Gate over recent | +38.28 ± 1.82 | Supported |
| Does it reject stale equations? | Harmful recalls on changed worlds, probe 1, at most 10% | 41 of 1,024 (4.00%) | Met |
| | Fewer than forced | −53.52 ± 1.88 | Met |
| | Stronger test: after probe 2, at most 5% | 15 of 1,024 (1.46%) | Met |
| Is current knowledge preserved? | Within 3 points of active, current worlds | +0.00 ± 0.00, lower bound 0.00 | Met |
| | Within 3 points of active, unfamiliar worlds | +0.00 ± 0.00, lower bound 0.00 | Met |
| Does it match eight active equations? | Within 3 points of wide, all worlds | −0.27 ± 0.15, lower bound −0.57 | Met |
| | Within 3 points of wide, returning worlds | −1.12 ± 0.42, lower bound −1.95 | Met |
| Does memory improve movement? | Goals on returning worlds, gate over active | +2.83 ± 0.67 | Supported |
| | Gate over cold | +14.45 ± 1.62 | Supported |

Differences are percentage points, ± one paired block standard error over 16 blocks. Supported means above two standard errors, adverse means below minus two.

[Summary](summary.json) · [Smoke](smoke.json) · [Saved library](model.json) · [Request](../../requests/026-equation-archive.md) · [Design](../../binary/ARCHIVE.md)

## What to notice

- **Remembering helped precision more than reaching the target.** On returning worlds the gate landed within 0.025 pixel 77.05% of the time, against 56.45% for active. Within the easier 0.10 pixel, active already managed 94.92%.
- **Changed physics is the weak spot.** The gate recalled an old equation in 125 of 1,024 changed worlds after one probe, then dropped 85 of those after the second. Its forecasts there were still worse than active, −0.88 ± 0.17 after one probe and −0.43 ± 0.11 after two. After two probes, having no library was better still, −2.44 ± 0.28 for the gate.
- **Matching wide is not beating it.** The gate was within the three-point margin, but on returning worlds wide was better, −1.12 ± 0.42 for the gate. Over all worlds they could not be told apart. After two probes on changed worlds the gate was better, +1.88 ± 0.39.
- **The gate is a little too cautious on returning worlds.** Always recalling scored 79.69% there, against 74.72%. It failed badly everywhere else.
- **A correct recall can still hurt.** On returning worlds, 63 recalls cost at least 7 of 64 forecasts compared with active.
- **Nothing helped with unfamiliar physics.** Every version except forced scored 13.56%.

## The test

Each block learns from 256 worlds in eight groups of 32, each with its own response shape. The learner keeps four active equations. When a fifth arrives, the oldest unused one moves to an archive with a four-number signature. Learning then stops, and 256 new worlds are tested:

- **Returning:** the first four shapes, whose equations are now in the archive.
- **Changed:** those same shapes, altered slightly.
- **Current:** the last four shapes, still active.
- **Unfamiliar:** a shape never seen.

The gate uses the first probe to find the closest archived equation. It trusts that equation only if it explains the probe at least four times better than the active ones and fits within a set error. It considers one archived equation at a time, while wide considers all eight equations and every pair.

## Forecasts after one probe

Share of 64 other paths per world predicted within 0.025 pixel. Each group has 1,024 worlds.

| | All worlds | Returning | Changed | Current | Unfamiliar |
|---|---:|---:|---:|---:|---:|
| **Gate: recall if it fits** | 49.90% | 74.72% | 32.40% | 78.92% | 13.56% |
| Active: four current slots | 44.82% | 53.56% | 33.27% | 78.92% | 13.56% |
| Wide: all eight equations | 50.17% | 75.83% | 33.12% | 78.17% | 13.56% |
| Forced: always recall | 27.20% | 79.69% | 17.96% | 5.68% | 5.46% |
| Cold: no library | 30.02% | 36.44% | 33.46% | 36.63% | 13.56% |
| Recent: latest equation only | 32.74% | 36.44% | 33.45% | 47.53% | 13.56% |

## Forecasts after two probes

| | All worlds | Returning | Changed | Current | Unfamiliar |
|---|---:|---:|---:|---:|---:|
| **Gate: recall if it fits** | 66.65% | 83.58% | 49.64% | 85.85% | 47.54% |
| Active: four current slots | 62.85% | 67.95% | 50.06% | 85.85% | 47.54% |
| Wide: all eight equations | 66.44% | 84.98% | 47.76% | 85.47% | 47.54% |
| Forced: always recall | 29.43% | 87.18% | 18.87% | 5.83% | 5.85% |
| Cold: no library | 51.96% | 53.70% | 52.08% | 54.54% | 47.54% |
| Recent: latest equation only | 54.06% | 53.70% | 52.08% | 62.92% | 47.54% |

## Recall and rejection

| Worlds | Recalled, probe 1 | Recalled, probe 2 | Harmful, probe 1 | Harmful, probe 2 | Forced harmful, probe 1 | Forced harmful, probe 2 |
|---|---:|---:|---:|---:|---:|---:|
| Returning | 89.65% | 90.62% | 6.15% | 6.15% | 6.25% | 6.64% |
| Changed | 12.21% | 4.39% | 4.00% | 1.46% | 57.52% | 86.13% |
| Current | 0% | 0% | 0% | 0% | 99.71% | 99.90% |
| Unfamiliar | 0% | 0% | 0% | 0% | 33.01% | 99.12% |

A recall is harmful if it costs at least 7 of 64 forecasts compared with active. All of the gate's 918 first-probe recalls on returning worlds were the correct equation.

Number of worlds by when the gate recalled:

| Worlds | Neither probe | First only | Second only | Both |
|---|---:|---:|---:|---:|
| Returning | 45 | 51 | 61 | 867 |
| Changed | 894 | 85 | 5 | 40 |
| Current | 1,024 | 0 | 0 | 0 |
| Unfamiliar | 1,024 | 0 | 0 | 0 |

## Movement

The learner picks one four-press command after a single probe, with no correction on the way.

**Within 0.10 pixel of the target**

| | All worlds | Returning | Changed | Current | Unfamiliar |
|---|---:|---:|---:|---:|---:|
| **Gate: recall if it fits** | 79.42% | 97.75% | 83.50% | 99.41% | 37.01% |
| Active: four current slots | 78.74% | 94.92% | 83.59% | 99.41% | 37.01% |
| Wide: all eight equations | 79.88% | 98.44% | 84.77% | 99.32% | 37.01% |
| Forced: always recall | 48.36% | 99.80% | 60.74% | 18.65% | 14.26% |
| Cold: no library | 71.95% | 83.30% | 83.79% | 83.69% | 37.01% |
| Recent: latest equation only | 72.90% | 83.30% | 83.69% | 87.60% | 37.01% |

**Within 0.025 pixel**

| | All worlds | Returning | Changed | Current | Unfamiliar |
|---|---:|---:|---:|---:|---:|
| **Gate: recall if it fits** | 50.24% | 77.05% | 33.20% | 79.49% | 11.23% |
| Active: four current slots | 44.97% | 56.45% | 32.71% | 79.49% | 11.23% |
| Wide: all eight equations | 50.44% | 78.12% | 33.30% | 79.10% | 11.23% |
| Forced: always recall | 27.03% | 81.64% | 18.16% | 4.88% | 3.42% |
| Cold: no library | 29.03% | 36.33% | 31.54% | 37.01% | 11.23% |
| Recent: latest equation only | 31.52% | 36.33% | 31.54% | 46.97% | 11.23% |

## Learned equations, block zero

Here z is the filtered push, from −1 to 1, and the response is z plus a multiple of one or two of these.

| Number | Where | Equation |
|---:|---|---|
| 1 | Archived | (3.122 − 1.657z²)z(1 − z²) |
| 2 | Archived | (7.607 − 53.311z² + 107.976z⁴ − 60.462z⁶)z(1 − z²) / (1 + 2z²) |
| 3 | Archived | (2.823 − 42.044z² + 146.998z⁴ − 90.883z⁶)z(1 − z²) / (1 + 4z²) |
| 4 | Archived | (0.002 + 41.944z² − 195.439z⁴ + 322.081z⁶ − 246.695z⁸ + 75.564z¹⁰)z(1 − z²) |
| 5 | Active | (9.322 − 129.797z² + 485.189z⁴ − 769.727z⁶ + 602.357z⁸ − 195.250z¹⁰)z(1 − z²) |
| 6 | Active | (5.243 − 19.555z² + 20.548z⁴ − 7.239z⁶)z(1 − z²) |
| 7 | Active | (6.010 − 31.887z² + 34.894z⁴ − 12.158z⁶)z(1 − z²) |
| 8 | Active | (−5.597 + 63.442z² − 123.393z⁴ + 67.421z⁶)z(1 − z²) / (1 + 2z²) |

The four archived equations use 18 fitted parameters plus 16 signature numbers. Both banks were full in 16 of 16 and 16 of 16 blocks. Over 4,096 training worlds there were 64 additions, 64 replacements, 3,732 revisions, 61 rejected revisions and 175 with no change.

## All 118 paired comparisons

▼ marks a result significantly worse for the gate, ~ marks inconclusive, and the rest are significantly better.

**Forecasts, one probe**

| | Gate − active | Gate − wide | Gate − forced | Gate − cold | Gate − recent |
|---|---:|---:|---:|---:|---:|
| All worlds | +5.07 ± 0.46 | −0.27 ± 0.15 ~ | +22.70 ± 0.32 | +19.87 ± 0.31 | +17.15 ± 0.44 |
| Returning | +21.16 ± 1.83 | −1.12 ± 0.42 ▼ | −4.97 ± 0.38 ▼ | +38.28 ± 1.82 | +38.28 ± 1.82 |
| Changed | −0.88 ± 0.17 ▼ | −0.72 ± 0.46 ~ | +14.43 ± 0.83 | −1.06 ± 0.38 ▼ | −1.05 ± 0.38 ▼ |
| Current | +0.00 ± 0.00 ~ | +0.74 ± 0.18 | +73.24 ± 0.93 | +42.28 ± 1.44 | +31.39 ± 1.30 |
| Unfamiliar | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ | +8.10 ± 0.43 | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ |

**Forecasts, two probes**

| | Gate − active | Gate − wide | Gate − forced | Gate − cold | Gate − recent |
|---|---:|---:|---:|---:|---:|
| All worlds | +3.80 ± 0.46 | +0.22 ± 0.11 ~ | +37.22 ± 0.39 | +14.69 ± 0.31 | +12.59 ± 0.38 |
| Returning | +15.63 ± 1.83 | −1.40 ± 0.54 ▼ | −3.60 ± 0.54 ▼ | +29.88 ± 1.34 | +29.88 ± 1.34 |
| Changed | −0.43 ± 0.11 ▼ | +1.88 ± 0.39 | +30.76 ± 0.94 | −2.44 ± 0.28 ▼ | −2.44 ± 0.28 ▼ |
| Current | +0.00 ± 0.00 ~ | +0.38 ± 0.13 | +80.03 ± 0.82 | +31.32 ± 1.21 | +22.93 ± 1.02 |
| Unfamiliar | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ | +41.69 ± 0.51 | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ |

**Goals within 0.10**

| | Gate − active | Gate − wide | Gate − forced | Gate − cold | Gate − recent |
|---|---:|---:|---:|---:|---:|
| All worlds | +0.68 ± 0.24 | −0.46 ± 0.24 ~ | +31.05 ± 0.65 | +7.47 ± 0.39 | +6.52 ± 0.46 |
| Returning | +2.83 ± 0.67 | −0.68 ± 0.49 ~ | −2.05 ± 0.42 ▼ | +14.45 ± 1.62 | +14.45 ± 1.62 |
| Changed | −0.10 ± 0.39 ~ | −1.27 ± 0.67 ~ | +22.75 ± 1.58 | −0.29 ± 0.78 ~ | −0.20 ± 0.77 ~ |
| Current | +0.00 ± 0.00 ~ | +0.10 ± 0.27 ~ | +80.76 ± 1.24 | +15.72 ± 1.48 | +11.82 ± 1.28 |
| Unfamiliar | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ | +22.75 ± 1.50 | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ |

**Goals within 0.025**

| | Gate − active | Gate − wide | Gate − forced | Gate − cold | Gate − recent |
|---|---:|---:|---:|---:|---:|
| All worlds | +5.27 ± 0.74 | −0.20 ± 0.31 ~ | +23.22 ± 0.69 | +21.22 ± 0.61 | +18.73 ± 0.65 |
| Returning | +20.61 ± 2.60 | −1.07 ± 0.68 ~ | −4.59 ± 0.61 ▼ | +40.72 ± 1.88 | +40.72 ± 1.88 |
| Changed | +0.49 ± 0.62 ~ | −0.10 ± 1.39 ~ | +15.04 ± 2.01 | +1.66 ± 1.02 ~ | +1.66 ± 1.02 ~ |
| Current | +0.00 ± 0.00 ~ | +0.39 ± 0.33 ~ | +74.61 ± 1.91 | +42.48 ± 2.67 | +32.52 ± 2.17 |
| Unfamiliar | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ | +7.81 ± 1.17 | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ |

**Recall decisions.** For harmful recalls, and for recalls outside returning worlds, fewer is counted as better.

| Gate minus forced | Probe 1 | Probe 2 |
|---|---:|---:|
| Correct recalls, returning | −10.35 ± 0.70 ▼ | −9.38 ± 1.09 ▼ |
| Recalls, returning | −10.35 ± 0.70 ▼ | −9.38 ± 1.09 ▼ |
| Recalls, changed | −87.79 ± 1.29 | −95.61 ± 0.74 |
| Recalls, current | −100.00 ± 0.00 | −100.00 ± 0.00 |
| Recalls, unfamiliar | −100.00 ± 0.00 | −100.00 ± 0.00 |
| Harmful recalls, returning | −0.10 ± 0.10 ~ | −0.49 ± 0.24 |
| Harmful recalls, changed | −53.52 ± 1.88 | −84.67 ± 1.52 |
| Harmful recalls, current | −99.71 ± 0.16 | −99.90 ± 0.10 |
| Harmful recalls, unfamiliar | −33.01 ± 2.20 | −99.12 ± 0.32 |

## Run

| | |
|---|---|
| Status | complete, 16 of 16 blocks, 4,096 training and 4,096 test worlds |
| Reviewed code | `757a444d3a04435a8e33ac1c0187bcbd0f56a165` |
| Tests | All 38 passed, none skipped, including CUDA |
| CPU and CUDA smoke comparison | 110,000 integer costs identical, reference digest matched |
| CPU replay after the run | **All 16 blocks matched.** Every score was identical and the saved library was reproduced exactly, with no use of the allowed tolerances |
| Timing block | 0.47 s, 539 training worlds per second |
| Time | 11.2 s from the start of smoke, 18 s estimated for the full stage |
| Fitting and inference, CPU | 5.10 s |
| Planning, CUDA, including transfers | 0.31 s, 4% of the time |
| Simulation, rendering and scoring, CPU | 2.08 s |
| All blocks | 7.49 s wall, 7.49 s CPU, 547 training worlds per second, each with one test world |
| Peak memory | 176 MiB CUDA reserved, 852 MiB host |

The replay ran on the same machine and libraries, so a replay elsewhere is still worthwhile. Lookup time was not measured separately, so this does not show that the gate is faster than wide.

## Limits

- **The archive was exactly big enough.** Eight shapes were taught and there was room for eight equations. A longer history would force old ones out.
- People chose the form of the equations and the rules and cutoffs for recall.
- The learner was told the push filter, that the response is symmetric, and its value at full push.
- Everything is one-dimensional motion in simple simulated images. No correction was made for multiple comparisons.
