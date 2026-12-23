# 032 · When should a joint controller use memory?

**The planned checks passed.** On returning arms, memory raised goals from 79.00% to 92.19%. On changed arms the gate almost always ignored outdated memories, though it was still slightly worse than having no memory.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| Does memory help on returning arms? | Goals, gate over cold | +13.18 ± 0.96 | Supported |
|  | Forecasts, gate over cold | +22.80 ± 0.85 | Supported |
| Does it avoid outdated memories? | Fewer harmful choices on changed arms than forced | −34.96 ± 1.40 | Supported |
| What does the gate cost on changed arms? (reported, not required) | Goals, gate over cold | −0.59 ± 0.28 | **Adverse** |
|  | Forecasts, gate over cold | −0.89 ± 0.18 | **Adverse** |

Differences are percentage points, ± one paired standard error over 16 blocks. Supported means better by more than two standard errors, adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Example model](model.json) · [Request](../../requests/032-joint-memory.md) · [Design](../../binary/BATCH-ARM.md)

## What to notice

- **Harm was rare.** The gate used a memory on 54 of 1,024 changed arms, and lost a goal that cold would have reached on 6. Always recalling lost 364.
- **Memory paid off overall.** Across all arms, the gate reached 6.30 points more goals than cold.
- **The gate is a little cautious.** It declined 85 of 1,024 returning arms. Always recalling was better there, −1.66 ± 0.50 for the gate.
- **The harder problem is a new arm.** On changed arms the gate reached 83.01% of goals, against 95.21% with the true values. One brief trial does not pin down new physics well.

## The test

The controller remembers four arms it measured earlier. A new query is either one of those arms or a version with both payload and drag changed. After one brief 10-step trial, the gate finds the memory that best explains it. If the match is good enough it uses that memory, otherwise it fits the arm from the brief trial.

Cold always fits from the brief trial, forced always uses the best memory, and nominal assumes an average arm. Harm means using a memory and missing a goal that cold would have reached.

## Scores

| | Gate | Cold | Forced | Nominal | True values |
|---|---:|---:|---:|---:|---:|
| All: goal reached | 87.60% | 81.30% | 73.10% | 33.50% | 94.48% |
| All: precise stop | 58.25% | 46.00% | 47.31% | 13.48% | 74.90% |
| All: slow enough at the end | 96.63% | 94.04% | 90.92% | 87.94% | 97.95% |
| All: forecast within 0.025 rad | 86.40% | 75.45% | 72.50% | 33.68% | 100% |
| All: large miss | 0.10% | 0.20% | 1.03% | 17.19% | 0% |
| Returning: goal reached | 92.19% | 79.00% | 93.85% | 29.00% | 93.75% |
| Returning: forecast within 0.025 rad | 97.52% | 74.72% | 99.99% | 29.75% | 100% |
| Returning: large miss | 0% | 0.20% | 0% | 21.97% | 0% |
| Returning: memory used | 91.70% |  | 100% |  |  |
| Returning: harmful choice | 0% |  | 0% |  |  |
| Changed: goal reached | 83.01% | 83.59% | 52.34% | 37.99% | 95.21% |
| Changed: forecast within 0.025 rad | 75.28% | 76.17% | 45.01% | 37.60% | 100% |
| Changed: large miss | 0.20% | 0.20% | 2.05% | 12.40% | 0% |
| Changed: memory used | 5.27% |  | 100% |  |  |
| Changed: harmful choice | 0.59% |  | 35.55% |  |  |

**Four remembered arms, first query of block zero**

- angular acceleration = 8.496 × torque − 26.570 × sin(angle) − 2.314 × angular speed
- angular acceleration = 5.831 × torque − 24.254 × sin(angle) − 1.729 × angular speed
- angular acceleration = 3.842 × torque − 22.726 × sin(angle) − 0.199 × angular speed
- angular acceleration = 2.799 × torque − 22.024 × sin(angle) − 0.792 × angular speed

## All 48 paired comparisons

Percentage points, ± one standard error. ▼ marks a result significantly worse for the first-named method, ~ marks inconclusive. For large misses and harm, lower is better. Memory use has no better direction, so it is unmarked.

| | Gate − Cold | Gate − Forced | Gate − Nominal | Gate − True values |
|---|---:|---:|---:|---:|
| All: goal reached | +6.30 ± 0.47 | +14.50 ± 0.86 | +54.10 ± 1.06 | −6.88 ± 0.68 ▼ |
| All: precise stop | +12.26 ± 0.61 | +10.94 ± 0.98 | +44.78 ± 1.24 | −16.65 ± 0.60 ▼ |
| All: slow enough at the end | +2.59 ± 0.40 | +5.71 ± 0.76 | +8.69 ± 0.52 | −1.32 ± 0.35 ▼ |
| All: forecast within 0.025 rad | +10.96 ± 0.42 | +13.90 ± 0.48 | +52.73 ± 0.60 | −13.60 ± 0.54 ▼ |
| All: large miss | −0.10 ± 0.07 ~ | −0.93 ± 0.27 | −17.09 ± 0.82 | +0.10 ± 0.07 ~ |
| Returning: goal reached | +13.18 ± 0.96 | −1.66 ± 0.50 ▼ | +63.18 ± 1.24 | −1.56 ± 0.49 ▼ |
| Returning: forecast within 0.025 rad | +22.80 ± 0.85 | −2.47 ± 0.35 ▼ | +67.77 ± 0.76 | −2.48 ± 0.35 ▼ |
| Returning: large miss | −0.20 ± 0.13 ~ | +0.00 ± 0.00 ~ | −21.97 ± 1.30 | +0.00 ± 0.00 ~ |
| Returning: memory used |  | −8.30 ± 0.91 |  |  |
| Returning: harmful choice |  | +0.00 ± 0.00 ~ |  |  |
| Changed: goal reached | −0.59 ± 0.28 ▼ | +30.66 ± 1.50 | +45.02 ± 1.93 | −12.21 ± 1.13 ▼ |
| Changed: forecast within 0.025 rad | −0.89 ± 0.18 ▼ | +30.27 ± 0.80 | +37.68 ± 1.09 | −24.72 ± 0.92 ▼ |
| Changed: large miss | +0.00 ± 0.00 ~ | −1.86 ± 0.54 | −12.21 ± 0.85 | +0.20 ± 0.13 ~ |
| Changed: memory used |  | −94.73 ± 0.62 |  |  |
| Changed: harmful choice |  | −34.96 ± 1.40 |  |  |

## Run

| | |
|---|---|
| Status | complete, 16 of 16 blocks, 2,048 tasks |
| Reviewed code | `a72a3a4a6eeab89e770906f501736038e8255194` |
| Tests | All 41 passed, none skipped, including CUDA. Run once and shared by studies 027–034 at this revision |
| CPU and CUDA smoke comparison | 60,000 integer costs identical, reference digest matched |
| CPU replay after the run | **All 16 blocks matched.** Every score was identical and the saved model was reproduced exactly |
| Time | 5.0 s from the start of smoke, 11 s estimated for the full stage |
| Compute, all blocks | 1.76 s wall, 1.75 s CPU |
| Simulation, fitting and scoring, CPU | 1.51 s |
| Ranking candidates, CUDA, including transfers | 0.09 s |
| Shared parity fixture | 0.15 s |
| Peak memory | 24 MiB CUDA reserved, 786 MiB host |

The replay used the same machine and libraries.

## Limits

- The match cutoff was fixed by people, and the share of returning arms was set at half.
- Each memory held only four well-separated payloads.
- Harm here means a missed goal in simulation, not physical danger.
- No correction was made for multiple comparisons.
