# 051 · Discover nonlinear dynamics

**Yes. Every planned check passed.** From noisy motion, the learner picked out exactly the right terms of the double pendulum's equations in 91.60% of systems. Its weak spot was the effect of speed, which it predicted well in only 50.24%.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| Does it predict stronger torques? | Accurate forecasts, sparse over no denominator | +100.00 ± 0.00 | Supported |
|  | Accurate forecasts, sparse over cubic | +100.00 ± 0.00 | Supported |
| Does it predict a folded elbow? | Accurate forecasts, sparse over no denominator | +99.71 ± 0.12 | Supported |
|  | Accurate forecasts, sparse over cubic | +99.71 ± 0.12 | Supported |
| Does it isolate the motor's effect? | Accurate forecasts, sparse over no denominator | +97.71 ± 0.40 | Supported |
|  | Accurate forecasts, sparse over cubic | +97.71 ± 0.40 | Supported |
| Did it find the right terms? | Exact terms, at least 80% | 1,876 of 2,048 (91.60%) | Met |
| Did it find the denominator? | At least 90% | 2,048 of 2,048 (100%) | Met |

Differences are percentage points, ± one paired standard error over 16 blocks. Supported means better by more than two standard errors, adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Example model](model.json) · [Request](../../requests/051-discover-dynamics.md) · [Design](../../binary/PEND-DISCOVER.md)

## What to notice

- **The shared denominator was essential.** Without it, no system passed any prediction test. The general cubic formula also failed every time.
- **Keeping all 30 terms predicted almost as well.** Dense matched sparse on most tests, but always kept extra terms. It was much worse on the effect of speed, 21.83%.
- **Finding the terms was not what limited it.** A version told the right terms scored about the same, 50.88% on speed. The remaining error comes from estimating the numbers from noisy data.
- **It worked beyond its training range**, including stronger torques and elbow angles it had never seen.

## The test

The learner sees 512 noisy before-and-after readings per pendulum, plus 128 for choosing. It searches a list of 30 possible terms, with one optional shared denominator, for the simplest law that predicts both accelerations. A test passes only if the error is at most 10% for both joints.

Folded elbow uses angles outside the training range. Cubic uses a general formula instead of the list.

## Scores

The first five rows are accurate predictions. The rest check the structure of the law, for the three versions where that applies.

| | Sparse | Dense | No denominator | Cubic | Known terms | True law |
|---|---:|---:|---:|---:|---:|---:|
| Stronger torque | 100% | 100% | 0% | 0% | 100% | 100% |
| Folded elbow | 99.71% | 99.61% | 0% | 0% | 99.71% | 100% |
| Effect of the motor | 97.71% | 97.31% | 0% | 0% | 97.85% | 100% |
| Effect of gravity | 100% | 100% | 0% | 0% | 100% | 100% |
| Effect of speed | 50.24% | 21.83% | 0% | 0% | 50.88% | 100% |
| Exact terms | 91.60% | 0% | 0% |  |  |  |
| Right denominator | 100% | 100% | 0% |  |  |  |
| At least 90% of true terms | 100% | 100% | 98.78% |  |  |  |
| No extra terms | 92.92% | 0% | 0% |  |  |  |

**Learned law, first system of block zero**

Each acceleration is the sum of these terms, divided by 1 − 0.694 cos²(r). Here q is the shoulder angle, r the elbow angle, v and w their speeds, and u the torque.

| Term | Shoulder | Elbow |
|---|---:|---:|
| u | 3.655 | −3.529 |
| v | −1.594 | 1.611 |
| w | 0.359 | −1.536 |
| sin(q) | 26.764 | −26.889 |
| sin(q+r) |  | 36.037 |
| v² sin(r) | 0.471 | −1.976 |
| vw sin(r) | 0.931 | −0.956 |
| w² sin(r) | 0.451 | −0.439 |
| cos(r) u |  | −5.358 |
| cos(r) v |  | 2.353 |
| cos(r) w | 0.621 | −1.114 |
| cos(r) sin(q) |  | −39.620 |
| cos(r) sin(q+r) | −16.960 | 17.060 |
| cos(r) v² sin(r) | 0.761 | −1.350 |
| cos(r) vw sin(r) |  | −1.353 |
| cos(r) w² sin(r) |  | −0.657 |

## All 33 paired comparisons

Percentage points, ± one standard error. ▼ marks a result significantly worse for the first-named method, ~ marks inconclusive.

| | Sparse − Dense | Sparse − No denominator | Sparse − Cubic | Sparse − Known terms | Sparse − True law |
|---|---:|---:|---:|---:|---:|
| Stronger torque | +0.00 ± 0.00 ~ | +100.00 ± 0.00 | +100.00 ± 0.00 | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ |
| Folded elbow | +0.10 ± 0.07 ~ | +99.71 ± 0.12 | +99.71 ± 0.12 | +0.00 ± 0.00 ~ | −0.29 ± 0.12 ▼ |
| Effect of the motor | +0.39 ± 0.26 ~ | +97.71 ± 0.40 | +97.71 ± 0.40 | −0.15 ± 0.08 ~ | −2.29 ± 0.40 ▼ |
| Effect of gravity | +0.00 ± 0.00 ~ | +100.00 ± 0.00 | +100.00 ± 0.00 | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ |
| Effect of speed | +28.42 ± 1.10 | +50.24 ± 1.17 | +50.24 ± 1.17 | −0.63 ± 0.18 ▼ | −49.76 ± 1.17 ▼ |
| Exact terms | +91.60 ± 0.57 | +91.60 ± 0.57 |  |  |  |
| Right denominator | +0.00 ± 0.00 ~ | +100.00 ± 0.00 |  |  |  |
| At least 90% of true terms | +0.00 ± 0.00 ~ | +1.22 ± 0.24 |  |  |  |
| No extra terms | +92.92 ± 0.56 | +92.92 ± 0.56 |  |  |  |

## Run

| | |
|---|---|
| Status | complete, 16 of 16 blocks, 2,048 tasks |
| Reviewed code | `6b44941cd1f7e2f139a2bb8b5760bb17c45bf71b` |
| Tests | All 25 passed, none skipped, including CUDA. Run once and shared by studies 045–053 at this revision |
| CPU and CUDA smoke comparison | 10,256 integer costs identical, reference digest matched |
| Checks after the run | Totals, rates and paired statistics recomputed for all 16 blocks |
| CPU replay | **Block zero only, as requested.** All 42 scores were identical and the saved model was reproduced exactly. Block 13 is left for the separate reviewer |
| Time | 5.8 s from the start of smoke, 12 s estimated for the full stage |
| Compute, all blocks | 2.39 s wall, 2.38 s CPU |
| Simulation, fitting and scoring, CPU | 2.22 s |
| Ranking candidates, CUDA, including transfers | 0.05 s |
| Shared parity fixture | 0.12 s |
| Peak memory | 24 MiB CUDA reserved, 884 MiB host |

The replay used the same machine and libraries.

## Limits

- **The true equation could be written with the supplied list.** The learner chose among given terms. It did not invent them.
- It needed resets to arbitrary positions, which a real machine may not allow.
- Only one-step predictions were tested, not long simulations.
- No correction was made for multiple comparisons.
