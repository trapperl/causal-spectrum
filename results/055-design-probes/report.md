# 055 · Choose informative experiments

**Yes. Every planned check passed.** Letting the learner choose its next 64 experiments largely fixed its weak spot from 051. It then predicted the effect of speed in 96.88% of systems, against 56.45% with random experiments.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| Does choosing help? | Effect of speed within 10%, targeted over random | +40.43 ± 1.50 | Supported |
|  | Effect of speed within 10%, targeted over slow | +71.48 ± 1.76 | Supported |
| Is it better than simpler rules? (separate test) | Within 10%, targeted over fastest | +17.58 ± 1.29 | Supported |
|  | Within 10%, targeted over general | +2.54 ± 0.64 | Supported |
|  | Within 5%, targeted over fastest | +30.08 ± 1.93 | Supported |
|  | Within 5%, targeted over general | +12.50 ± 2.21 | Supported |
| Does it help confirm ratios? | Mined ratios hold, targeted over random | +1.34 ± 0.32 | Supported |

Differences are percentage points, ± one paired standard error over 16 blocks. Supported means better by more than two standard errors, adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Example model](model.json) · [Request](../../requests/055-design-probes.md) · [Design](../../binary/FREE-LAWS.md)

## What to notice

- **Which experiments matters more than simply adding some.** Going from 256 to 320 experiments raised the score from 24.02% to 56.45% at random and to 96.88% by choice.
- **Fast starts explain part of it.** Always picking the fastest reached 79.30%. Slowing the random ones down gave almost no gain, 25.39%.
- **General came close.** It picks whatever the current equation is least sure about, with no particular goal. Targeted led by 2.54 points at the 10% limit and 12.50 at 5%.
- **General was better at confirming ratios**, by 1.96 points. Targeted was not designed for that.
- **Overall predictions hid the weakness.** Full acceleration was already right in 96.00% of systems with no extra experiments.

## The test

The learner starts with 256 noisy experiments on each pendulum. Each one sets a position, speed and torque and watches one 0.02-second step. It then gets 64 more, all with the motor off. For each, it chooses from 32 random starting states before seeing any result.

| Rule | Which state it picks |
|---|---|
| Targeted | The one expected to reduce uncertainty about the effect of speed most |
| Random | The first on the list |
| Slow | The random one, with its speeds cut to 15% |
| Fastest | The one with the highest speeds |
| General | The one its current equation is least sure about |
| No extra | None |

The main test isolates the effect of speed when the elbow is folded, on new states.

## Scores

| | Targeted | Random | Slow | Fastest | General | No extra |
|---|---:|---:|---:|---:|---:|---:|
| Effect of speed, within 10% | 96.88% | 56.45% | 25.39% | 79.30% | 94.34% | 24.02% |
| Effect of speed, within 5% | 58.01% | 13.77% | 2.73% | 27.93% | 45.51% | 2.73% |
| Same, ordinary elbow angles | 99.80% | 99.71% | 99.02% | 99.90% | 100% | 97.75% |
| Full acceleration | 98.73% | 98.44% | 97.66% | 98.44% | 98.83% | 96.00% |
| Exact terms | 92.38% | 88.18% | 83.50% | 89.26% | 94.04% | 77.54% |
| Mined ratios hold | 94.51% | 93.18% | 85.80% | 94.53% | 96.47% | 85.27% |


## All 30 paired comparisons

Percentage points, ± one standard error. ▼ marks a result significantly worse for the first-named method, ~ marks inconclusive.

| | Targeted − Random | Targeted − Slow | Targeted − Fastest | Targeted − General | Targeted − No extra |
|---|---:|---:|---:|---:|---:|
| Effect of speed, within 10% | +40.43 ± 1.50 | +71.48 ± 1.76 | +17.58 ± 1.29 | +2.54 ± 0.64 | +72.85 ± 1.84 |
| Effect of speed, within 5% | +44.24 ± 1.80 | +55.27 ± 1.84 | +30.08 ± 1.93 | +12.50 ± 2.21 | +55.27 ± 1.97 |
| Same, ordinary elbow angles | +0.10 ± 0.22 ~ | +0.78 ± 0.32 | −0.10 ± 0.17 ~ | −0.20 ± 0.13 ~ | +2.05 ± 0.49 |
| Full acceleration | +0.29 ± 0.26 ~ | +1.07 ± 0.37 | +0.29 ± 0.26 ~ | −0.10 ± 0.17 ~ | +2.73 ± 0.58 |
| Exact terms | +4.20 ± 0.89 | +8.89 ± 1.02 | +3.12 ± 1.01 | −1.66 ± 1.08 ~ | +14.84 ± 1.34 |
| Mined ratios hold | +1.34 ± 0.32 | +8.71 ± 0.36 | −0.02 ± 0.27 ~ | −1.96 ± 0.18 ▼ | +9.25 ± 0.32 |

## Run

| | |
|---|---|
| Status | complete, 16 of 16 blocks, 1,024 tasks |
| Reviewed code | `7ed01f4d68e6256d460dbd976a3af827c3f3e265` |
| Tests | All 27 passed, none skipped, including CUDA. Run once and shared by studies 054–058 at this revision |
| CPU and CUDA smoke comparison | 77,328 integer costs identical, reference digest matched |
| Checks after the run | Totals, rates and paired statistics recomputed for all 16 blocks |
| CPU replay | **Block zero only, as requested.** All 36 scores were identical and the saved model was reproduced exactly. Block 11 is left for the separate reviewer |
| Time | 11.5 s from the start of smoke, 18 s estimated for the full stage |
| Compute, all blocks | 7.77 s wall, 7.77 s CPU |
| Simulation, fitting and scoring, CPU | 6.56 s |
| Ranking candidates, CUDA, including transfers | 1.09 s |
| Shared parity fixture | 0.12 s |
| Peak memory | 26 MiB CUDA reserved, 845 MiB host |

The replay used the same machine and libraries.

## Limits

- People supplied the goal, the list of terms, the menu and the formula for uncertainty. The learner was told which kind of states mattered, but not the answers.
- Faster starts could cost more energy on a real machine, and any-position resets may not be possible.
- A false ratio can still pass the test for holding.
- No correction was made for multiple comparisons.
