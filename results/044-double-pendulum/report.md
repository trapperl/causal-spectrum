# 044 · Balancing a double inverted pendulum

**Yes, with one motor, as long as the payload stays the same.** The learned controller settled 99.80% of undisturbed trials and 75.39% after a push. When the payload changed after calibration, a controller for an average arm did better.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| Does calibration help on the same payload? | No push, learned over nominal | +7.03 ± 1.47 | Supported |
|  | No push, learned over swapped | +16.02 ± 1.91 | Supported |
|  | No push, learned over no torque | +99.80 ± 0.20 | Supported |
| Does it recover from a push? | Pushed, learned over nominal | +10.35 ± 1.33 | Supported |
|  | Pushed, learned over swapped | +19.14 ± 1.82 | Supported |
|  | Pushed, learned over no torque | +75.39 ± 1.95 | Supported |
| Does it carry over to a changed payload? (separate test) | No push, learned over nominal | −4.88 ± 1.18 | **Adverse** |
|  | No push, learned over swapped | +7.03 ± 1.84 | Supported |
|  | No push, learned over no torque | +94.73 ± 1.17 | Supported |
|  | Pushed, learned over nominal | −5.27 ± 0.89 | **Adverse** |
|  | Pushed, learned over swapped | +7.42 ± 1.76 | Supported |
|  | Pushed, learned over no torque | +68.16 ± 1.98 | Supported |

Differences are percentage points, ± one paired standard error over 16 blocks. Supported means better by more than two standard errors, adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Example model](model.json) · [Request](../../requests/044-double-pendulum.md) · [Design](../../binary/TRIO-BALANCE.md)

## What to notice

- **On the same payload it nearly matched a controller with the true values**, which settled 99.80% without a push and 76.17% with one. Most remaining failures after a push are therefore not caused by calibration.
- **An outdated calibration can hurt.** On changed payloads the learned controller was about 5 points behind nominal. The changed payloads sit closer to the average as a group, which favors nominal.
- **Over all trials, the benefit nearly cancels out.** The learned controller settled more often than nominal, +1.81 ± 0.77, but staying upright for four seconds was inconclusive, +0.34 ± 0.62.
- **Doing nothing always fails.** The pendulum never stayed up two seconds without torque.

## The test

Two linked rods stand upright, and only the lower joint has a motor. The controller first watches the arm hang and move for 1.6 seconds, and learns its payload and drag. The arm is then released near upright. Every 20 ms the controller reads noisy sensors and picks one of 41 torques.

Half the trials get a sudden push after two seconds, and half have the payload changed by 0.25 kg after calibration. Settling means both rods stay within 0.35 rad of upright for all four seconds and within 0.08 rad during the last one. Falls before the push count as failures.

## Scores

| | Learned | Nominal | Swapped | True values | No torque |
|---|---:|---:|---:|---:|---:|
| Same payload, no push | 99.80% | 92.77% | 83.79% | 99.80% | 0% |
| Same payload, pushed | 75.39% | 65.04% | 56.25% | 76.17% | 0% |
| Changed payload, no push | 94.73% | 99.61% | 87.70% | 100% | 0% |
| Changed payload, pushed | 68.16% | 73.44% | 60.74% | 76.17% | 0% |
| All: settled | 84.52% | 82.71% | 72.12% | 88.04% | 0% |
| All: stayed up four seconds | 84.77% | 84.42% | 74.66% | 88.04% | 0% |
| All: stayed up two seconds | 97.75% | 97.80% | 90.04% | 99.85% | 0% |
| No push: settled | 97.27% | 96.19% | 85.74% | 99.90% | 0% |
| Pushed: settled | 71.78% | 69.24% | 58.50% | 76.17% | 0% |

**First arm of block zero, learned:** payload 0.129 kg, shoulder drag 0.281 and elbow drag 0.052 N·m·s/rad.

## All 36 paired comparisons

Percentage points, ± one standard error. ▼ marks a result significantly worse for the first-named method, ~ marks inconclusive.

| | Learned − Nominal | Learned − Swapped | Learned − True values | Learned − No torque |
|---|---:|---:|---:|---:|
| Same payload, no push | +7.03 ± 1.47 | +16.02 ± 1.91 | +0.00 ± 0.00 ~ | +99.80 ± 0.20 |
| Same payload, pushed | +10.35 ± 1.33 | +19.14 ± 1.82 | −0.78 ± 0.53 ~ | +75.39 ± 1.95 |
| Changed payload, no push | −4.88 ± 1.18 ▼ | +7.03 ± 1.84 | −5.27 ± 1.17 ▼ | +94.73 ± 1.17 |
| Changed payload, pushed | −5.27 ± 0.89 ▼ | +7.42 ± 1.76 | −8.01 ± 0.90 ▼ | +68.16 ± 1.98 |
| All: settled | +1.81 ± 0.77 | +12.40 ± 1.02 | −3.52 ± 0.37 ▼ | +84.52 ± 0.73 |
| All: stayed up four seconds | +0.34 ± 0.62 ~ | +10.11 ± 0.97 | −3.27 ± 0.36 ▼ | +84.77 ± 0.77 |
| All: stayed up two seconds | −0.05 ± 0.53 ~ | +7.71 ± 0.63 | −2.10 ± 0.41 ▼ | +97.75 ± 0.40 |
| No push: settled | +1.07 ± 1.01 ~ | +11.52 ± 1.23 | −2.64 ± 0.58 ▼ | +97.27 ± 0.60 |
| Pushed: settled | +2.54 ± 0.75 | +13.28 ± 1.51 | −4.39 ± 0.48 ▼ | +71.78 ± 1.31 |

## Run

| | |
|---|---|
| Status | complete, 16 of 16 blocks, 2,048 tasks |
| Reviewed code | `88c6212ce97470f43b618191bca68f571a614ad8` |
| Tests | All 29 passed, none skipped, including CUDA. Run once and shared by studies 035–044 at this revision |
| CPU and CUDA smoke comparison | 534,800 integer costs identical, reference digest matched |
| Checks after the run | Totals, rates and paired statistics recomputed for all 16 blocks |
| CPU replay | **Block zero only, as requested.** All 45 scores were identical and the saved model was reproduced exactly. Block 9 is left for the separate reviewer |
| Time | 6.7 s from the start of smoke, 13 s estimated for the full stage |
| Compute, all blocks | 3.32 s wall, 3.31 s CPU |
| Simulation, fitting and scoring, CPU | 1.86 s |
| Ranking candidates, CUDA, including transfers | 1.34 s |
| Shared parity fixture | 0.12 s |
| Peak memory | 24 MiB CUDA reserved, 789 MiB host |

The replay used the same machine and libraries.

## Limits

- The pendulum starts near upright. It does not swing itself up.
- The equations and control method were supplied. Only three numbers were learned.
- There is no motor delay, contact or real hardware.
- No correction was made for multiple comparisons.
