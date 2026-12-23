# Fresh validation on the RTX 4090

**Using fresh checks made accepted rules more reliable on all ten confirmation seeds, and rejected many good rules along the way.** With 139 stored rules and 10% noise, the share of accepted rules that failed a separate audit fell from 68.67% to 15.26%. Accepted rules that passed the audit fell from 110,811 to 50,494.

[Confirmation summary](confirm.json) · [Experiment](../../binary/BIAS.md#how-many-checks-need-to-be-fresh) · [Script](../../binary/bias_scale.py)

## Replication

All stages ran once with `--device cuda` at commit `a8e8827b1195f64e405967ec990c4759b863af99`. All 189 tests passed.

| Stage | Seeds | Seconds | Outcome |
|---|---|---:|---|
| Smoke | 120 | 1.63 | All 1,536 selections matched the CPU reference |
| Batch | 121–125 | 4.36 | Every count and selection digest matched, covering 1,966,080 selections |
| Confirm | 126–135 | 7.42 | Completed once. The script's integer checks passed |

Peak CUDA reservation was 136 MiB in each stage. The confirmation seeds have no full CPU replay.

## Confirmation counts

Each row covers 655,360 episodes. Columns give the number of fresh checks out of 24. A false accept passed validation and failed the audit. With random labels, every pass is false.

| Measure | Observations | Rules | 0 | 6 | 12 | 18 | 24 |
|---|---|---:|---:|---:|---:|---:|---:|
| False accepts | Random | 49 | 4,921 | 1,421 | 192 | 15 | 0 |
| False accepts | Random | 139 | 28,111 | 4,434 | 396 | 23 | 2 |
| False accepts | Clean | 49 | 187,730 | 156,139 | 112,388 | 88,589 | 70,969 |
| False accepts | Clean | 139 | 204,166 | 164,249 | 114,129 | 88,505 | 70,309 |
| False accepts | Noisy | 49 | 150,600 | 68,081 | 32,520 | 18,242 | 10,989 |
| False accepts | Noisy | 139 | 242,860 | 89,741 | 35,364 | 16,928 | 9,093 |
| Good passes | Clean | 49 | 467,630 | 466,730 | 464,005 | 461,996 | 458,411 |
| Good passes | Clean | 139 | 451,194 | 450,288 | 447,834 | 445,810 | 442,306 |
| Good passes | Noisy | 49 | 121,191 | 105,915 | 91,535 | 78,495 | 66,266 |
| Good passes | Noisy | 139 | 110,811 | 92,750 | 76,687 | 62,787 | 50,494 |

## Limits

The pass rule allows one miss in 24. Under independent 10% noise, a perfect rule passes 24 fresh checks only about 29% of the time, so the threshold itself accounts for much of the loss. The audit uses 24 clean sequences, and passing it does not establish exact equivalence.
