# 064 · Predicting two futures from four readings

[Plan](DIRECT.md) · [Host report](../results/064-direct-prediction/report.md) · [Every prediction](../results/064-direct-prediction/evidence.json) · [Independent review](direct-results/review.json) · [Next study](TRAVEL.md)

**The integer learner correctly predicted the direction of both joints under both pushes on 1,382 of 2,048 new simulated pendulums at 0.20 seconds.** It got all eight directions right across both times on 1,029. It saw one push per training body and received no equations or hidden body properties. For each test body, it committed to both forecasts before the simulator ran either future.

The memory stores seven threshold bits for each of 16 sensor readings. For each push it finds the 15 closest histories by counting differing bits. Their votes predict whether each measured angle will increase from its last reading. Ties in the measured angles count as no increase.

| All directions correct on a body | Seven bits per reading | One bit per reading | Full readings |
|---|---:|---:|---:|
| 0.20 s | 1,382 (67.48%) | 1,103 (53.86%) | 1,380 (67.38%) |
| 0.50 s | 1,443 (70.46%) | 1,081 (52.78%) | 1,473 (71.92%) |
| Both times | 1,029 (50.24%) | 672 (32.81%) | 1,025 (50.05%) |

## Where the history and the push mattered together

We grouped the bodies **after scoring** by how many joints gave different answers under the two pushes. Each entry counts bodies with all four answers correct at 0.20 seconds.

| Joints whose direction depended on the push | Bodies | Seven bits | Full readings | Ignores push | Knows only push |
|---|---:|---:|---:|---:|---:|
| Neither | 491 | 240 | 234 | 460 | 0 |
| Exactly one | 959 | **662** | 650 | 0 | 0 |
| Both | 598 | 480 | 496 | 0 | 598 |

The middle row shows what the learner added. On 662 bodies it recognized **which joint would respond differently** and got both directions of the other joint right too. The history-only control always repeated its answers for the two pushes. The push-only control always predicted that both joints would switch. Each simple rule worked well in one of the other rows. The correct row is unknown at prediction time.

The 491 bodies in the first row set a 23.97% ceiling for any predictor that always repeats its answers. That helps explain the large gain against ignoring the push. The seven-bit model also beat the push-only control by 38.28 ± 1.00 percentage points, shuffled outcomes by 39.40 ± 0.95 and the last rate direction by 59.42 ± 1.24.

The separate **effect** score only asks which joints change direction between pushes. It permits reversing both answers for the same joint. On all 2,048 bodies it gave the same pass or fail as the four-answer score for seven bits, one bit, full readings and push alone. This coincidence adds no independent evidence. The scores differed on 31 bodies for the history-only control.

## How much resolution mattered

Seven bits beat one by 13.62 ± 0.89 points at 0.20 seconds and 17.43 ± 1.26 across both times. The gain over full readings at 0.20 seconds was inconclusive at +0.10 ± 0.64 points. The lower bound of −1.18 cleared the planned −5 point tolerance. Behind the two-body difference, 142 successes were unique to seven bits and 140 to full readings.

**At 0.50 seconds the seven-bit model lost 1.46 ± 0.73 points to full readings.** The unrounded difference was −2.006 standard errors, just beyond the adverse threshold. The late loss warrants another look.

All planned checks passed. The four-answer score cleared 60%. The eight-answer score cleared 40% and beat ignoring the push by 37.89 ± 1.15 points and knowing only the push by 35.25 ± 1.03. Each ± value is one paired standard error over 16 blocks. The exploratory rule required a difference larger than two standard errors, with no correction for multiple comparisons.

## Independent check and limits

The host replayed block zero. The independent CPU replay covered only the preassigned block 14. All 56 counts, 896 prediction bytes and 128 observation bytes matched exactly. We checked all 16 blocks against their saved bytes, recomputed the 56 totals and 48 paired comparisons, and reproduced the eight published examples with the exported memory.

This study measures directions at two times on new bodies drawn from the training ranges. It leaves open how far the joints move, whether repeated forecasts stay accurate and whether they can guide a controller. The learner uses integer operations without neural weights or backpropagation. The simulator, sensor conversion, full-reading comparison and statistical analysis use floating point. This run establishes no speed or energy advantage.
