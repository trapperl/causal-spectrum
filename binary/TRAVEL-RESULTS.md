# 065 · How far the joints moved

[Study plan](TRAVEL.md) · [Host report](../results/065-signed-motion/report.md) · [Every forecast](../results/065-signed-motion/evidence.json) · [Independent check](travel-results/review.json) · [Next study](ROLLOUT.md)

**The integer memory predicted how far both joints would move. It still struggled to tell how strongly a particular pendulum would respond to the motor.** At 0.20 seconds, the average absolute error was 48.97 milliradians, about 2.8 degrees. The model cut error by 49.7% compared with keeping its directions and assigning a typical distance to each (97.29 mrad). All four forecasts fell within 100 mrad on 1,408 of 2,048 new pendulums (68.75%).

The model keeps the [064](DIRECT-RESULTS.md) search rule. It compares 112-bit histories and finds 15 neighbors for each proposed push. For each joint and time it returns the middle of the 15 signed angle changes. This preserves the majority vote on direction and adds a distance estimate. The predictor uses integer operations throughout. Simulation, sensor conversion, the full-reading comparison and analysis use floating point.

## Separating motion from motor response

Imagine two predicted changes of −80 and +20 mrad for the same joint. Their midpoint is −30 mrad. Switching from the left push to the right adds 100 mrad. We isolated the effect of the response by keeping the learner's midpoint within half a milliradian and substituting a shared difference between pushes. This difference comes from the two training medians for each joint and time.

| Mean absolute error in mrad, lower is better | Integer memory | Same midpoint, shared response | Push alone | Full readings |
|---|---:|---:|---:|---:|
| Displacement at 0.20 s | 48.97 | 48.40 | 132.26 | 48.07 |
| Difference between pushes at 0.20 s | 46.39 | 44.60 | 44.60 | 45.05 |
| Displacement at 0.50 s | 55.04 | 54.03 | 155.47 | 54.48 |
| Difference between pushes at 0.50 s | 59.37 | 56.71 | 56.71 | 57.82 |

**The body-specific response test failed.** At 0.20 seconds, the shared response reduced displacement error by 0.57 ± 0.11 mrad and response error by 1.79 ± 0.57. It also reduced both errors at 0.50 seconds. The push-only rule uses that same response and ignores the history. Its much larger displacement error points to the value of estimating the midpoint.

### What the saved forecasts reveal

These checks were exploratory, selected after scoring.

- At 0.20 seconds the midpoint error was **42.83 mrad with the memory versus 130.30 with the push alone**. At 0.50 seconds it was 45.21 versus 152.68. The midpoint averages the two measured changes. We never tested a zero-torque future.
- Relative to the shared response, the learner reduced shoulder response error by 1.91 ± 0.53 mrad at 0.20 seconds and 2.08 ± 0.82 at 0.50 seconds. It increased elbow response error by 5.49 ± 0.93 and 7.40 ± 0.60 respectively. This split merits a separate test on fresh bodies.
- At 0.20 seconds 1,394 bodies had all four signs right and 1,408 had all four errors within 100 mrad. Only **1,001** met both conditions. The other 407 bodies within tolerance had at least one wrong sign.

## Other decisions and checks

The magnitude test passed, including all five required comparisons. The gains over typical distances, push alone and ignoring the push also held at 0.50 seconds. At 0.20 seconds seven bits per reading reduced displacement error by 22.09 ± 0.62 mrad compared with one. Full readings improved on seven bits by 0.90 ± 0.23 mrad. This loss was adverse under the study rule and within the planned 5 mrad allowance.

Each ± value gives one paired standard error over 16 blocks. The exploratory rule requires a difference larger than two standard errors, without adjustment for multiple comparisons. Both horizons came from the same initial readings. The model has yet to show whether it can keep forecasting from its own predictions or use them to control a pendulum. This study measured accuracy only.

The host replayed block zero. Our independent CPU replay covered only the assigned block 6. All 45 counts, 18,432 prediction bytes and 2,048 observation bytes matched. We checked the 45 totals, 40 paired rate comparisons and four error tables against 147,456 predictions and 16,384 observations across all 16 blocks. The exported model reproduced all eight published examples.
