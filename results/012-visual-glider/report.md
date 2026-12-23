# 012 · Visual Glider

**All five claims are supported.** Every one of the 10 required gains was positive in all 32 blocks, with no false alarms. Gains are percentage points, ± one paired block standard error.

| Claim | Required comparison | Gain |
|---|---|---:|
| Learning from video improves localization | Fitted against raw, full contrast | +60.15 ± 0.19 |
| | Fitted against raw, 35% contrast | +99.46 ± 0.02 |
| Adaptive dynamics improve precision, 16 steps ahead within 0.1 pixel | Against always without currents | +25.04 ± 0.32 |
| | Against always with currents | +6.92 ± 0.32 |
| | Against ignoring current speed | +55.70 ± 0.51 |
| It repairs a rotated motor | Repaired against frozen, passive flight | +79.48 ± 0.23 |
| | Repaired against frozen, steering to a goal | +96.73 ± 0.29 |
| Motion prediction bridges missing frames | Against holding the last reading | +70.32 ± 0.41 |
| Looking ahead improves fine control, within half a pixel | Against greedy, stable motor | +3.88 ± 0.33 |
| | Against greedy, rotated motor | +4.24 ± 0.46 |

**Two results went the other way.**

- **At the looser one-pixel goal, looking ahead did not help.** Greedy was slightly better with a stable motor, −0.37 ± 0.11 for the planner, and the difference with a rotated motor was inconclusive, +0.13 ± 0.29.
- **A change of the wrong kind was not repaired.** When only one motor pair reversed, trying to repair it was slightly worse than doing nothing, −0.64 ± 0.29. The learner can only correct a rotation of both pairs together.

[Summary](summary.json) · [Smoke](smoke.json) · [Trained model](model.json) · [Request](../../requests/012-visual-glider.md) · [Design](../../binary/GLIDE.md)

## 1. Finding the glider in the image

2,048 worlds. Each learner sees one film of 193 noisy frames and its own commands, with no positions given. Scores are the share of 442,368 new frames located within half a pixel.

| Condition | Learned from video | Brightest patch |
|---|---:|---:|
| Full contrast | 100% | 39.85% |
| 35% contrast | 100% | 0.54% |
| Scenery shifted by 5 pixels | 25.95% | – |

It correctly reported nothing in 100% of frames with no glider. **A shifted camera broke it,** since the learned background no longer lined up.

## 2. Learning how it moves

The share of 24,576 forecasts within one pixel after a number of steps, using two starting frames and the commands. The last two columns use 0.1 pixel at step 16.

| Model | 1 step | 4 | 8 | 16 | 16, within 0.1 | Adaptive's gain |
|---|---:|---:|---:|---:|---:|---:|
| **Adaptive** | 100% | 100% | 100% | 99.92% | 55.71% | – |
| Always without currents | 100% | 67.22% | 54.06% | 51.05% | 30.67% | +25.04 ± 0.32 |
| Always with currents | 100% | 100% | 100% | 99.91% | 48.79% | +6.92 ± 0.32 |
| Ignores current speed | 76.60% | 12.08% | 4.41% | 1.68% | 0.0041% | +55.70 ± 0.51 |
| Straight coasting | 50.12% | 4.43% | 1.04% | 0.30% | 0.0041% | +55.70 ± 0.51 |

It decided correctly whether a world had a spatial current in 2,048 of 2,048 cases. At one pixel, always including currents did just as well. The choice only mattered for precision.

## 3. Noticing and repairing a changed motor

Both motor pairs silently rotate by 75–160 degrees partway through a random flight. Forecasts are scored over the last 16 presses, within a quarter pixel.

| Flight | With repair | Without |
|---|---:|---:|
| Motor rotated | 100% | 20.52% |
| No change | 100% | 100% |
| Only one pair reversed | 59.79% | 60.42% |

| Alarms | Worlds |
|---|---:|
| Repaired within 6 presses | 2,045 of 2,048 |
| Repaired within 12 presses | 2,048 of 2,048 |
| Acted before the change | 0 of 2,048 |
| False alarm, passive flight without a change | 0 of 2,048 |
| False alarm, goal flight without a change | 0 of 2,048 |
| Repaired during a goal flight with a change | 2,047 of 2,048 |

## 4 and 5. Steering to a place shown in a picture

Each flight has 32 commands. The glider is hidden in 8 of the frames.

**Stable motor**

| Controller | Last 8 steps within 1 pixel | Within half a pixel | Final step within 1 pixel | Tracked while hidden |
|---|---:|---:|---:|---:|
| **Look ahead, learned motion** | 99.11% | 59.31% | 99.22% | 100% |
| Greedy | 99.48% | 55.44% | 99.51% | 100% |
| Hold last reading | 42.55% | 21.47% | 51.46% | 29.68% |

**Motor rotates partway**

| Controller | Last 8 steps within 1 pixel | Within half a pixel | Final step within 1 pixel | Tracked while hidden |
|---|---:|---:|---:|---:|
| **Look ahead with repair** | 96.88% | 58.62% | 98.54% | 99.25% |
| Greedy with repair | 96.75% | 54.39% | 97.71% | 99.28% |
| Look ahead, no repair | 0.14% | 0.09% | 0.05% | 37.97% |

"Tracked while hidden" is the share of hidden frames where the controller's own estimate stayed within one pixel. Greedy uses the same learned motion there, so it tracks equally well. Without repair, a rotated motor made the goal almost unreachable.

## Cost

| | |
|---|---|
| Learning to see, on the CPU | 11.21 s, 5.47 ms per world |
| Learning motion, on the CPU | 0.088 s, 43 µs per world |
| Planning, on the GPU, including transfers | 3.60 s |
| Rest of the control flights, on the CPU | 6.70 s |
| Vision and forecast tests, on the CPU | 18.29 s |
| Repair tests, on the CPU | 3.59 s |
| All blocks | 47.27 s wall, 47.29 s CPU |
| Throughput | 43.3 worlds per second, or 38.9 including smoke and pauses |
| Saved model | 21,717 bytes as compact JSON |

**The GPU phase was 8% of the time.** Rendering and image processing on the CPU took most of the rest.

## Run

| | |
|---|---|
| Status | complete, 32 of 32 blocks |
| Code | `e5a1b7927f48746887673a2a63765076c12f7247` |
| Tests | All 41 passed, none skipped, including CUDA |
| CPU and CUDA smoke comparison | 322,500 planning costs identical, reference digest matched |
| CPU replay after the run | **All 32 blocks matched.** Every score was identical and the first model retrained exactly, with no use of the allowed tolerances |
| Timing block | 1.48 s, 43.3 worlds per second |
| Time | 52.7 s from the start of smoke, 73 s estimated for the full stage |
| Peak memory | 26 MiB CUDA reserved, 905 MiB host |

No other study was running. The run used a separate checkout with its own lock file. The replay ran on the same machine and libraries, so a replay elsewhere is still worthwhile.

## Limits

- **The model was built for this kind of world.** The simulator uses the same form of motion and currents that the learner fits, and the rotation it can repair is the one tested. The reversed pair shows what happens otherwise.
- **The images are easy.** There is one bright glider, a fixed camera and light noise, and it moves enough to reveal the background. Several scores are at or near 100%, so they cannot show further improvement.
- Fine control is still limited. The best controller was within half a pixel only 59.31% of the time.
- No correction was made for multiple comparisons.
