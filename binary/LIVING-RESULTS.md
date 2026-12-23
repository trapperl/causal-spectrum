# 059 · A double pendulum learns from its own motion

[Experiment](LIVING.md) · [Run report](../results/059-living-pendulum/report.md) · [Recorded motion and equations](../results/059-living-pendulum/model.json) · [Independent check](living-results/review.json)

**The learner balanced 60 of 64 simulated pendulums on the second attempt.** Each started hanging at rest. There were no resets or demonstrations. One motor drove the shoulder and the elbow moved freely. After a hidden change in rod lengths, using the updated plan on the last attempt succeeded on 29 of 32 altered pendulums. Keeping the old plan from the very same state succeeded on one.

## Watch the recorded trial

The [rendering instructions](LIVING.md#movie-and-verification) use the 8,352 motor commands and 8,353 poses stored with the scored model. The film follows the first altered pendulum by index in block zero, selected before we knew the outcome. It starts with a 0.400 m upper rod, a 0.300 m lower rod and a 0.708 kg tip load. Times below refer to the 50 fps MP4.

| Playback | What to look for |
|---|---|
| 0:06.60 | After 512 exploratory moves the first plan swings the pendulum up and holds it. |
| 0:21.14 | The second plan uses 3,572 measurements, including the first attempt. It holds again. |
| 0:30.06 | Midway through the third launch, both rods suddenly shorten to 0.336 m and 0.240 m. |
| 0:30.14 | The predicted and observed motion have disagreed for four steps. The model flags the change. The current plan stays in force and misses. |
| 0:43.38 | After 1,600 more exploratory moves, the fourth attempt uses the newly fitted equation. Both links swing up and settle. |

The simulation runs for 167.04 seconds. Swings and holds play at real speed, exploration at 6× and braking at 8×. The [host report](../results/059-living-pendulum/report.md#the-film) identifies the 25 fps AVI. The 50 fps MP4 samples the same motion at every 20 ms step during each launch and hold. Rounding sped-up intervals to whole frames gives slightly different playback times.

## What changed across the 64 systems?

| Comparison | Updated plan | Earlier plan |
|---|---:|---:|
| Accurate acceleration forecasts before the change | 64/64 | 29/64 |
| Attempt 2 from the same state | 60/64 | 43/64 |
| Accurate acceleration forecasts on changed bodies | 30/32 | 0/32 |
| Attempt 4 after rods got longer | 13/16 | 1/16 |
| Attempt 4 after rods got shorter | 16/16 | 0/16 |
| Attempt 4 with unchanged rods | 30/32 | 30/32 |

The forecast test used 128 new queries per system. Both acceleration channels had to meet a 10% relative RMS error limit. The active policy kept its previous plan on unchanged bodies. Always using the latest plan also settled 30/32 there.

On the actual first attempt, 41/64 settled. The comparison for attempt 2 uses the first plan again at the second launch state with identical sensor noise. Revising the plan gained 26.56 ± 4.25 percentage points. On changed bodies, the fourth attempt gained 87.50 ± 5.59 points over keeping the old plan. Uncertainty is one paired standard error over 16 blocks.

Only 5/32 changed bodies settled on attempt 3. Of the 32, **23 followed the filmed sequence of success on attempt 2, a miss during the change and success on attempt 4**. Three still failed on attempt 4. Across all 64 systems, 14 exceeded the speed limit during at least one attempt. No violations occurred during exploration or braking.

All 32 changes were detected within 0.24 simulated seconds. There were no early alarms or false alarms among the 32 unchanged controls. Always adopting the new fit tied the alarm policy at 59/64 overall. Every system received the same scheduled probing window. This leaves open whether the detector can save exploration time by deciding when to gather data.

## A physics check on the two recorded examples

We looked at one coefficient after scoring. In the [simulator](pend_discover.py) the contribution of torque to shoulder acceleration is

$$
\frac{D}{a^2(UD-H^2\cos^2 r)}\,\tau,
\qquad U=1/3+0.65+p,\quad D=0.65/3+p,\quad H=0.325+p,
$$

where $a$ is upper rod length, $p$ is tip mass and $r$ is elbow angle. The lower rod length cancels. Writing the denominator as $1+c\cos(2r)$ gives $c=-H^2/(2UD-H^2)$. When only lengths change, the coefficient multiplying torque in the normalized numerator should scale by $(a_\text{old}/a_\text{new})^2$.

| Example | Predicted ratio | Fitted ratio | Relative difference |
|---|---:|---:|---:|
| Shorter rods in the film | 1.421425 | 1.421376 | 0.0034% |
| Longer rods in the independent CPU sample | 0.733032 | 0.732962 | 0.0096% |

Both fits on each example selected the double elbow angle from the [candidate family](LIVING-FIT.md). In the film the numerator coefficient rose from 5.6080 to 7.9711. The denominator factor moved only from −0.51789 to −0.51794, close to the predicted −0.51788. The learner had no length readings. We calculated the ratios afterward from the revised and most recent equations using the third row and first column of their weight matrices. The [review data](living-results/review.json) include those coefficients.

This exploratory comparison uses two examples. The learner fit each equation separately. We supplied the candidate functions and made the inverse-square comparison ourselves. Testing whether it can infer the scaling rule across bodies and predict a new body before probing it remains open.

## Scope and verification

The exploration schedule, braking rule, candidate equations, optimizer and change detector were supplied. Identification sensors had one twentieth the noise standard deviation of control sensors. The simulation changed lengths instantly while preserving angles and angular rates. The alarm affected the next attempt. Hardware performance and the ability to react to changes outside the scheduled window remain untested.

The host reported 19 passing tests, 265,840 matching CPU and CUDA costs, and 60.75 seconds from smoke through scoring. Fitting and planning used the CPU. The RTX 4090 ranked commands. The independent review checked the code and model digests, recomputed all 72 totals and 46 paired comparisons, and matched every score in preselected block 9. The host replayed block zero and reproduced the saved model. No other blocks or earlier studies were replayed.
