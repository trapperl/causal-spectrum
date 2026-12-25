# How fast does the model notice reversed gravity?

[Watch the replay](../../../binary/GRAVITY.md) · [Protocol committed before scoring](https://github.com/trapperl/causal-spectrum/blob/efd9f7754b4f1fe241c389079714c108aed499fa/binary/GRAVITY-PROTOCOL.md) · [Per-start scores](scores.json) · [Recorded pairs](replay.json) · [Roadmap](../../../ROADMAP.md)

**The controller detected the reversal in a median 140 ms.** On 128 new simulated starts, it balanced both links through the reversal, recognized normal gravity when it returned and handled the subsequent shove every time. Keeping the old field estimate fixed lost all 128 holds. Both methods held 128/128 on the paired runs without a switch. There were no lost successes relative to that normal-gravity control.

Each trial used a single uninterrupted 14-second episode. After swing-up, two unannounced changes took gravity from +9.81 to −9.81 and back in m/s², with downward positive. The controller saw 64×64 RGB frames, its own commands, silence until the final impact, and the stereo knock at that impact. Only the scorer knew the actual field and schedule. The informed comparison also received the current multiplier after each step.

## Timing through the confirming observation

| Event | Starts meeting criterion | Median | Full range |
|---|---:|---:|---:|
| First negative estimate after reversal | 128 | 140 ms | 60–320 ms |
| Five estimates in a row within ±1.47 m/s² of reversed gravity | 128 | 280 ms | 160–640 ms |
| First positive estimate after return | 128 | 160 ms | 40–200 ms |
| Five frames in a row using the exact original calibration | 128 | 260 ms | 160–800 ms |

The camera runs at 50 Hz. The first affected frame counts as 20 ms. The model used the new estimate for the next command. In the last second of reversed gravity, the median across starts of each run's median absolute gravity error was 0.23 m/s². No adaptive trial changed its gravity setting before the intervention.

The original learned law and its normal feedback gain stayed intact. The controller recalled that gain when its estimate moved within .14 of the calibrated multiplier. It had to identify the new magnitude before the return, recall the old calibration before the shove, remain within the tilt and speed limits, and use the original setting throughout the final second. **128/128 met that combined test**, above the 90% threshold. This demonstrates automatic recall with a protected baseline. It does not establish that repeatedly retraining all the weights would preserve the old skill.

## Why make small test movements?

At exact vertical, gravity exerts no turning moment in either direction. Small movements make the difference observable. A periodic 20 ms test tap changes the shoulder request by ±1.5 N·m before clipping and rounding. The controller chooses neither the timing nor the amplitude of these probes. The intervention times vary independently. Probe schedules match across the two probing controllers, while total motor work can differ.

| Controller during full reversal | Finished hold | Identified field | Passed combined test | Median first negative |
|---|---:|---:|---:|---:|
| Adaptive with taps | 128 | 128 | 128 | 140 ms |
| Adaptive without taps | 128 | 66 | 64 | 300 ms |
| Frozen with taps | 0 | 0 | 0 | Never |
| Frozen without taps | 0 | 0 | 0 | Never |
| Given the true field after each transition | 128 | Supplied | 128 | 20 ms |

Both adaptive versions could balance. With no taps, all 128 detected the sign but only 66 reliably estimated the strength, and two of those missed the recall criterion. Taps improved identification while increasing median peak tilt from 2.33° to 2.68°. The frozen controller with taps crossed the tilt limit after a median 910 ms, versus 1,420 ms without taps. Under upward gravity the fixed target is passively stable. Its original feedback can destabilize that target.

## What if something else changed?

| Hidden intervention | Holds | Runs with a gravity update during the intervention | Late diagnosis |
|---|---:|---:|---|
| Unchanged | 128/128 | 0 | No change on 128 |
| Silent tip shove only | 128/128 | 0 | No continuing change on 128 |
| Weaker reversal, randomly 45–84% of normal strength | 128/128 | 128 | Gravity on 128 |
| Weaker downward field, randomly 43–63% of normal strength | 128/128 | 128 | Gravity on 42, weak evidence on 64, no majority on 22 |
| Motor delivers 68% of requested torque | 128/128 | 33 | Motor on 128 |
| Both drag coefficients multiplied by 2.1 | 121/128 | 34 | Drag on 121, seven early stops |

On weaker reversals the model passed the combined test on 128/128, versus 0/128 holds with the frozen probing controller. Median time to the correct sign was 160 ms. The model also passed the combined test on all 128 weaker downward fields. It needed 320 ms at the median to confirm the new magnitude and as long as 2.58 seconds in one case.

A late diagnosis is the explanation winning more than 25 of the last 50 affected frames. The tracker can retain a gravity estimate when the latest evidence is too weak to label. A correct late diagnosis also does not undo an earlier erroneous update. The model incorrectly switched to a negative estimate once under motor changes and in three drag trials. All seven drag failures involved an erroneous gravity update. That association alone cannot establish the cause of each loss.

## What to reproduce

The [learned camera model](../av/model.json) came from normal-gravity calibration. A [new estimator](../../../binary/gravity_model.py) compares three supplied explanations for image prediction errors. Only the gravity estimate changes [feedback](../../../binary/gravity_control.py). This test measures identification within those hypotheses. It does not show that the system invented gravity, adapted its microphones, or learned a new force law from scratch. The camera remained on.

[Reproduction instructions](../../../binary/GRAVITY.md#reproduce) cover the 13 conditions on 128 matched starts (1,664 trials, seed 85393041). The CPU run took about 185 process seconds including plant, rendering, feedback, scoring and recording. No GPU or weight retraining was needed. The [tests](../../../binary/test_gravity_check.py) independently check the replayed physics, stopping, delays and score population. [Stream tests](../../../binary/test_gravity_model.py) replay decisions with access to the simulator disabled.

In the JSON records, delays are in ticks. A value of −1 indicates no qualifying event or an inapplicable measurement. Cause codes −1, 0, 1, 2 and 3 denote no majority, insufficient evidence, field, motor and drag. Failure codes 0, 1, 2 and 3 denote complete, overspeed, tilt and final-second violations. The combined retention count is meaningful for gravity changes. In nuisance controls use the false-update and hold counts. Each replay row records both joint angles, both rates, the two estimated joint angles, the estimated field multiplier, the preceding torque and the true multiplier. Angles are in radians, with the second angle relative to the first.
