# Which part of the double pendulum changed?

[Try Diagnostic Lab](../../../binary/IDENTIFY.md) · [Roadmap](../../../ROADMAP.md) · [Protocol frozen before scoring](https://github.com/trapperl/causal-spectrum/blob/d0eec2b48667bded8b55a5a842db78d39d539698/binary/IDENTIFY-PROTOCOL.md) · [Original gravity study](../gravity/report.md)

**The new controller held 192/192 fresh trials. The previous one held 180/192.** Every lost hold involved friction. On the original high-friction test the controller recovered all seven failures. It also kept all 128 earlier reversal and return successes, with slower recognition of gravity changes.

The clearest benefit of deliberately moving the motor was identifying what changed. The new controller balanced even with those movements disabled. For a change in tip weight, adding test movements raised clean identifications from 35/64 to 64/64. Simple taps achieved that result too.

## What the controller knew

We kept the original 29,945-byte [camera and sound model](../av/model.json). The [825-byte supplement](model.json) includes two local corrections fitted from 4,096 paired RGB clips and the selected motor patterns. Training supplied the branch order and commands. The learner fit differences in motion from images. We supplied the possible causes, the controller design and 45 candidate movement patterns. The controller chooses a precomputed pattern for its current setting every 240 ms. [How the calculations work](../../../binary/IDENTIFY.md#learned-and-supplied-parts).

The simulator changed one component while the pendulum was balancing, delivered a silent shove, restored the component and delivered a second shove with sound. The controller saw a 64×64 image every 20 ms, heard the final hit and knew its clock and commands. It received no change times, component labels, masses or true positions. We used 64 fresh starts at seed 87510307. Each start supplied the same timing, camera noise and pushes to three interventions and all four controllers. Half the starts reduced each parameter and half increased it. See the [ranges and timing](../../../binary/IDENTIFY-PROTOCOL.md).

## Fresh results

**Held** means the trial finished within the original balance limits. A **combined pass** also requires the right compensation for at least 40 of the last 50 changed frames, then the original setting for ten frames before the final shove and the entire last second. Payload must be on the correct heavier or lighter branch. **Clean** adds no early or wrong active correction before or during the change. Waiting for evidence is allowed. The previous controller could name several causes but could adjust only gravity. We compare it on holds and inappropriate gravity adjustments.

| Controller | Held | Combined | Clean | Adjusted gravity incorrectly |
|---|---:|---:|---:|---:|
| New, selected movements | 192 | 192 | 192 | 0 |
| New, fixed taps | 192 | 192 | 190 | 2 |
| New, no test movements | 192 | 158 | 154 | 0 |
| Previous, fixed taps | 180 | — | — | 89 |

**The primary comparison was inconclusive.** Holding the estimator and feedback fixed, selected movements scored more clean passes than fixed taps on two blocks, fewer on zero and the same on 62. The prespecified two-sided exact sign test gives p = .50. Both incorrect adjustments with fixed taps occurred during friction changes and both resolved. The selected controller exceeded the 90% combined target. The 12 extra holds over the previous controller cannot be credited to movement selection.

| Change, 64 each | Previous holds | Clean, selected | Clean, fixed | Clean, no taps | Median confirmation, selected | Median confirmation, fixed |
|---|---:|---:|---:|---:|---:|---:|
| Motor strength | 64 | 64 | 64 | 62 | 400 ms | 380 ms |
| Joint drag | 52 | 64 | 62 | 57 | 340 ms | 360 ms |
| Tip load | 64 | 64 | 64 | 35 | 600 ms | 610 ms |

Confirmation includes the fifth consecutive correct frame. All selected and fixed runs reached this point. Without test movements only 172/192 did. A short correct response need not last through the return test. The previous controller changed gravity incorrectly in 14 motor, 25 drag and 50 load trials.

The pass criterion for motor and drag checks the component. As an additional check after scoring, we reran both probing conditions, verified every recorded score and examined the median estimate over the last changed second. Both methods got the direction right on 192/192. Median absolute error in the motor multiplier was 0.00892 with selected movements and 0.00888 with fixed taps. For drag it was 0.02084 and 0.01397 respectively. The payload estimate represents the effect on motion, with no calibration in kilograms. [Audit data](audit.json) · [Recompute](../../../binary/identify_audit.py).

## Cost of seeking evidence

Both probing methods spent exactly 101.25 in squared test requests per completed run, before clipping. Feedback and test requests combine at the actuator. The median sum of squared commands after tick 160 was 262.875 for selected movements, 261.344 for fixed taps and 31.375 with no probes. The corresponding means for the two probing methods were 271.78 and 272.91. The simulator measures command costs. Electrical energy use remains unknown. If the only goal is holding this rig, the version without probes deserves consideration.

## Earlier starts, scored separately

The following are the known Gravity Lab schedules, each with 128 starts and no silent mid-change shove. We reran the previous controller on drag and reversal and checked its stop frames and outcomes against the original records. The other previous counts come from the [original report](../gravity/report.md).

| Situation | Previous holds | New holds | New clean passes | What happened |
|---|---:|---:|---:|---|
| Drag ×2.1 | 121 | 128 | 128 | Incorrect gravity updates fell from 34 to zero. |
| Motor ×0.68 | 128 | 128 | 126 | Incorrect gravity updates fell from 33 to zero. Two runs briefly chose a different wrong correction. |
| Gravity reversed | 128 | 128 | 127 | One temporary wrong correction under the stricter clean rule. |
| Unchanged rig | 128 | 128 | 128 | No spurious corrections. |

**All 128 reversals passed the original gravity criterion** for strength, return and hold. Median time to the first reversed estimate rose from 140 to 180 ms. Confirming the strength still took 280 ms. Confirming the original field after return rose from 260 to 340 ms. Median peak tilt increased from 2.68° to 3.32°. The normal model stays protected by design. The tracker estimates changes during an episode and retains no new law across restarts.

## Reproduction and limits

[Run the CPU study](../../../binary/IDENTIFY.md#reproduce-the-cpu-study) · [Per-trial scores](scores.json) · [Five recorded comparisons](replay.json) · [Simulator and scoring](../../../binary/identify_check.py)

Fitting and writing the supplement took 1.32 CPU seconds here. Scoring 1,536 episodes including simulation and rendering took 223.37 CPU seconds, excluding the later audit and tests. The run used NumPy floating point on CPU. The 768 fresh controller runs share 64 starts. The other 768 are regression runs. Each score delay is in 20 ms ticks, with −1 for a missing confirmation. The first replay is the first original drag failure in index order. The remaining four follow the frozen selection rule.

This test assumes a calibrated, continuously visible camera, reliable command wiring and one hidden change from a known list while upright. The next milestone 5 test changes microphone placement and payload, allows visible practice, then hides the camera during real and decoy knocks. It will check whether the controller can return to the original setup without losing its earlier blackout skill.
