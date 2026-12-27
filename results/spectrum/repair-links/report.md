# Two-link results and limits

**Later repair.** The [directly measured controller](../direct-links/report.md) removes the numerical motion slopes used here and repeats the blackout comparison. The mechanism-change tests below still use their original approach.

**Measured contribution.** A new integer learner chose acoustic questions by the number of disagreements they separate, grouped measured distributions, and tested matched control interventions. It held 256/256 original starts at 400 ms. Replacing every sound group by one representative changed **zero live commands** on that panel. All 129 complete motion signatures were different. The balance result cannot be attributed to class merging.

[Integer controller](../../../binary/link_spectrum.py) · [Ear](../../../binary/link_spectrum_ear.py) · [Calibration and scorer](../../../binary/link_spectrum_run.py) · [Scores](report.json) · [Ablation](ablation.json) · [Moving microphones](../../../binary/LINK-LISTEN.md) · [Cross-machine transfer](../../../binary/LINK-TRANSFER.md)

## What the learner received

- **Camera.** Simulated 64×64 RGB, 50 Hz. The two colored markers and the contrast threshold of 16 are supplied. Integer weighted positions are calibrated against 512 labelled views. Closest direction and local chord interpolation recover two angles. This is specialized instrument reading.
- **Sound.** Signed stereo packets arrive at every tick, including background noise. There is no live impact flag. The ear learns from 4,096 matched impact and quiet pairs, plus 4,096 background packets. A reset instrument supplies changes in displacement. The signal generator uses resonant strikers. The learner searches 98 energy and lag questions without receiving the frequencies.
- **Motion.** A supplied integer trajectory search tried 56 batches of 1,536 candidates and 18 batches of 1,025 single-command alternatives during training. Each candidate lasted 128 steps, so the search consumed 13,371,648 simulated transitions including repeated candidates. It used labelled calibration trajectories. It did not load the original plan or controller. Ten signed calibration interventions were measured at each of 129 contexts. All ten joint responses enter the equality check. The observer tracks image error, previous commanded torque and impact corrections. It receives no direct motor telemetry.
- **What is conventional.** The supplied pulse search, periodic coordinates, linear superposition, local slopes from finite differences, quadratic cost backup, observer corrections, and 41 possible motor settings remain explicit engineering assumptions. There is no neural backpropagation or gradient training of weights. The local slopes are numerical derivative estimates. Under a prohibition on every form of derivative estimation this remains a partial repair. Mechanics, jitter, rendering, instrumentation and reporting use floating point outside the integer learner. Training is far more data intensive than the old motion fit.

| Original 256 starts, seed 84271601 | Holds |
|---|---:|
| Continuous vision, stereo or muted | 256 each |
| 400 ms gap, stereo | 256 |
| 400 ms gap, muted or reversed microphones | 0 each |
| 400 ms gap, sound without a shove | 0 |
| 600 ms gap, stereo | 164 |

The [original comparison](../av/report.md) held 168 at 600 ms. The new run repeats the old scoring conditions. A separate follow-up replaced equivalent questions by a single representative at every acoustic decision. It reproduced every jointly live command at 400 and 600 ms. The [changed-microphone test](../../../binary/LINK-LISTEN.md) is a sensor test on different layouts, with different results.

## When gravity or the rig changes

The [regime monitor](../../../binary/link_changes.py) compares observations against 15 supplied possible settings measured on the actual simulator. It uses a six-frame integrated joint error and a 24-window memory. It measures the responses of seven candidate motor pulses at frames 6 and 12. The actuator probes every 12 frames after swing-up. A fixed library of causes is an assumption. The controller does not receive the true change time, magnitude or cause.

**Failure of the first rule.** The cheapest pulse separating all 210 ordered regime pairs after rounding to 128 ticks was command 1. It passed only 1/128 strict gravity trials and 0/192 strict mechanism trials. With a supplied command 6 on the same schedules, the corresponding totals were 121 and 177. That observation informed a new rule. [First comparison](active.json)

**Exploratory correction.** For every candidate action, find the smallest max-coordinate distance between any two different measured joint responses. Choose the action with the largest such margin. If error on each reading is bounded by e, a gap above 2e prevents the two observations from coinciding. This is a finite deterministic check, not a bound on the actual closed-loop noise. The minimum gaps measured for actions 0 to 6 were 0, 310, 631, 941, 1,245, 1,542 and 1,830 ticks. This selected command 6. It is the default in the new monitor. The runner preserves the earlier comparison separately.

| New schedules | First separating command | Largest margin |
|---|---:|---:|
| Gravity reversal, strict | 0/128 | 120/128 |
| Motor change, strict | 0/64 | 59/64 |
| Drag change, strict | 0/64 | 57/64 |
| Payload change, strict | 0/64 | 60/64 |

Both methods balanced all 320 of these starts. A strict pass also required the correct late diagnosis, restoration and return to normal per the existing identification judge. The margin method still made premature diagnoses in 4 gravity and 15 mechanism trials. The scorer expresses estimated mass relative to nominal for the existing judge. An earlier development scoring error used absolute mass. The corrected scores shown here were recomputed. [Follow-up](margin.json) · [Runner](../../../binary/link_changes_run.py)

## Replay from the repository root

Use Python 3.12 and NumPy 2.3.5. Each command prints JSON. The acoustic comparison reloads the recorded swing and refits the sensors. The other runs train from the simulator.

~~~sh
python3 binary/link_spectrum_run.py
python3 binary/link_spectrum_audit.py
python3 binary/link_changes_run.py
python3 binary/link_changes_run.py --margin
~~~
