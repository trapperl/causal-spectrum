# How long can the camera stay off?

**Method disclosure.** This simulation used floating-point training and control, designed visual and stereo cues, and a [planner with numerical derivatives](../../../binary/free_plan.py#L88). It tests the effect of audio on this fitted controller. The [integer world model](../../../GOALS.md) remains a separate goal.

[Try the lab](../../../binary/AV.md) · [Protocol frozen before scoring](https://github.com/trapperl/causal-spectrum/blob/6ec159b8f0732fc942e5f038a851557937eb53c9/binary/AV-PROTOCOL.md) · [Checkpoint](model.json) · [Paired records](scores.json) · [Roadmap](../../../ROADMAP.md)

**A 400 ms gap was short enough in all 256 new simulations.** The double pendulum swung up, took a shove in the dark and finished the hold using a learned motion forecast and a stereo impact sound. All 256 matched muted runs crossed the tilt limit. With uninterrupted vision, both conditions held every time. A false knock without any shove also cost **every** hold in darkness.

The predeclared test required at least 90% success with stereo at 400 ms and a two-sided exact paired sign probability below .05 in favor of stereo. There were 256 wins, no losses and no ties (p = 2⁻²⁵⁵ ≈ 1.73 × 10⁻⁷⁷). This measures the effect of the designed cues within one simulated mechanism. Durations and other comparisons below are descriptive. The 48 development starts were excluded.

## Completed holds out of 256

| Missing camera time | Frames | Shove + stereo | Same shove muted | No shove, background sound |
|---|---:|---:|---:|---:|
| None | 0 | 256 | 256 | 256 |
| 0.1 s | 5 | 256 | 256 | 256 |
| 0.2 s | 10 | 256 | 216 | 256 |
| **0.4 s** | **20** | **256** | **0** | **256** |
| 0.6 s | 30 | 168 | 0 | 256 |
| 0.8 s | 40 | 48 | 0 | 111 |
| 1.0 s | 50 | 10 | 0 | 11 |
| 1.5 s | 75 | 0 | 0 | 0 |
| 3.2 s scheduled | 160 | 0 | 0 | 0 |

Every start reached the scheduled intervention in all 32 conditions. The same 256 starts recur across rows. The longest outages were scheduled through the deadline. Every failure was a tilt violation. A run stops immediately when either link exceeds 0.35 rad (20.05°) during the hold, even if it could later recover. A success also requires the final second to stay within 0.08 rad (4.58°) and no speed violation at any time.

The point of contact mattered. At 0.6 seconds the stereo controller held **55/128 elbow hits** and **113/128 tip hits**. The impulse ranges differ between sites. The two strongest quarters of the normalized strength range accounted for all 40 muted failures at 0.2 seconds.

## What did the sound contribute?

| Sensor condition | Held | Median peak tilt | 95th percentile peak |
|---|---:|---:|---:|
| Exact joint state throughout | 256 | 2.25° | 7.99° |
| Noisy joint state throughout | 256 | 3.90° | 8.11° |
| Continuous camera and stereo | 256 | 2.31° | 8.01° |
| 400 ms gap, stereo | 256 | 4.23° | 8.67° |
| Same gap, muted | 0 | 21.41° | 24.68° |
| Same gap, mono | 0 | 21.41° | 24.68° |
| Same gap, channels reversed | 0 | 21.22° | 22.88° |
| Same gap, quiet without contact | 256 | 0.80° | 1.66° |
| Same gap, false knock without contact | 0 | 21.23° | 23.05° |

Peaks include the failure frame. All conditions share one learned trajectory, feedback law, torque grid and working shoulder motor. The two direct controls supply joint angles and rates instead of the camera and audio. All other live decisions use images, sound, timing and past commands.

Two simulated strikers resonate at different frequencies. Channel balance cues direction and noisy amplitude cues impulse strength. The model estimates a change of velocity from the two spectral contrasts. Mono makes both contrasts zero. Reversing channels reverses the correction. With no picture, a false knock has the same evidence as a true one. The controller acts on it and destabilizes the rig. Distinguishing identical packets at the moment of impact would require another source of evidence. A new test can vary microphone placement, let the controller observe its past reliability and measure how much that helps.

## Why an extra 200 ms matters

The model gets only one brief impact cue. Afterwards the motor and its internal prediction receive the same commands, so a wrong estimate can drift from the true state even as the controller thinks it is correcting the motion. Near upright, the fastest growing local error mode of the fitted dynamics multiplies by **1.178 per 20 ms**. That corresponds to doubling in about **85 ms**. The calculation is a local approximation for equal inputs without a new observation.

~~~python
# Run from the project root with PYTHONPATH=binary.
import json
import numpy as np
import bridge_rig

with open('results/spectrum/av/model.json') as f:
    rig = json.load(f)['rig']
h = 1.e-6
x = h*np.eye(4)
A = (bridge_rig.predict(rig, x, 0.)-bridge_rig.predict(rig, -x, 0.)).T/(2*h)
rho = max(abs(np.linalg.eigvals(A)))
print(rho, .02*np.log(2)/np.log(rho))
~~~

| Stereo with shove | Reached last hidden frame | Median angle error then | 95th percentile |
|---|---:|---:|---:|
| 0.1 s | 256 | 0.08° | 0.26° |
| 0.2 s | 256 | 0.20° | 0.65° |
| 0.4 s | 256 | 1.00° | 3.62° |
| 0.6 s | 251 | 4.74° | 16.72° |
| 0.8 s | 133 | 11.88° | 22.11° |
| 1.0 s | 35 | 14.85° | 20.70° |

Error is the larger absolute wrapped error of the two link angles. Later rows exclude earlier stops, so their medians are conditional. At 400 ms only 130 muted runs reached the measurement tick, with median error 16.95°. All 256 starts still count for the primary outcome.

## Scope and reproducibility

Calibration used 512 labeled marker poses, 9,216 three-image clips with two motor commands each and 2,048 paired acoustic examples. The controller receives no direct rate labels during motion fitting. Synthetic resets, marker colors, resonant bands, optimizer, timing and observer gains were supplied. The model assumes the calibrated view and payload. This test does not combine sensing with the separate [lamp and motor reversal experiment](../bridge/report.md).

On the CPU run with Python 3.12.16 and NumPy 2.3.5, fitting and writing the **29,945-byte** model took 2.36 process seconds. Evaluating and saving 8,192 trials took 302.29 process seconds, including rendering, physics, noise and scoring. The file size excludes runtime memory and code. The model uses floating point. No GPU or transformer comparison is involved.

[Run the commands and replay tests](../../../binary/AV.md#reproduce-and-test). Seed 84271601 and row order come from [setup](../../../binary/av_check.py). In [scores.json](scores.json), each outcome character and corresponding stop tick describe one start. Codes 0, 1, 2 and 3 indicate success, excess speed, excess tilt and final-second failure. The arrays of angle summaries give median and 95th percentile in degrees. Site counts are elbow then tip. Strength bins split the normalized range into four equal widths.
