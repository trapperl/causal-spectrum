# Single pendulum repair · calibrated vision, stereo and motor control

**Which mathematics ran?** Exact equality of measured context rows, selection of observations by separating disagreements, and prediction of an untried intervention from the surviving response classes. The replacement used integer operations from incoming camera and sound bytes through action selection. It matched the old four-second result with stereo. This is one simulated mechanism with supplied calibration and a supplied planning objective.

[Controller](../../../binary/body_spectrum.py) · [Camera](../../../binary/body_spectrum_eye.py) · [Hearing](../../../binary/body_spectrum_ear.py) · [Action rows](../../../binary/effect_rows.py) · [Experiment and scorer](../../../binary/body_spectrum_run.py) · [Measurements and witnesses](measurements.json) · [Original score](../body/scores.json)

## What went through the controller

The published 64 starts (seed 67140), push timing, waveform stream, hidden ten frames, joint thresholds and deadlines are reused. A hold needs 20 consecutive settled frames. We reran the original Python learner and control conditions for comparison. Training differs, so this is a paired task comparison, with no claim that the training budgets match.

| Condition | Held before push | Mean end-of-gap error in ticks | Held by 4 s | Held at 8 s |
|---|---:|---:|---:|---:|
| Original stereo | 64 | 15.8125 | 64 | 64 |
| New stereo | 64 | 13.4375 | 64 | 64 |
| New muted | 64 | 944.890625 | 22 | 64 |
| New channels reversed | 64 | 1923.796875 | 0 | 64 |
| New audio classes collapsed into one | 64 | 1119.0625 | 27 | 64 |
| New motor links reversed on inferred states | 26 | 104.609375 | 46 | 64 |
| New motor table without final deduplication | 64 | 13.4375 | 64 | 64 |
| Motor disabled, muted | 0 | 832.796875 | 0 | 0 |

One turn is 4,096 ticks. A break in the inferred links already hurts swing-up, so its change in later recovery includes that earlier failure. The original muted arm had 25 recoveries by four seconds, three more than the new one. Every active condition recovered by eight seconds.

## What did each mechanism contribute?

1. The [context criterion](../../../docs/context.md) compared all 2,304 pixel columns on 512 labelled views. The 1,649 classes include one constant class that accounts for the reduction. Ten probes selected by ordered disagreement separated all 261,632 ordered pairs of distinct calibration labels. The deployed eye uses these probes and local integer interpolation. No marker coordinate, color threshold or renderer geometry enters the learner.
2. For the stereo packet, the supplied candidate questions compare the same magnitude rank in both ears. The learner selected 80 of 128 ranks from measured displacement disagreements. The 166 supported question responses shared two exact normalized distributions. Collapsing the two responses changed 2,469 actions over the runs. Repeated ranks from the same packet are correlated. This tests a timed impact with a designed directional cue.
3. At 16,512 reference pose and speed combinations the simulator measured all three motor effects. The three-action rows gave 283 classes. At 16,512 interleaved combinations the learner first measured only the negative and neutral actions. When the compatible classes disagreed or none matched, it requested the remaining action. On 8,020 combinations it inferred that action from a unanimous measured relation. All 8,020 predictions matched the separate check after evaluation. The initial learner received 91,052 of the 99,072 grid outcomes. This prediction is empirical. Exact substitution is warranted on the declared measured rows only.
4. Reusing only the change in velocity keeps absolute pose and speed separate. Grouping all states by that change alone would be unsafe. The final 33,024 response rows used 283 distinct triples. Expanding those rows back out changed zero values and zero decisions over 12,800 steps. This last reduction saves table entries. It gets no credit for improved balance.

**Supplied choices.** The physical simulator, renderer and reporting use floating point. The learner takes byte measurements and integer calibration labels. Pose labels for camera calibration, grid reset labels, periodic differences, sample timing, the stereo packet boundary, grouping by motor effects, interpolation, goal costs and the 120-step integer value-iteration budget are supplied. No previous motor table, visual detector, gradient update or generated controller is loaded. This tests control, not the old caption or image decoder. These starts were already public. No inference about unseen hardware or a general shared model follows.

## Reproduce

Use Python 3.12 and NumPy 2.3.5. From the repository root run `python3 binary/body_spectrum_run.py` to retrain and print the measurements. From the binary directory run `python3 -m unittest test_effect_rows test_body_spectrum_eye test_body_spectrum_ear`. Eleven tests passed, including a static arithmetic check and separate reconstruction against all 99,072 simulator outcomes.
