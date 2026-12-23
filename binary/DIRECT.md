# 064 · Can a memory of bits predict what a push will do?

[061–063 results](CARRY-RESULTS.md) · [Integer learner](direct_memory.py) · [Simulator and controls](direct_control.py) · [Runner](direct_experiment.py) · [Checks](direct_audit.py)

Watch a moving double pendulum for a moment. Would the shoulder angle increase if the motor pushed left? What about right? Would the elbow bend further? The model must answer before seeing either future.

In 062 the learner estimated physical properties and the evaluator supplied the equations to turn them into a forecast. Here the learner predicts changes in sensor readings directly. It has no equations, length readings, mass labels, friction measurements, neural weights or backpropagation. The model learns by storing action-conditioned examples and counting outcomes among similar histories. It is a small test of a world model, limited to two actions and two horizons.

## What the learner does

1. **Read.** Take four successive samples of shoulder angle, relative elbow angle and both rates. These are 16 signed integers, with angles in milliradians and rates in milliradians per second.
2. **Encode.** Sort the training values for each coordinate. Keep the values at integer indices jN/8 for j = 1 through 7, counting from zero. Record seven answers per reading, each asking whether the reading meets or exceeds a threshold. Crossing one more threshold changes one more bit. Each complete history occupies 112 bits.
3. **Remember.** Store the history in the bank for the push that followed it. Store four more bits saying whether each of the two angle readings increased from the last sample after 0.20 and 0.50 seconds. Equal readings count as no increase. Training shows only one push per body.
4. **Predict.** For each possible push, XOR the new history with the stored ones and count differing bits. Take the 15 closest histories for that push, breaking ties by training order. Predict an increase if at least eight neighbors recorded one. Repeat for both joints and both times. Both sets of answers are frozen before any future movement is observed.

The [original mathematical question](../docs/context.md) asks which distinctions can be discarded without changing the answers in relevant contexts. This experiment uses approximate similarity. Its key test is whether the proposed action changes a forecast in the right way. There is no eigensolver or guarantee of equivalence for noisy histories.

The learner uses integer sorting, comparisons, bit packing, XOR, population counts and votes. The simulator, sensor noise, conversion to integers, numerical baseline, timing and statistical analysis use floating point. A 4,096-example memory contains 57,344 bytes of packed histories, 2,048 bytes of packed outcome labels and 112 integer thresholds. Training order encodes the action. These counts exclude work arrays, padding during search, file encoding and runtime overhead. No speed or energy claim follows from storage alone.

## Test bench

Use 16 independent blocks, each with 4,096 training bodies and 128 new test bodies. Draw lengths, mass and friction independently over the [062 ranges](CARRY-HIDDEN.md). Training and test use separate random streams. Every body starts hanging at rest, with a passive elbow and a shoulder motor. Run eight random holds of six 20 ms steps each. Choose each torque uniformly from −2 to +2 N·m in 0.25 increments. Read at ticks 36, 40, 44 and 48. Add independent Gaussian noise with standard deviations 0.002 rad and 0.02 rad/s, then round to the nearest thousandth.

Training bodies are independent and in random draw order. Assign the first half −0.75 N·m and the second half +0.75 N·m. At test time, fork the same physical state after the last sample and apply each of the two constant torques for 25 ticks. Both forks receive the same noise at each horizon. Score all 2,048 bodies including difficult cases. Angles use the simulator's unwrapped coordinates. Left and right name torque signs.

During development we compared torque magnitudes 0.25, 0.50, 0.75, 1.00 and 1.50. Strong pushes made the action alone very predictive. Weak pushes made ignoring the action more competitive. We chose 0.75 to keep both sources of information relevant. Development examples and the two-block pilot are excluded from scored results.

## Matched controls

| Method | What changes |
|---|---|
| packed | Seven thresholds per reading and separate votes for the two actions |
| median | Only the central threshold per reading, giving 16 bits per history |
| floating | Standardized Euclidean distance on the same 16 sensor integers, using training standard deviations. Same 15-neighbor voting rule |
| no_action | Pool the two banks and give the same forecast for both actions |
| action_only | Ignore the history and use the majority outcome for each action over its entire bank. Ties predict no increase |
| shuffled | Permute training outcomes within each action bank, preserving action frequencies and outcome distributions |
| inertia | Extrapolate the sign of the last measured rate, independent of push or time |

## Decisions fixed before the scored run

The primary score, **joint**, requires all four 0.20-second predictions correct on the same body. The shoulder and elbow scores require both actions correct for that channel. Left and right require both channels correct for that action. The **effect** score checks whether changing the action changes the answer for each channel. It can pass with both directions reversed. **Later** requires all four signs at 0.50 seconds. **Trajectory** requires all eight signs at both times. No score measures the exact path between readings.

- **Does a direct integer predictor use both history and action?** Require joint success of at least 60% and supported gains over no_action, action_only, shuffled and inertia. Report every comparison even if one fails.
- **Did preserving more of the reading help?** Require supported joint and trajectory gains over median. Separately test a practical five-point tolerance to floating on joint. Require packed minus floating less twice its paired standard error to exceed −5 percentage points. Report the actual difference and uncertainty even on a pass.
- **Does prediction extend in time?** As a secondary test, require trajectory success of at least 40% with supported gains over no_action and action_only. Report later, effect and the separate channel and action scores.

For each comparison take the mean of 16 paired block differences in rates. One standard error is the sample standard deviation divided by four. A gain beyond two standard errors supports improvement, a loss beyond two is adverse, and otherwise the difference is inconclusive. The comparisons are exploratory with no multiple-testing adjustment. This is interpolation over new bodies. It does not establish free-running rollouts, continuous motion accuracy, discovery of mechanical parameters or a controller.

## Reproduction and inspection

Use Python 3.12 and NumPy 2.3.5. Development bases are 15,100,000–15,109,999. Pilot timing and blocks use 16,299,400 through 16,299,600 at stride 100. Smoke and full-size timing use 16,299,800 and 16,299,900. Scored bases are 16,300,000 + 100j for j = 0 through 15. The [CPU smoke reference](direct-results/cpu.json) includes 10,000 shared fixture costs and 131,072 packed distances, including the median variant. The CPU and GPU must agree exactly on all 141,072 integers. Each scored block checks 1,128,576 costs including the fixture.

The host replays block zero. The independent reviewer samples block 14. Recompute 56 scores and 48 paired comparisons. The [audit](direct_audit.py) checks all predictions against observations and verifies that the exported outcome bits agree with the checkpoints. Each body has one byte per method and one observed byte. From least significant bit, the order is left shoulder, left elbow, right shoulder and right elbow at 0.20 seconds, then the same at 0.50 seconds.

To try the exported block-zero predictor with only NumPy and the integer module, run from the repository root after results arrive.

~~~sh
PYTHONPATH=binary python - <<'PY'
import json
from pathlib import Path
import numpy as np
from direct_memory import Memory

row = json.loads(Path("results/064-direct-prediction/model.json").read_text())
model = Memory.restore(row["memory"])
bits = model.predict(np.array(row["examples"], dtype=np.int32))
assert np.packbits(bits, bitorder="little").tobytes().hex() == row["predictions"]["packed"][:16]
print(bits[0].astype(int))
PY
~~~

The first axis of the printed array selects the horizon, the second selects the push and the third selects the joint.
