# Gravity Lab · Notice a change and remember the old rule

[Roadmap](../ROADMAP.md#the-next-build-in-order) · [Scored results](../results/spectrum/gravity/report.md) · [Frozen test](GRAVITY-PROTOCOL.md) · [Original checkpoint](../results/spectrum/av/model.json) · [Follow-up on the seven friction failures](IDENTIFY.md)

The camera stays on. After the double pendulum swings up, gravity silently reverses, returns to normal and a shove hits the rig. No one tells the controller when. The goal stays fixed above the shoulder. Can the model distinguish a change in the world from a mistake in its own prediction?

## Watch it

Build the offline viewer from the repository root and open the HTML file. The saved episodes need Python 3.12 to package. They run in a browser without Python, internet, a GPU or camera access.

~~~sh
python binary/gravity_build.py Gravity-Lab.html
~~~

- Select **Full reversal**. At **Change** pause and step through the first few observations. Orange is the simulator setting. Mint is the new controller's estimate. Blue is the frozen controller, which continues to expect downward gravity.
- Select **Return** to see the model recover the original setting. Watch for the shove later in the run. Both replays stop at the first missed hold. The final pose of a stopped recording remains visible.
- Compare **No change** and **Weaker reversal**. Each pair is the first scored start for that condition. The graph uses positive numbers for downward gravity and negative for upward.

These are recorded decisions. To generate three fresh pairs with new hidden timings, install NumPy 2.3.5 and use any nonnegative seed. The new recordings leave the scored runs intact.

~~~sh
OPENBLAS_NUM_THREADS=1 python binary/gravity_build.py Another-Run.html --seed 440236
~~~

## What is actually learned?

The [camera lab](AV.md) fitted a motion law on ordinary gravity using videos and motor commands. Its 29,945-byte checkpoint stays unchanged. The new [online estimator](gravity_model.py) fits a signed scalar from the current stream. The model receives no examples of reversed gravity during its original training. Development included simulations of reversals to design the estimator. The programmed hypotheses, bounds and controller design are part of the method.

At rest with no torque, the learned map still predicts acceleration away from upright when a link is tilted. We treat that contribution as gravity. Near exact vertical it vanishes, so changing gravity can be invisible. A 20 ms motor tap of alternating sign every 240 ms creates a small deflection. Both probing controllers add the same ±1.5 N·m before clipping and rounding. An ablation removes the taps.

### Which part changed?

Each frame gives two marker positions. The calibrated camera maps them to absolute link angles. Wrapped differences recover rates at the previous frame under the simulator's velocity-first update. Evaluate the fixed predictor at that pose several ways to isolate three possible contributions.

| Hypothesis | How to extract its predicted displacement |
|---|---|
| Gravity | Set velocity and torque to zero. Subtract the starting pose. |
| Motor strength | Subtract the zero-command forecast from the commanded forecast. |
| Viscous drag | With no motor, compare opposite velocities. Subtract the free displacement from the odd part of the prediction. |

Define $d$ as measured displacement minus the original forecast. Let $x$ be one candidate's contribution. A scale $s$ predicts a discrepancy of $(s-1)x$. Over nine transitions, fit each candidate separately by generalized least squares.

$$
\hat{s} = 1 + \frac{x^T Wd}{x^T Wx}, \qquad
W = (DD^T + 0.003 I)^{-1}.
$$

Here $D$ takes second differences over eleven positions. Neighboring residuals share camera errors, so the estimator weights them jointly, summing over both links. This approximates the measurement covariance. The controller bounds the scales, compares reductions in weighted squared error and abstains when evidence is weak. Motor and drag compete as explanations. Only the field estimate controls replanning. An impact that no allowed gravity can explain in a single frame blocks the field update until the affected transition has left the window. The window rolls continuously, so a strong shift can become visible in less than nine new frames.

### How control changes

[Prediction and feedback](gravity_control.py) multiply only the estimated gravitational contribution. The model preserves its learned motor, drag and inertial terms. The upright controller uses feedback gains computed from the learned law by linearization and a finite-horizon Riccati recursion on 67 grid points. It interpolates between gains as the continuous estimate moves. Reversal makes the fixed target passively stable, yet feedback designed for the original unstable equilibrium can still drive it away.

The normal-gravity rule is protected by construction. Returning to within .14 of the original scale restores its exact gain. We test whether the controller recognizes the return quickly enough to use that rule successfully. This is online parameter estimation with a protected baseline. There is no new end-to-end training, no learned catalog of arbitrary universes and no persistent new memory after restarting the process. Observation and control use floating point on CPU.

## Use the controller

With `PYTHONPATH=binary`, initialize once for a stream beginning at rest near the downward pose. Supply one 64×64 RGB frame per tick and optionally the latest stereo packet. There is no switch or gravity argument. Do not reinitialize on change.

~~~python
import json
from pathlib import Path
from gravity_model import Batch

checkpoint = json.loads(Path("results/spectrum/av/model.json").read_bytes())
controller = Batch(checkpoint, 1)

def choose(frame, pcm):
    # uint8 image and signed int8 stereo samples with shape (2, 160)
    command = controller.act(frame[None], pcm[None])
    return float(command[0]), float(9.81 * controller.scale[0])
~~~

The [simulator](gravity_check.py) supplies ground truth only to its own dynamics and scoring code, except in the explicitly informed comparison. The tracker has access to the clock, past commands, camera and stereo input. It gets a visible frame every tick. Combining hidden field changes with camera loss remains untested.

## Reproduce

Use Python 3.12.16, NumPy 2.3.5 and Node.js for the interface check. Save a fresh evaluation outside the committed results.

~~~sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python binary/gravity_score.py --out gravity-repeat
python binary/gravity_build.py Gravity-Lab.html --source gravity-repeat
node binary/gravity_ui_check.js Gravity-Lab.html
OPENBLAS_NUM_THREADS=1 python -m unittest discover -s binary -p 'test_gravity*.py'
~~~
