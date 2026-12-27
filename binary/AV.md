# Balance through a camera blackout

**Updated controller.** See the [integer balance repair and controls](../results/spectrum/direct-links/report.md) for the version without a fitted motion Jacobian. The interactive lab below replays the original floating-point model.

[Milestone 5](../ROADMAP.md#the-next-build-in-order) · [Scored runs](../results/spectrum/av/report.md) · [Test plan](AV-PROTOCOL.md) · [Trained model](../results/spectrum/av/model.json)

**Can one motor keep two links upright when the picture disappears?** In simulation, yes for a short gap. The controller swung up from rest, took a shove in darkness and stayed balanced in all 256 fresh runs with a 0.4-second blackout. Muting the same runs cost every hold. At 0.6 seconds, 168 held with hearing. At 1 second, only 10 did.

[Listening Lab](LISTEN.md) moves the microphones, changes the tip mass and tests a separate speaker alongside the original exact-copy challenge. Compare immediate return with recall after visible examples.

[Gravity Lab](GRAVITY.md) reuses this checkpoint with a visible camera to estimate an unannounced gravity change and recover the original rule when gravity returns.

## Try it locally

From the repository root, use Python 3.12 to build a single file. Open it in a browser. The page works offline, with no GPU, camera or microphone access.

~~~sh
python binary/av_build.py Blackout-Lab.html
~~~

1. Watch **Run 1**. The solid amber links are the simulated rig. The mint rings show the controller's estimate. The only live picture it gets is the small RGB view.
2. Press **Inspect hit** and **Step** through the interruption. **Speaker** lets you hear the simulated hit. The separate **Model hearing** controls change what the controller receives.
3. Pick **Muted** below the replay. With identical timing, the tip moves while the model still expects the links to be upright. The run crosses the tilt limit before vision returns. Compare **Channels swapped** and **Camera always on**.
4. Try a longer **Outage**, change the direction or point of contact, or press **Cover camera** during the swing. Manual cover adds to the scheduled gap. **Replay** repeats your edits. The four comparison buttons always start from the unedited settings.

The default browser example is run 1, tip, right, 65% strength and 20 missing frames. Browser trials have independent random streams from the scored Python runs. The table below the controls comes from the saved test, only when the checkpoint matches. The [two-machine lab](BRIDGE.md) still tests learning across motors and lamps. This lab isolates sensing with working motor wiring.

## What the controller learned

The [earlier single-link lab](BODY.md) supplied the idea of a common motion estimate. This build trains new parameters for a different mechanism. A shoulder motor has 41 torque choices, from −5 to 5 N·m. The elbow swings freely. The goal, motor limits, sampling period, clock and at-rest launch are given.

| Stage | Supplied | Learned |
|---|---|---|
| [Camera](av_camera.py) | A fixed 64×64 view, two colored markers, a contrast threshold and 512 labeled calibration poses | A least-squares map from both marker centroids to sine and cosine of the two absolute angles |
| [Motion](av_dynamics.py) | Random simulated resets, two applied torques per clip, a periodic function family and velocity-first integration | A rational Fourier acceleration model fitted on 8,192 three-frame clips and selected on 1,024 more. Both velocity and acceleration targets come from measured differences in the images |
| [Hearing](av_world.py) | Two resonant strikers, simulated stereo microphones and 2,048 paired near-upright resets with and without impact | A matrix mapping two signed spectral contrasts to the two changes in joint rate. The targets are measured from the two resulting images |
| [Control](free_plan.py) | A trajectory optimizer, feedback costs, the [motor grid](bridge_model.py) and fixed observer gains | A swing trajectory and time-varying feedback computed from the learned dynamics |

For the motion fit, the elbow angle is relative to the first link. The camera measures two absolute angles. Subtracting the first from the second and wrapping to ±π gives that relative angle. A pair of consecutive images gives the new rates. Three images give the change in rate caused by the second command. The fitter never needs the simulator's rate labels. Calibration uses clean, fixed-view clips. The live images include small angular jitter.

The [streaming controller](av_model.py) predicts the next pose and velocity from its last estimate and motor command. Every 20 ms it checks the incoming sound, including during ordinary motion. It measures the left-minus-right spectral magnitude at 650 and 1,350 Hz. Contrasts of magnitude at most one are discarded. The fitted matrix estimates a rate correction. Multiplying that correction by 20 ms gives the corresponding position change.

When pixels are available, the controller corrects 82% of the wrapped angle discrepancy. It also adjusts velocity from the discrepancy divided by the frame interval. The gain is .25 for small errors and .88 for errors over .003 rad. On the first returning image it uses .12 so it does not attribute the whole blackout's drift to one tick. These gains and the two analysis frequencies were supplied. The live policy has no access to true angles, speeds, the strike schedule, the attack point or the impulse. Only the environment and scorer use those values.

## Feed a sensor stream from Python

With `PYTHONPATH=binary`, call the controller once per frame time. Use a fresh controller for a new start. The first frame is required. At later ticks, use `None` when the camera is covered. The audio packet is always a signed 8-bit NumPy array of shape (2, 160) at 8 kHz. Zero samples represent mute.

~~~python
import numpy as np
from av_model import Controller

agent = Controller.load("results/spectrum/av/model.json")

def choose_torque(frame, pcm):
    # frame is a (64, 64, 3) uint8 image or None.
    return agent.act(frame, np.asarray(pcm, dtype=np.int8))
~~~

The model uses floating point. It stays fixed during each run. It needs visible markers when the camera is on and assumes the trained body, camera geometry and acoustic setup. The test covers short interruptions after swing-up. It does not establish blind launch, generic listening, real-world balance or adaptation to a new payload.

## Reproduce and test

Use Python 3.12.16, NumPy 2.3.5 and Node.js for the browser checks. The first command refits and scores in a separate directory. Omit `--train` and `--out av-repeat` to rescore the published checkpoint in place.

~~~sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python binary/av_train.py --train --score --out av-repeat
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest discover -s binary -p 'test_av*.py'
python binary/av_build.py Blackout-Lab.html
node binary/av_ui_check.js Blackout-Lab.html
~~~

The [replay test](test_av_check.py) sends every browser image and stereo packet from two complete runs through Python. It checks estimates and commands without resetting the controller and checks the physics separately one transition at a time. The [interface test](av_ui_check.js) uses simulated browser controls in Node.
