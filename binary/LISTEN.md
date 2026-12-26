# Listening Lab · Would you trust this knock?

[Milestone 5](../ROADMAP.md) · [Results and failures](../results/spectrum/listen/report.md) · [Frozen protocol](LISTEN-PROTOCOL.md) · [Trained calibrations](../results/spectrum/listen/model.json)

A double pendulum balances upright. Its camera goes dark for 400 ms. A knock reaches two microphones. If the controller compensates for a shove that never happened, its own motor can knock it over.

## Try three matched recordings

Run this from the repository root with Python 3.12. Open the file in a browser. The replay works offline. It uses no local camera or microphone.

~~~sh
python binary/listen_build.py Listening-Lab.html
~~~

1. Choose **Real shove** and press **Play**. Both controllers get the same stereo packet. One has practiced with the new microphones. The other still interprets the sound using the original stereo model.
2. Choose **Fake knock** and press **Knock**. A speaker plays the same kind of sound from another location without touching the pendulum. Compare the two controllers' motor requests and click **Hear knock ×3**.
3. Choose **Exact copy**. This time every audio sample matches the real shove, but there is no contact. Use **Step** to see how the controller's prediction and the physical links separate. The viewer sees both. Only the prediction is available to the controller in the dark.

All three recordings show the first scored start. The simulator changes the 0.45 kg tip to about .31 kg at the upright handoff. The controller predicts the effect of the weight without estimating a value in kilograms. The results table includes every layout, including the one the controller mistook for the original.

## What it learns

**Visible practice.** Each of 96 short clips starts with two shared frames. From the same reset and motor command the learner sees a quiet continuation and a continuation with sound. This paired bench makes the change in angular rate observable from the displacement difference divided by 20 ms. We supply the reset pairs, the camera calibration and the two frequency bands. The learner sees no contact labels, microphone coordinates or payload weights.

**Motion.** During practice, quiet motion can disagree with the [original camera model](AV.md). The learner projects the discrepancy on the two local response maps trained in [Diagnostic Lab](IDENTIFY.md), chooses the better fit and recomputes balancing feedback. All comparisons share this step. The rig has ordinary command wiring.

**Hearing.** The [learner](listen_model.py) measures energy in two bands and keeps the stronger band. The log ratio of channel amplitudes and the cosine and sine of their phase difference describe the sound's direction. Of the five closest practice examples in that band, at least three must show a change in joint rates larger than .13 rad/s in Euclidean norm. Packets with measured amplitude at most one are ignored. On acceptance, the controller fits the observed rate change per unit amplitude to the moving neighbors by least squares. This is a vote from visible experience, with no programmed rule for which side to trust.

**Return.** The original calibration remains protected. If it predicts the rate changes on the first 12 visible pairs with root mean squared error at most .15 rad/s, the learner selects it. Otherwise it fits a replacement local calibration when enough practice is present. With only a short probe it keeps the last one. Each session holds the original and at most one local calibration. There are 24 independent sessions in the saved benchmark. The system receives a chance to check its calibration between tasks. It cannot identify the original reliably from an unexpected knock alone.

## Run a controller on a sensor stream

With NumPy installed, set `PYTHONPATH=binary`. This example uses the first saved session. A new `Batch` begins at the downward start of an episode. Give it a 64×64 RGB image at tick zero and either an image or `None` on each subsequent 20 ms tick. Stereo packets have shape (2, 160) with signed 8-bit samples at 8 kHz.

~~~python
import json
import numpy as np
from listen_check import OUT, load
from listen_model import Batch, Session

base, load_maps = load()
calibrations = json.loads((OUT/'model.json').read_bytes())
session = Session(base, load_maps, calibrations['slots'][0])
controller = Batch(base, [session.active])

def decide(frame, packet):
    pixels = None if frame is None else frame[None]
    torque = controller.act(pixels, np.array([frame is not None]), packet[None])
    return float(torque[0]), bool(controller.react[0])
~~~

To change setups, call `session.practice(images, commands, packets)` before a new episode and construct a fresh `Batch` from its active calibration. The images have shape (N, 4, 64, 64, 3), with two common views followed by quiet and sounding continuations. Commands have shape (N,) and packets (N, 2, 160). The [bench](listen_world.py) produces this input. The simulation tests a weight change after the swing up. The new feedback acts from tick 160.

## Reproduce the study

Python 3.12.16, NumPy 2.3.5, CPU. Node.js is needed only for the playback checks. Use a separate output folder to preserve the committed evidence.

~~~sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python binary/listen_score.py --out listen-repeat
python binary/listen_build.py Listening-Lab.html --source listen-repeat
node binary/listen_ui_check.js Listening-Lab.html
OPENBLAS_NUM_THREADS=1 python -m unittest discover -s binary -p 'test_listen*.py'
~~~

The checks include replaying identical packets with different visual practice, comparing the restored controller with the original through a blackout, reproducing the saved calibrations and verifying each illustrated action against the paired recording. The simulator has no echoes or unrelated background conversations. These results concern its specific spatial cues and paired resets.
