# Diagnostic Lab · Which part of the rig changed?

[Milestone 5](../ROADMAP.md#the-next-build-in-order) · [Results](../results/spectrum/identify/report.md) · [Frozen test](IDENTIFY-PROTOCOL.md) · [Trained corrections](../results/spectrum/identify/model.json)

When joint friction changed in [Gravity Lab](GRAVITY.md), the controller could name the cause but only knew how to compensate gravity. It adjusted the wrong setting on 34 of 128 starts and lost seven holds. This version can change its prediction and control for gravity, motor strength, joint drag or the load at the tip. It keeps the original ordinary-gravity checkpoint intact.

[Listening Lab](LISTEN.md) uses these same learned payload corrections with moved microphones, a camera blackout and three types of knocks.

## Try the recorded comparisons

From the project root, package the five saved pairs using Python 3.12. Open the HTML file in a browser. It runs offline and does not use your camera or microphone.

~~~sh
python binary/identify_build.py Diagnostic-Lab.html
~~~

1. Start with **Extra drag**, the first of the seven old failures in trial order. Select **Change**, then **Step** or play at ¼ speed. Both controllers see the same initial setup. The timeline shows which correction each actually applies.
2. Compare the motor requests under the two pendulums. The small bars show the extra movements used to learn about the mechanism. The total command also includes whatever the controller needs to balance.
3. Jump to **Return** and **Shove**. The model has to recognize normal operation again and balance through one more hit. The previous controller stays at its last recorded pose if its trial ended early.
4. Try both **Lighter tip** and **Heavier tip**. The model gets the direction of the change from its response to movement. The displayed mass is supplied to the viewer only. The controller fits the change in motion without producing a kilogram reading.

To simulate four new paired recordings instead, install NumPy 2.3.5 and choose a nonnegative seed. This leaves all published scores untouched.

~~~sh
OPENBLAS_NUM_THREADS=1 python binary/identify_build.py New-Diagnostic.html --seed 98321
~~~

## Learned and supplied parts

The original [camera model](AV.md) provides the marker readout, the normal nonlinear dynamics, the swing-up plan and the stereo impact response. The new [calibration bench](identify_load.py) uses 4,096 matched clips. Each has two shared images followed by three possible next images, all under the same command. One branch uses the original .45 kg tip, another uses 1.05 kg and another .13 kg. Simulated resets, labeled branch order and known commands are supplied. The regression gets images and commands. Its rate targets are differences of camera displacements divided by 20 ms. It learns a separate local response for the two load directions.

The [online controller](identify_model.py) linearizes the original trained law about upright. The effects of changing gravity, torque and drag come respectively from the pose, command and rate columns of the rate increment. The two learned payload maps complete the five possible corrections. All five act on a vector of two angles, two angular rates and one command. One change at a time is assumed. Only the simulator knows which one occurred.

For each candidate, let $x$ be its predicted change in both visible angles and $y$ the error of the original motion forecast. The best scalar correction and improvement in fit are

$$
a = \operatorname{clip}\left(\frac{x^T W y}{x^T W x}\right), \qquad
G = 2a x^T W y - a^2 x^T W x.
$$

The weight matrix $W$ accounts for consecutive errors sharing camera frames. The algorithm checks 8, 13 and 30 transitions and prefers a longer usable window. It rejects a poor fit even when one hypothesis wins by a wide margin. Window lengths, allowed scales, evidence thresholds and confirmation counts are supplied. A reversal can trigger faster action. Returning to normal requires evidence against the current adjustment. If an impact produces a large unexplained jump, the controller waits for new observations.

The winning correction changes the state forecast and the feedback gain. The gain table solves the same local quadratic control objective as Gravity Lab, including the original gain at the normal setting. Leaving the original coefficients untouched makes recall possible. No persistent new parameter is stored across runs.

## Why move the motor to ask a question?

The [planner](identify_probe.py) compares 45 motor patterns using five representative local models. For each pattern it simulates four blocks from upright, then examines short windows ending at each position in the last block. If two proposed changes produce nearly proportional displacements, even a large response tells little about which one happened. It subtracts the part of a candidate's predicted motion that the closest alternative could reproduce by rescaling. The score favors a large remaining difference and penalizes large predicted tilts. The planner uses a representative heavy load for the payload category. The online estimator handles both load directions.

At each 12-tick boundary the current setting chooses a precomputed pattern. A block lasts 240 ms. Alternating polarity reduces sustained drift. Every pattern spends the same squared request budget as one 1.5 N·m tap. The last partial block uses the same single tap. The budget concerns extra requests before clipping. It is separate from total motor commands or physical energy. The [comparison](../results/spectrum/identify/report.md) isolates the contribution of changing the probe from the contribution of changing the estimator.

## Run the live controller from Python

Set `PYTHONPATH=binary`. Initialize once at rest near the downward pose. Each tick takes a visible 64×64 RGB image and optionally the 2×160 signed 8-bit stereo packet for the preceding interval. Keep the same instance when a change is suspected.

~~~python
from identify_model import Batch
from identify_score import load
from identify_check import OUT

checkpoint, bank = load(OUT)
policy = Batch(checkpoint, bank, count=1, probe='selected', horizon=700)

def decide(rgb, sound):
    command = policy.act(rgb[None], sound[None])
    names = ['normal', 'gravity', 'motor', 'drag', 'heavier tip', 'lighter tip']
    return float(command[0]), names[policy.tracker.kind[0]]
~~~

## Reproduce the CPU study

Use Python 3.12.16 and NumPy 2.3.5. Node.js is only needed for the UI checks. The first three commands place a new run in a separate directory. The unit tests also check the committed recordings and scores.

~~~sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python binary/identify_score.py --train --score --out identify-repeat
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python binary/identify_audit.py --out identify-repeat
python binary/identify_build.py Diagnostic-Lab.html --source identify-repeat
node binary/identify_ui_check.js Diagnostic-Lab.html
OPENBLAS_NUM_THREADS=1 python -m unittest discover -s binary -p 'test_identify*.py'
~~~

This is a simulation with a calibrated camera, a visible frame every tick and reliable wiring. The correction models are local to the upright hold. The controller does not learn the category list or invent the motor patterns. It has yet to handle multiple simultaneous changes, a changing camera or an unseen mechanism.
