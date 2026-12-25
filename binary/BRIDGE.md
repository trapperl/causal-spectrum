# One controller, two worlds

[Roadmap](../ROADMAP.md#the-next-build-in-order) · [Results and costs](../results/spectrum/bridge/report.md) · [Trained adaptive controller](../results/spectrum/bridge/adapt/model.json) · [Replay](bridge_replay.py)

A motor sometimes reverses. A control panel sometimes swaps A with B and C with D. Can watching one machine teach a controller when to expect trouble on the other? This lab combines the [single-motor double pendulum](LIVING.md) and [four-button system](WORLD.md) through one learned predictor and decision rule. It runs on CPU.

For a different test of the same motor, [turn off the camera and listen for a shove](AV.md). The new lab uses reliable wiring and learns its two-link motion predictions from video and applied commands.

## Try the trained model

From the repository root with Python 3.12 and NumPy 2.3.5, build the standalone page and open it in a browser.

~~~sh
python binary/bridge_build.py Two-Worlds.html
~~~

**Select Compare transfer.** Session 2 is the first of 32 in the first follow-up block where sharing helped both machines. Select **Practice on both** and **Local practice** to watch the same starts, goals, disturbances and intermittent faults. Each receives 512 practice commands. The shared controller balances both links and solves 27 lamp goals. The local control falls and solves 24. Select other sessions, including ties and losses. The two buttons show results of unedited simulations. A shove or a manual press changes the live run.

**Use free play to try your own intervention.** The lab opens on run 5, the first successful development swing for the shared controller. Start with run 1 to see a miss. Shove the mechanism or click a goal light to change what the controller is trying to accomplish. A lamp puzzle allows exactly two presses at a fixed switch setting. Each goal edit restarts those two presses. You can override the switch setting for a manual press. Arbitrary goals can be unreachable.

- **Other task only** removes all local fault practice. The local clean calibration stays. Try **Assume no faults** on the same run.
- **Both tasks** pools two histories. **Double local practice** gives the same number of commands from one task. Try **Changed pattern** to see how a learned expectation can fail.
- **Identify the pattern** uses four memories and a normal-operation hypothesis. Its display shows which memory best explains the recent sensor readings. In free play the additional histories come from the follow-up checkpoint while the original circuit stays fixed. **Compare transfer** uses the actual follow-up circuit, checkpoint and held-out sessions.

The HTML embeds the checkpoint and simulators. The controller receives sensor values and requested actions. Only the simulator applies the hidden fault and the display shows it after the action. No network, microphone or GPU is required.

## Use the same controller from Python

Set `PYTHONPATH=binary` from the repository root. A stream begins with `start`. Follow every `decide` with `update` using the actual observed result. A new stream resets the recent history and confidence weights. The trained response models and histories stay intact.

~~~python
from bridge_adapt import Adaptive

agent = Adaptive.load("results/spectrum/bridge/adapt/model.json")
agent.start("lamps")
choice = agent.decide(9, (3, 2), setting=4)
print(choice)  # command, reversal probability and two next-state predictions
agent.update(7)  # example sensor reading, replace with what the machine did
print(agent.decide(7, (3, 1), setting=4))
agent.update(3)

agent.start("rig")
print(agent.decide([3.141592653589793, 0., 0., 0.], 0))
~~~

Lamp observations and goals are four-bit masks. The goal tuple also states how many presses remain. On the pendulum, pass shoulder angle, relative elbow angle and their rates in radians and seconds. The second argument is the desired point on the trained motion trajectory, with 160 and later regulating upright. The rig has one learned swing-up trajectory. Only lamp targets can be changed arbitrarily.

## Replay a workflow

~~~sh
python binary/bridge_replay.py
~~~

The [recorded readings](../results/spectrum/bridge/workflow.json) come from free play run 5 in adaptive mode. Each event stores the sensors before the action, goal or trajectory index, remaining presses, switch setting, requested command, probability in units of 1/4096, new reading and inferred response. The replay checks 260 motor commands and 64 presses, switches back to the motor, serializes the combined controller and checks both streams again. The saved run balances and reaches 29 of 32 goals. That example is separate from the benchmark. With Node installed, `python binary/bridge_replay.py --record fresh.json` captures another copy and checks JavaScript against Python.

## What the two machines share

The [controller](bridge_model.py) gets two forecasts for a requested command. It compares observed angular rates to the two predicted rate pairs on the rig, or compares four lamp bits by Hamming distance on the panel. The closer forecast votes for normal or reversed operation. A tie is unknown. The last eight votes form a common history even though the raw sensor values have different meanings.

For each possible history length, smooth its reversal count with two votes at the probability from the shorter history. Start at one half. Counts come from sensor evidence, with no ground-truth fault labels. Unknown outcomes occupy time but supply no target count. Every available action gets the same expected-loss calculation, weighting its nominal cost and the cost of its reversed alternative.

The [adaptive version](bridge_adapt.py) keeps four separately trained tables. After a clear reading it multiplies each memory's weight by the likelihood of that reading. A small probability reserve lets another memory recover after a switch. Only the active history and weights change during a session. It can adapt to familiar faults without permanently modifying what it learned.

The clean dynamics, action vocabulary and goal costs remain specific to each machine. The [rig](bridge_rig.py) fits nonlinear motion, plans a trajectory and learns feedback from that fit. The action cost is absolute deviation from the feedback request. The [lamp model](world_model.py) learns state-dependent toggles. The first press uses the best nominal continuation and the second replans from the resulting lights. The common controller learns transferable timing. It does not infer gravity from lamps or Boolean logic from motion.
