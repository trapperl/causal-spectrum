# 011 · Hidden lamps

[Experiment design and model APIs](BRIDGE.md) · [4090 report](../results/011-adaptive-world/report.md) · [Trained transition model](../results/011-adaptive-world/model.json)

## Watch a decision

Open [bridge-lab.html](bridge-lab.html) from a local checkout in a modern browser. It is self-contained. The simulator recreates the first machine from the CPU development run at 1298100. Its switch settings were held out when the model was fitted. The 64 episodes cover each possible start at four settings.

Each row of four bits displays lamp 1 first. Only two lamps are visible to the policy. The estimate combines those readings, the previous button presses and the transition model. Weights on the right show which states are still plausible. The largest weight wins the displayed estimate. The planner weights its actions over the entire distribution.

- Select **Reveal state** to see the simulator's actual state before and after the press. Hiding or showing these answers cannot affect a decision.
- Switch between **Plan ahead** and **Greedy**. Both infer the state, but only the first accounts for later targets when choosing a button.
- **Last seen + plan** uses the last observation of each lamp, initially off. All three methods have the same targets and sensor masks. They can reach different states.
- Step through episode 1. At press 3 the planner's best state estimate is wrong. It recovers on the next reading. After 16 presses it scores 50 of 64 lamp matches, versus 47 for greedy and 41 with last-seen memory.

This runs the inference and planning algorithms on a fitted model. The display speed is for inspection. It does not stream the GPU or retrain the JEPA. The [cross-language test](test_tracking_lab.py) checks all three trajectories for every episode against Python, including the full sequence of belief weights for the long-horizon planner. Node.js is optional for that check.

## Use the standalone result

The [saved model](../results/011-adaptive-world/model.json) describes the first evaluation machine. The Python client needs NumPy and the model code. Run from the project root.

~~~sh
M=results/011-adaptive-world/model.json
python binary/world_cli.py predict "$M" --state 0 --switches 9 --button 0
python binary/world_cli.py tools
~~~

For an application with a known state, pass the lamp mask straight to the model. For an image-based application in this domain, use the JEPA to decode the current state and query that same transition model. The simpler path performed better than another fitted head on top of the forecasts.

## Recreate the JEPA attachment without a GPU

The GPU runner keeps the neural archive locally. To build a copy on a different machine, use Linux, Python 3.12 and NumPy 2.3.5. The [rebuild command](rebuild_attachment.py) trains the first independent block on CPU, including the original 320 spectral JEPA updates. It checks the model, discrete scores and neural replay tolerances against the published results. Only after those checks pass does it create the requested file. Choose a new filename under `runs/`. No checkpoint download or external service is needed.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python binary/rebuild_attachment.py \
  --summary results/011-adaptive-world/summary.json \
  --out runs/recreated-011.npz
~~~

To compare the pixel and standalone paths, run this example with `PYTHONPATH=binary` from the project root. The archive contains the frozen JEPA, state decoder, fitted heads and transition lookups. It accepts four 16 × 16 frames per example, plus the action and switch setting.

~~~python
import numpy as np
import bridge_jepa as vision
import world_model as wm
from jepa import world

bundle = vision.load("runs/recreated-011.npz")
model = wm.load("results/011-adaptive-world/model.json")
images, _ = world.panel(world.split_layouts()["test"][:1], seed=1281234)
pred = vision.predict(bundle, images, switches=9, button=0)
print("Current lamps", pred["state"].tolist())
print("After pressing A", pred["bare"].tolist())
for state, after in zip(pred["state"], pred["bare"]):
    assert wm.infer(model, int(state), 9, 0) == int(after)
~~~

In this example the 16 image histories cover every current state in one test layout. The first history decodes to 0. Pressing A at switch setting 9 predicts state 8. This checks the interface. The study's measurements use all 16 independently trained encoders.

## What to keep

Each world model was fitted from 256 transitions with noisy labels. Selecting a separate formula for each lamp and button produced 89.11% exact predictions on unseen settings. Using one validation choice for the entire machine reached 66.89%. The learner selects among six known options. It has no general mechanism for inventing an arbitrary new mathematical family.

After 16 presses with two lamps visible, history-based filtering recovered all four lamps 86.92% of the time. Planning ahead with those partial readings matched 75.04% of target bits. Those are different metrics. A planner can still choose a useful action when its most likely state is wrong.

With full image cues the JEPA plus direct world model scored 94.72% exact next states, the attached prediction head 87.64%, and the plain linear head 10.55%. The attachment test used familiar switch settings and new image layouts. With the visual cue removed, the direct path fell to 11.96%. Testing the combined system on unseen dynamics and new settings, with occasional missing images, is the next transfer question.
