# 011 · Which rules should a world model use?

[010](WORLD.md) relied on a supplied interaction order and complete state. Here each machine mixes different mechanisms. The learner selects the order and number of terms from noisy observations. The same fitted model supports three uses, with separate tests for tracking partially seen lamps, planning a sequence of 16 presses, and interpreting images through the repository's [four-frame JEPA](../jepa/README.md).

## Using it

Python 3.12 and NumPy 2.3.5 are sufficient for standalone use. From the repository root, fit a new model using the [010 observation format](world-results/observations.json). The command prints the selected family for each of the 16 button-lamp pairs. Use a new output path.

~~~sh
mkdir -p runs
python binary/bridge_fit.py binary/world-results/observations.json runs/selected.json
python binary/world_cli.py predict runs/selected.json --state 9 --switches 4 --button 3
python binary/world_cli.py tool runs/selected.json
~~~

The last command waits for one JSON request per line, such as `{"name":"plan","arguments":{"state":0,"goal":3}}`. See [the tool and vector interfaces](WORLD.md). Balanced counts per button must be multiples of eight, from 8 through 256. The fitted model loads directly through the existing API. The old CLI planner still searches up to two presses. The new 16-step planner optimizes a different objective.

### Track and plan without a neural host

Run Python with `PYTHONPATH=binary`. Example using [the first development fit](bridge-results/model.json) and switch setting 9.

~~~python
import numpy as np
import bridge_control as ctl
import world_model as wm

m = wm.load("binary/bridge-results/model.json")
grid = np.broadcast_to(np.arange(16) + 16*9, (1, 4, 16))
transition = wm.predict(m, grid)
# One episode. Lamp masks show which two bits were visible before and after A.
estimate = ctl.filter_states(transition, actions=np.array([[0]]),
    visible=np.array([[3], [12]]), readings=np.array([[2], [4]]))
targets = np.array([7, 0, 3, 12] * 4)[:, None]
q = ctl.action_values(transition, targets)
print("Estimated state", estimate[0], "first button", q[0, 0, :, estimate[0]].argmax())
~~~

### Use the frozen visual attachment

The first completed block exports a local `attachment.npz` with the original JEPA, its decoder, fitted heads and world forecasts. Use a bundle you trained in this checkout. A separate `model.json` contains the standalone first-world model. The local bundle also keeps a mismatched table for the negative control. Example after the CPU pilot below, with `PYTHONPATH=binary` from the project root.

~~~python
import numpy as np
import bridge_jepa as vision
from jepa import world

bundle = vision.load("runs/bridge-pilot/attachment.npz")
layouts = world.split_layouts()["test"][:1]
images, _ = world.panel(layouts, seed=1281234)
predictions = vision.predict(bundle, images, switches=9, button=0)
print(predictions["state"], predictions["bare"], predictions["attached"])
~~~

The API accepts a batch of four 16 × 16 frames flattened to (B, 4, 256), plus switches and button as integers or vectors. It returns the decoded lamp mask, the direct world-model forecast and the predictions from each fitted head. The original training task gives meaning to the four lamps. An unrelated visual domain will need its own grounding and evaluation. No LLM is used in this study.

## Shared panel and four tests

For each world, draw one of five mechanisms independently for each of the 16 button-lamp units. Use a signed single input, pair parity, two-input conjunction, triple parity or three-input majority. Inputs are distinct within a rule and drawn from the four lamp and four switch bits. Randomize input and output signs. The rule predicts a toggle. Apply all four toggles to the current state to get the next lamps. The simulator has reset access during training.

Hold back all states at four switch settings. On the other twelve, shuffle contexts separately for each button. Use 64 for fitting and 48 new ones for the ordinary audit. Leave the other 80 unused. Flip each training output bit independently with probability 5%. Withhold the clean labels, mechanism names, simulator and all test observations from selection. All heads use the same corrupted next-state labels. Each model gets 256 transitions.

### 1. Select interactions from data

Use [010's Walsh character fit](world_model.py). Compare degrees 1, 2 and 3, each with one or four terms. For each of four folds, fit on the other 48 contexts per button. Count the held-out bit mistakes for each candidate. Choose the lowest total for **each button and lamp separately**, preferring lower degree and then fewer terms on ties. Refit on all 64 contexts. A degree-three model with unused weights set to zero represents every allowed combination.

Compare with all six fixed candidates and a single choice per world using pooled validation mistakes. All refit on the same data. Count exact states and bits on ordinary audit contexts and every input at the four unseen settings. The selection table is diagnostic. Different representations can predict the same function. The experiment tests prediction, not identification of a unique generating rule.

### 2. Infer a hidden state

At each unseen setting start an episode from each of the 16 lamp states. An observer sees the switch setting, each action and a random pair of visible lamps at every reading, including time zero. The unobserved lamps are not supplied. With 16 matched random actions, score final exact recovery and bit accuracy. Repeat with independent 10% noise on the observed bits.

The filter starts uniformly over 16 states. It propagates mass through the learned action table, summing mass when states merge. Before each observation, quantize to 4,096 parts and add one part per state to allow recovery from model errors. Keep compatible states for exact readings. With noisy readings, weight by 81, 9 or 1 for zero, one or two disagreements. Return the most likely state, breaking ties by lowest ID. Controls use the current reading alone, the last reading per lamp, another world's learned transitions or the true transitions. The known noise rate is supplied.

Separately give the predictor the true initial state and no more observations. Record exact autonomous forecasts at steps 1, 4, 8 and 16 on the same action sequences.

### 3. Plan for 16 presses

Reveal the desired 16-step sequence of lamp states at the start. Each press earns one point per matching lamp after the action, up to 64 points per episode. A target can be unreachable. Score both the fraction of lamp matches and the fraction of steps where all four are right.

Use backward dynamic programming over the 16 lamp states to maximize cumulative predicted reward. With full feedback, execute the action for the actual current state. Compare against greedy one-step reward, the same plan executed on imagined states, random buttons, and the optimum using the true dynamics. All arms see identical targets and run on their own resulting trajectories.

With only two visible lamps per step, also compare belief-weighted long-horizon actions, belief-weighted greedy actions and a last-seen estimate. The approximate planner weights fully observed action values by the filtered state probabilities (QMDP). It does not value future information gathering explicitly. Partial planning uses clean readings.

### 4. Attach to the actual JEPA

Each independent block trains a fresh [1,009,088-parameter JEPA](../jepa/model.py) with the repository's spectral objective, 320 updates of 64 histories, the original optimizer, EMA teacher and learning rate. This uses the original NumPy implementation on CPU. Calibration learns a ridge decoder from the frozen 64-dimensional embedding to lamp signs using training layouts only. The four pulse signs represent the current lamps, low bit first. No test label or ground-truth state enters inference. Switches and action are supplied separately.

For each world and button, fit separate ridge heads for next lamp signs with the same labels, regularization and unpenalized intercept. Evaluate on disjoint test layouts with full cue, quarter contrast and no cue using matched scenery. The next state is scored on the ordinary audit inputs. A scene without a cue is identical across its possible lamp states.

| Method | Inputs |
| --- | --- |
| host | JEPA embedding and switches |
| attached | Host features plus the four predicted next bits from this world's model, using the decoded current state |
| mismatched | Same features, with a forecast from the next world in the block |
| decoded | Decoded bits and switches, without forecast features |
| bare | Direct lookup using decoded state, switches and action, with no second ridge head |

Report current-state decoding separately. The direct path still uses the trained JEPA. It shows how much the extra head helps or hurts. The world model has access to structured current-state inputs in transition training. This is a hybrid system with engineered state semantics. Its success would not establish learning physics directly from unlabelled video.

## Decision rules

Require each paired gain listed for a claim to exceed two block standard errors. A gain below minus two is adverse. Treat small differences as inconclusive. Use independent blocks as replication units because all worlds within each share a JEPA. These are screening rules, with no multiplicity correction.

| Claim | Required paired comparisons |
| --- | --- |
| Local choice generalizes | Exact `reserved/adaptive` against all six fixed candidates and pooled selection |
| History helps with partial readings | Exact `tracking/filtered` against current, last_seen and wrong_world |
| Planning beyond one press helps | `planning/dp-myopic` and `planning/partial_dp-partial_myopic` on the fraction of lamp matches |
| Forecasts help a frozen JEPA head | Exact `visible/attached-host` and `visible/attached-mismatched` |

Also compare attached with bare and decoded. An improvement over the host alone cannot establish that the extra ridge head is worthwhile. Report all adverse effects, including noise, dim or missing cues and long rollouts. These are different tasks. Avoid averaging them into one overall accuracy.

## Reproduction and cost

From the repository root, use a fresh output directory for the CPU smoke, small two-block pilot and replay. This runs four JEPA steps per pilot block and checks the pipeline only.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m unittest discover -s binary -p 'test_bridge*.py' -v
python -m unittest jepa.test_model
python binary/bridge_run.py --profile pilot --stage smoke --out runs/bridge-pilot
python binary/bridge_run.py --profile pilot --stage full --out runs/bridge-pilot
python binary/bridge_verify.py --summary runs/bridge-pilot/summary.json --indices 0 1
~~~

The separate [CPU development study](bridge-results/pilot.json) used `bridge_experiment.block(base, 64, 320)` at 1298100 and 1298200, combined with `blank`, `accumulate` and `summarize`. The [example model](bridge-results/model.json) is the first machine in the first development block. In 128 worlds the adaptive model scored 87.63% exact at new settings against 66.28% for degree three with four terms. Filtered recovery was 85.52%. With full feedback the planner matched 77.24% of target bits against 73.19% greedy. The visible JEPA head reached 10.93% alone, 86.98% with forecasts and 12.55% with mismatched forecasts. The direct path scored 94.31%. These are development results from two encoders.

The [4090 request](../requests/011-adaptive-world.md) fixes independent evaluation seeds and duration. Per block, the GPU computes three degrees across four validation folds and one refit, with two truncations sharing each fit. The CPU handles fold scoring, selection, the filter, control and all JEPA training and readouts. Use phase timings and total wall time together. One block shares an encoder across 64 worlds. The experiment is not a GPU benchmark of the neural encoder.

The [CPU reference](bridge-results/cpu.json) covers all 38,400 integer outputs for four smoke worlds. The digest also covers the full discrete score panel, model parameters, validation errors and selections. Independent replay checks the discrete digest exactly and allows an absolute difference of at most one percentage point in each neural score per block across numerical libraries. Preserve the model beside the summary and include block zero to reproduce the export. The local neural bundle, raw observations and checkpoints stay under `runs/`.
