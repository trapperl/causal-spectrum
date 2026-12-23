# 066 · Can the model keep going on its own?

[065 review](TRAVEL-RESULTS.md) · [Integer memory](rollout_memory.py) · [Simulation and controls](rollout_control.py) · [Runner](rollout_experiment.py) · [Audit](rollout_audit.py)

Give the model four readings of an unfamiliar double pendulum and a plan of motor commands. Take the sensors away. Can it simulate eight steps, including a choice between two pushes halfway through?

**The decisive part is steps 5 through 8.** By then every reading in the model's four-sample history is one of its own predictions. A model that needs a fresh measurement to stay accurate should fall behind here.

## How a forecast becomes the next input

[065](TRAVEL.md) predicted angular displacement at two fixed times. Its output lacked the speeds needed to construct the next input. We train a new memory with the same threshold comparisons, neighbors and integer medians. Each training body supplies one 80 ms transition. Each label holds changes in the two angles and two rates, in that order. The learner receives no example of an eight-step future.

1. Read the last four snapshots of shoulder angle, relative elbow angle and both rates. These are 16 signed integers in milliradians and milliradians per second.
2. Compare each integer with seven thresholds selected from that training coordinate at sorted indices jN/8 for j from 1 to 7. The result is 112 bits. If two readings cross three different thresholds, they differ by three bits. Across all coordinates, XOR and population count give the sum of absolute differences between the 16 threshold counts.
3. For each push take the 15 closest stored histories for that push, breaking distance ties by training order. Predict each of the four changes by taking its eighth sorted neighbor value.
4. Add the changes for the planned push to the latest snapshot. Drop the oldest snapshot and append the predicted one. Repeat with the same memory.

For example, the successive histories that feed the predictor have the following sources. Each row contains four snapshots, oldest first.

| Prediction | Oldest | Second | Third | Newest |
|---|---|---|---|---|
| Step 1 | Reading 1 | Reading 2 | Reading 3 | Reading 4 |
| Step 2 | Reading 2 | Reading 3 | Reading 4 | Prediction 1 |
| Step 3 | Reading 3 | Reading 4 | Prediction 1 | Prediction 2 |
| Step 4 | Reading 4 | Prediction 1 | Prediction 2 | Prediction 3 |
| Step 5 | Prediction 1 | Prediction 2 | Prediction 3 | Prediction 4 |
| Step 8 | Prediction 4 | Prediction 5 | Prediction 6 | Prediction 7 |

The predictor uses integer comparisons, bit counts, selection and addition. It has no neural weights, matrix multiplication, physics equations or backpropagation. Simulation, sensor conversion, statistics, timing and the floating comparison use floating point. One search still examines 4,096 stored examples. The 112 comparison bits encode eight ordered levels per coordinate and can be stored in 48 bits. Expanding a reading into bits adds no new sensory information.

## Which work can be shared?

The [contextual equivalence argument](../docs/context.md) asks when a distinction can be discarded while preserving the answers that matter. Here we exploit one exact case. Both plans start with the same history and four identical commands. The transition rule is deterministic. Their first four predictions therefore agree, and the fifth lookup can answer both possible pushes from the same history.

| Full memory searches per pair | Steps 1–4 | Step 5 | Steps 6–8 | Total |
|---|---:|---:|---:|---:|
| Run the plans independently | 8 | 2 | 6 | 16 |
| Share their common history | 4 | 1 | 6 | 11 |

The packed predictor saves five searches per pair, or 31.25% of its candidate comparisons under this search implementation. The tests compare all angles and rates to the independent paths. This count says nothing about elapsed time or energy. The controls have their own search costs.

This is the simplest case of reuse. Two *different* histories that have the same threshold bits return the same increments for each push. Their current readings can differ, so adding those increments can produce different next keys. The [closure question in R136](../docs/quantum.md#r136) suggests a stronger test for future compression. Before merging histories into a single state, check whether every allowed push also takes them to equivalent successor states. The quantum proof concerns a different system. We make no closure assumption about this noisy pendulum.

## When would forgetting the push force an error?

The [R178 triangle inequality](../docs/quantum.md#r178) applies directly to a scalar reading. At the final step let L and R be the measured angles in the two continuations of the same body. If the predictor gives the same answer p to both, then

$$
\frac{|p-L|+|p-R|}{2}\;\geq\;\frac{|R-L|}{2}.
$$

The [audit](rollout_audit.py) averages this lower bound across joints and bodies. It also counts how many bodies have both final joint gaps at most 200 mrad. Only these bodies can possibly pass both branches with a common answer within 100 mrad. The bound concerns a predictor that gives identical answers across the fork. A model that uses a fixed motor response can give different answers and is outside that restriction.

## Test bench

Use the [064 sensor setup](DIRECT.md#test-bench) and [062 body ranges](CARRY-HIDDEN.md). Each new body starts at rest hanging down. Apply eight random torques, each for six 20 ms ticks. Sample at ticks 36, 40, 44 and 48. Add independent Gaussian sensor noise with standard deviations 0.002 rad and 0.02 rad/s and round to thousandths. Angles are unwrapped.

In each of 16 independent blocks, train on 4,096 independently drawn bodies. The first half get −0.75 N·m and the second half +0.75 N·m for four ticks. Measure one new snapshot and subtract the last observed snapshot. Learn thresholds from the training histories alone. Save four signed 16-bit changes per example and accumulate predictions in signed 64-bit integers.

Each block tests 64 unseen bodies. For each, choose uniformly among the 14 four-command prefixes that use both torque signs. At 0.32 seconds, branch into four left pushes and four right pushes. One push lasts 80 ms. Both branches share the initial physical state and the same sensor noise at every step. The final horizon is 0.64 seconds. The runner counts 128 trajectories per block. **There are 1,024 distinct test bodies and 2,048 trajectories.** A pair is one scoring unit. Keep every body.

Save all free forecasts and the starting history before simulating the test futures. The simulator never enters the integer memory. A separate diagnostic gets the measured past after each prediction. Tests change future observations to check this boundary.

| Method | What changes |
|---|---|
| packed | Feed the model its own four predicted sensor values at every step |
| frozen | Search once at the start. Accumulate the initial predicted changes for each subsequent command without updating the search key |
| no_action | Feed predictions back while pooling the two action banks |
| hold | Keep both initial angles fixed |
| inertia | Extrapolate the last measured rates, rounding each total displacement to the nearest milliradian |
| floating | Feed predictions back using 15 neighbors ranked by Euclidean distance after scaling each reading by its training standard deviation |
| fixed_gap | Feed predictions back, replacing the local right-minus-left change at each step by the difference of the two training medians for each of the four coordinates |
| refreshed | Predict one step at a time using actual previous measurements. This diagnostic has information unavailable to the free runs |

The fixed_gap control follows the [065 finding](TRAVEL-RESULTS.md). For each coordinate, subtract the shared difference from the sum of the two local increments and halve, rounding down, to obtain the left increment. Add the shared difference for the right increment. Use the lower median for even samples. Each local midpoint changes by at most half a sensor unit. Because later inputs depend on previous predictions, the final difference between branches is free to vary across bodies.

## Decisions fixed before scoring

Measure mean absolute angle error in milliradians over both joints and both branches at every step. Use a common 100 mrad tolerance, about 5.7 degrees. A body passes a step only if all four angle predictions are within tolerance. Count steps 1, 2, 4 and 8 and the entire path. The effect score requires both final right-minus-left differences within 100 mrad of the observed differences. Rates are required to drive the next input and are checked for replay fidelity. Accuracy scores cover angles.

1. **Can feedback sustain prediction?** Require mean error over steps 5–8 below 100 mrad, supported gains on this error over frozen, hold, inertia and no_action, and at least 50% of bodies passing step 8. Report whole-path success separately, including any recovery after an earlier miss.
2. **Does the late decision matter?** Require step 8 mean error below the common-answer lower bound by more than two paired standard errors. Separately require supported final action difference error gains over frozen and no_action. Report the bound, the best possible common-answer pass count and the actual count.
3. **Does a local motor response help?** Require supported gains over fixed_gap on both steps 5–8 mean error and final action difference error to claim a benefit. Report both regardless of the primary result.
4. **What does self-feeding cost?** Report the error at all eight steps versus refreshed and floating. Report the steps 5–8 penalty relative to refreshed. For practical closeness to floating require the steps 5–8 gain minus two standard errors to exceed −5 mrad. Report adverse differences even within that margin.

Use a mean of 16 paired block differences. For error, gain is control minus packed. For success rates, gain is packed minus control. For the common-answer bound, gain is the floor minus packed step 8 error. One standard error is the sample standard deviation across blocks divided by four. Gains above two standard errors are supported, losses beyond two are adverse, and other differences are inconclusive. Use unrounded values. Thresholds are study choices. There is no correction for multiple comparisons. Frozen and refreshed share the packed first step by construction. No result on this finite horizon establishes stability indefinitely or successful control.

## Reproduction and checks

Use Python 3.12 and NumPy 2.3.5. Development bases are 15,120,000–15,129,999. Pilot timing and blocks use 16,499,400 through 16,499,600 at stride 100. Smoke and full-size timing use 16,499,800 and 16,499,900. Scored blocks use 16,500,000 + 100j for j from 0 through 15. Streams 66001–66005 generate training histories, training targets, test histories, action plans and test measurements in order.

The [CPU reference](rollout-results/cpu.json) covers 2,008,848 smoke distances including the shared 10,000-cost fixture. Require exact CPU and CUDA agreement. Each full block accounts for 16,070,784 costs. Host review checks 48 totals and 42 paired rate comparisons and replays only block zero. Independent review uses block 13. Require exact fixture, state digest and discrete model fields, at most 0.00001 absolute error per exported float and at most one percentage point difference for each sampled score. Report every discrepancy.

In the evidence, each action byte encodes a trajectory, earliest command in the low bit. Zero selects left. The first trajectory of a pair ends left and the second ends right. Base64 strings store little-endian signed 16-bit starting histories and absolute angle paths. The audit reconstructs hold from the starting angles and recomputes counts, error tables and the common-answer bound. Sampled replay also checks the digest of the full predicted states including rates.

### Replay both branches without a simulator

After results arrive, run this from the repository root. It compares shared and independent forecasts for every body in the exported block.

~~~sh
PYTHONPATH=binary python - <<'PY'
from base64 import b64decode
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from rollout_memory import Memory

row = json.loads(Path("results/066-integer-rollout/model.json").read_text())
memory = Memory.restore(row["memory"])
x = np.frombuffer(b64decode(row["initial"]), "<i2").reshape(-1, 16).repeat(2, axis=0)
codes = np.frombuffer(bytes.fromhex(row["actions"]), np.uint8)
actions = np.unpackbits(codes[:, None], axis=1, bitorder="little")
future = memory.forked(x, actions)
np.testing.assert_array_equal(future, memory.rollout(x, actions))
assert sha256(future.astype("<i8").tobytes()).hexdigest() == row["state_digest"]
assert future[:, :, :2].astype("<i2").tobytes() == b64decode(row["predictions"]["packed"])
print("First pendulum, shoulder and elbow in mrad, left then right")
print(future[:2, :, :2])
PY
~~~
