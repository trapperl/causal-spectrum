# 065 · How far will each joint move?

[064 review](DIRECT-RESULTS.md) · [Integer memory](travel_memory.py) · [Test bench](travel_control.py) · [Run](travel_experiment.py) · [Audit](travel_audit.py)

Suppose the shoulder is at 300 milliradians. The two predictions might be −80 and +20 milliradians. That puts the shoulder at 220 or 320 depending on the push. The predicted effect of reversing the push is +100. These numbers illustrate the task.

[064](DIRECT.md) asked which angles would increase. **065 asks how much they will change and whether the model knows how strongly this particular pendulum will respond to the motor.** Those questions can have different answers. A model can predict motion well by combining a good estimate of current motion with the same response to a push for every pendulum.

## What the model stores

| Step | Input and operation | Output |
|---|---|---|
| Observe | Read both joint angles and rates four times | 16 signed sensor integers |
| Encode | Compare each reading to seven training thresholds | A 112-bit history |
| Remember | File each history under the one push that followed it | Four signed 16-bit changes, one per joint and time |
| Retrieve | Count differing bits using XOR and population count, separately for each proposed push | 15 nearest histories per push |
| Predict | Sort each set of 15 changes and take the eighth | Two joints × two pushes × two times, in milliradians |

The eighth value is positive exactly when at least eight of the 15 values are positive. **The signs therefore reproduce the 064 voting rule on the same data**, including zeros. The change in what we store lets us predict distance as well. Each coordinate uses its own median, so the eight answers need not describe a single physically possible trajectory.

The thresholds are the training readings at sorted indices jN/8 for j from 1 through 7, counting from zero. Ties in distance follow training order. At search time the 4,096 histories use 57,344 bytes, and their displacement labels use 32,768 bytes. The 112 thresholds use another 448 bytes as int32 during fitting. In the exported model each seven-bit pattern is a run of ones followed by zeros. Its count fits in three bits. Saving those counts takes six bytes per history. Loading expands them back into the exact search keys.

Learning means retaining measured transitions and choosing thresholds. Inference uses integer comparisons, bit operations and order statistics. There are no neural weights, gradients, backpropagation, physics equations or floating-point calculations in the predictive rule. Simulation, sensor conversion, the floating comparison, timing and statistics use floating point. This test measures forecast quality. It cannot establish an advantage in speed or energy over matrix multiplication.

## What stays hidden

Use fresh samples from the [064 setup](DIRECT.md#test-bench). Each of 16 independent blocks draws 4,096 training and 128 test bodies from the [062 ranges](CARRY-HIDDEN.md). The simulator knows the geometry, mass, friction and exact state. The model receives only noisy sensor histories and the training outcomes associated with each action.

Start at rest and apply eight random pushes, each held for six 20 ms ticks. Read the shoulder angle, relative elbow angle and both rates at ticks 36, 40, 44 and 48. Add independent sensor noise and round to milliradians and milliradians per second. Give the first half of the randomly drawn training bodies −0.75 N·m and the second half +0.75 N·m. Each training body supplies only one future. Measure each unwrapped angle after 10 and 25 more ticks, subtracting the final observed angle at tick 48.

For a test body, record every model's predictions as immutable bytes before simulating either future. Then fork the very same state under both constant torques. Use the same noise draws for both forks. Keep all 2,048 targets. Left and right refer to negative and positive motor torque. Positive displacement means a measured increase. Zero counts with nonpositive values.

## Which information matters?

| Method | What it can use |
|---|---|
| packed | The full integer rule above |
| direction_only | Keep every packed sign. Replace each predicted change by a typical training change for that sign, joint, push and time. This tests how much the predicted magnitude adds |
| fixed_gap | Keep the midpoint of the two packed predictions within half a milliradian. Set their difference to the right training median minus the left training median for that joint and time |
| median | Use a single threshold per sensor reading |
| floating | Search by Euclidean distance on the same readings scaled by training standard deviations. Use the same 15-neighbor median |
| no_action | Pool the two banks and repeat the same prediction for both pushes |
| action_only | Use the training median per push, joint and time, independent of history |
| shuffled | Permute whole training outcomes within each push before retrieval |
| inertia | Extrapolate the last measured angular rate for each interval, rounding ties away from zero |

For an even number of values take the lower middle observation. For fixed_gap, subtract the shared difference from the sum of the two forecasts, halve and round down to get the left prediction. Add the shared difference to get the right prediction. Development showed the population response was competitive. This motivated the fixed_gap control. Its gap error equals action_only by construction. Likewise, direction_only shares the packed sign score. Count each shared comparison once.

## Decisions fixed before scoring

The main measure is **mean absolute error** in milliradians. Average the four absolute errors per body at each time. Separately, for each joint subtract the left displacement from the right. Average the two absolute errors in those differences to measure how well the model predicts the effect of switching actions. A correct midpoint can coexist with a wrong action difference.

1. **Can we predict magnitude?** At 0.20 seconds require at least a 20% reduction in mean absolute error versus direction_only and supported gains over direction_only, action_only, no_action, shuffled and inertia. Also require at least half the bodies to have all four errors within 100 mrad, about 5.7 degrees.
2. **Is the response specific to this body?** Separately require supported gains over fixed_gap on both action difference error and ordinary displacement error at 0.20 seconds. If this fails, withhold the claim that the model improves on a common motor response, even if the magnitude test passes.
3. **How much sensor resolution is needed?** Test for a supported gain over one bit per reading on 0.20-second error. Separately require the gain over floating minus two standard errors to exceed −5 mrad for practical closeness. This margin is one twentieth of the near tolerance. Report any adverse difference even when the practical margin passes.
4. **Does the gain last?** At 0.50 seconds require supported gains over direction_only, action_only and no_action on displacement error. Report the late action difference, fixed_gap and floating comparisons regardless of outcome.

All thresholds are study choices. Development and the CPU pilot are excluded from scoring. For errors, gain is control error minus packed error. For success rates, gain is packed rate minus control rate. Average the 16 paired block differences. One standard error is their sample standard deviation divided by four. A gain above two standard errors supports improvement. A loss beyond two is adverse. Otherwise call it inconclusive. Use unrounded values. No adjustment for multiple comparisons.

The runner also counts **joint** when all four 0.20-second errors are at most 100 mrad, **later** when all four 0.50-second errors are at most 200 mrad, and **trajectory** when both pass. **Response** requires both 0.20-second action difference errors at most 100 mrad. **Direction** requires all four 0.20-second signs correct. The tolerances differ between horizons. Use errors in milliradians to compare across time.

## Reproduction

Use Python 3.12 and NumPy 2.3.5. Development bases are 15,110,000–15,119,999. Pilot timing and blocks use 16,399,400, 16,399,500 and 16,399,600. Smoke uses 16,399,800 and full-size timing uses 16,399,900. Scoring uses 16,400,000 + 100j for j from 0 to 15. Independent streams 65001–65005 supply training prefixes, training futures, test prefixes, permutations and test futures respectively.

The [smoke reference](travel-results/cpu.json) requires 141,072 identical CPU and CUDA costs, including the shared 10,000-cost fixture. The two packed searches plus fixture account for 1,128,576 comparisons per full block. Host review replays block zero. The independent reviewer checks block 6. Verify all 45 totals and 40 paired rate comparisons. Require exact fixture and discrete model agreement, at most 0.00001 error per exported floating field and at most one percentage point discrepancy per sampled score. Record every difference.

The audit recomputes rates and errors from all saved predictions and observations. Each base64 string encodes little-endian signed 16-bit values ordered by body, time, push and joint. The four error tables in `evidence.json` are `near`, `late`, `gap` and `late_gap`. Each method has a mean error, a gain and a paired standard error in mrad. For packed the latter two refer to comparison with itself. The digest binds the raw records, and the audit checks the derived values separately.

### Try the published memory

From the repository root after results arrive, use the exported model without running the simulator.

~~~sh
PYTHONPATH=binary python - <<'PY'
from base64 import b64decode
import json
from pathlib import Path
import numpy as np
from travel_memory import Memory

row = json.loads(Path("results/065-signed-motion/model.json").read_text())
model = Memory.restore(row["memory"])
x = np.asarray(row["examples"], dtype=np.int32)
delta = model.predict(x)
assert delta.astype("<i2").tobytes() == b64decode(row["predictions"]["packed"])[:delta.nbytes]
print("Last angle readings", x[0, -4:-2])
for i, time in enumerate(["0.20 s", "0.50 s"]):
    print(time, "left and right angle forecasts in mrad")
    print(x[0, -4:-2] + delta[0, i])
PY
~~~

The first row for each time gives the two angles under a left push and the second under a right push. The model still needs a test of repeated predictions driven by its own outputs before we can assess longer imagined motion.
