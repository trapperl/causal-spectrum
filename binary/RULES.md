# 067 · Can a small set of rules replace a search through 4,096 examples?

[066 review](ROLLOUT-RESULTS.md) · [Integer program](rule_memory.py) · [Test bench](rule_control.py) · [Runner](rule_experiment.py) · [Evidence checks](rule_audit.py) · [Cost measurements](rule_cost.py)

In 066 the model imagined eight steps by repeatedly finding similar past motions. This time it learns a small table of changes for each sensor reading. **Once trained, it can throw away all 4,096 examples.** We test whether the resulting forecasts are useful over eight steps, how much storage they need and what they cost to compute.

## How it works

Consider the latest elbow speed. Compare it with seven thresholds learned from the training readings. If it clears three of them, read entry three from the elbow speed table, counting from zero. That entry contributes four signed integers to the next movement. Do this for all 16 readings, add the contribution of the chosen motor command, then add the total to the current state. The four outputs are the next two angles and two rates.

| Stored values in the main rule | Shape | Bytes |
|---|---|---:|
| Sensor thresholds, signed 32-bit | 16 readings × 7 cuts | 448 |
| Changes, signed 16-bit | 16 readings × 8 entries × 4 channels | 1,024 |
| Motor changes, signed 16-bit | 2 pushes × 4 channels | 16 |
| **Total** | | **1,488** |

Each step uses 112 threshold comparisons, 16 indexed contributions, a motor offset and integer sums. The corresponding 066 predictor keeps 90,560 bytes in its fitted arrays. These are array payloads only. File encoding, temporary arrays, runtime overhead and training cost are separate.

Write the current snapshot as s and the four-snapshot history as x. For coordinate j, let bⱼ count the training thresholds that xⱼ meets or exceeds. The next snapshot comes from the same rule at every step.

$$
s_{t+1}=s_t + P[a_t] + \sum_{j=1}^{16} T_j[b_j(x_t)] .
$$

Drop the oldest snapshot and append the prediction. The same tables can handle different command sequences. There are no neural weights, matrix products, floating-point calculations, physics equations or backpropagation in fitting or executing this predictor. The simulator, digitization, timing and analysis use floating point.

### How the entries are learned

Train on the same one-step observations as the nearest-neighbor baselines. We fit the tables directly to measured changes. The model never reads predictions from a larger teacher.

1. Sort the 4,096 values of each sensor coordinate. Use thresholds at zero-based indices jN/8 for j from 1 to 7. These are the same eight levels as in 066.
2. Start every entry at zero. Fit the two motor offsets to the mean changes left unexplained by the sensor tables, separately for the two pushes.
3. Visit sensor coordinates from the last to the first. For each coordinate, subtract the other contributions and motor offset from the measured change. Group the remainder by threshold count. Replace each four-number entry by the sum for its group divided by the group size plus 16. This shrinks small groups toward zero. Empty groups yield zero.
4. Repeat the motor and sensor updates for eight sweeps. Round each division to the nearest integer with exact halves away from zero. Use signed 64-bit sums and check representability before storing smaller integers.

This is additive regression by backfitting. The model can combine evidence from different histories without retaining any complete example. It assumes a common difference between the two motor commands at one step. That choice follows the strong shared-response comparison in [065](TRAVEL-RESULTS.md) and [066](ROLLOUT-RESULTS.md). Later responses can diverge because the predictions feed different histories back into the rule.

### Connection to Causal Spectrum

[Contextual equivalence](../docs/context.md) asks which distinctions can be discarded without changing relevant answers. Here every reading in a particular interval gives the same contribution. This is a proposed approximation. Even equal contributions can lead to different next readings when added to different current states. The experiment measures the cost of that approximation under repeated use. It does not prove that all histories in an interval are interchangeable for every future command.

## Matched test

Use the [066 test bench](ROLLOUT.md#test-bench) with fresh bodies and fresh seeds. Each of 16 independent blocks supplies 4,096 training bodies and 64 unseen test bodies. Each training body provides one 80 ms transition, under −0.75 N·m for the first half of the randomly drawn bodies and +0.75 N·m for the rest. The model sees four noisy snapshots, the corresponding command and four observed changes. It has no access to the simulator state or hidden body properties.

Each test body starts with four observations. Take eight steps of 80 ms, using only the predicted history after the start. The first four planned commands are drawn uniformly from the 14 mixed four-command sequences. The two branches then take four left or four right pushes. They share the original physical state and measurement noise. All forecasts are committed before either test future is simulated. Keep all 1,024 bodies and 2,048 trajectories.

| Method | Question |
|---|---|
| rules | How well do the 16 eight-entry tables work? |
| current | Can four tables using only the latest angles and rates do as well? |
| fine | Does increasing resolution to 32 entries per reading help? Use thresholds at jN/32 for j from 1 through 31 |
| packed | How well does the original 066 nearest-neighbor search work on these same examples? |
| fixed_gap | How well does the stronger 066 search with a shared response work? |
| no_action | What happens when both pushes use the rounded midpoint of the fitted motor offsets? |
| shuffled | What remains after permuting entire training changes within each command before fitting rules? |
| hold | What happens if both angles stay at their initial readings? |

The 066 comparisons are refit on each new block. They use CUDA for integer search. The rules run on CPU. Neither comparison supplies information to the rules.

## Decisions fixed before scoring

The primary error is the mean absolute angle error in milliradians over steps 5–8, both joints and both plans. At step 5 all four history slots are predictions. Report each of the eight step errors too. A pass requires both joints within 100 mrad of measured angles under both plans. Count successes at steps 1, 2, 4 and 8 and on the entire path. At step 8 also measure the error in the right-minus-left angle difference for each joint. The effect pass requires both gap errors at most 100 mrad. Rates drive subsequent predictions. Only angles are scored.

1. **Can the compact program replace search?** Require steps 5–8 error below 100 mrad, at least half the bodies passing step 8 and supported error gains over hold, no_action and shuffled. Require the gain over each of packed and fixed_gap, less twice its paired standard error, to exceed −5 mrad. Separately report whether either comparison shows a supported gain or adverse loss. Require the fitted rule arrays to occupy at most 2 KiB and exact replay from the exported program alone.
2. **Does the model distinguish the futures?** Require step 8 error below the [R178 common-answer floor](ROLLOUT.md#when-would-forgetting-the-push-force-an-error) by more than two paired standard errors, and a supported improvement over no_action in final gap error. Also report the final gap comparisons with packed and fixed_gap. A good angle forecast alone cannot establish accuracy on action differences.
3. **How much history and resolution help?** Test steps 5–8 error gains over current and fine separately. Report both even if the primary test fails. These comparisons keep the fitting procedure fixed. They cannot prove that an older measurement is useless in all contexts.
4. **Does replacing search reduce CPU time?** Separately report the measured medians for both batch sizes, stored array and JSON bytes, and fitting cost. Call inference faster on this benchmark only if both medians are lower. No claim about energy, GPU throughput or other architectures follows.

Use the mean of paired differences over 16 blocks and one standard error equal to the sample standard deviation divided by four. Error gain is control minus rules. Rate gain is rules minus control. For the common-answer test use the floor minus the rules error. Differences beyond two standard errors are supported gains or adverse losses. Otherwise report inconclusive. Use unrounded values. The margins and controls are study choices. There is no correction for multiple comparisons.

## Reproduction

Use Python 3.12 and NumPy 2.3.5. Development bases are 15,130,000–15,139,999. Pilot timing and blocks use 16,599,400, 16,599,500 and 16,599,600. Smoke and full-size timing use 16,599,800 and 16,599,900. Scored blocks use 16,600,000 + 100j for j from 0 through 15. Streams 67001, 67002, 67003, 67005 and 67006 supply training histories, changes, test histories, observations and shuffles. Plans reuse the 066 generator with stream 66004 and the new bases.

The [CPU reference](rule-results/cpu.json) requires exact agreement on 894,736 smoke costs including the 10,000-cost shared fixture. The packed comparison uses 11 searches per pair and fixed_gap uses 16. A full block accounts for 7,157,888 costs including the fixture. Host review replays block zero. The independent reviewer takes block 5. Check 48 totals and 42 paired rate contrasts, exact discrete fields, full state digest and fixture, at most 0.00001 error per exported float and at most one percentage point discrepancy per sampled score. The audit rebuilds all observations and forecasts from the saved angle records, with hold reconstructed from initial angles, then verifies rates, errors and the common-answer bound.

The separate CPU timing check uses development base 15,139,067. Both predictors fit the same training data and run the same independent eight-command plans without sharing prefixes. Time one fit each. For batches of one and 16 plans, warm up once, alternate which model goes first over seven repetitions and verify exact repeatability outside the timed interval. Report medians and raw times. These local measurements exclude simulation and scoring.

### Run the exported rules without a training library

From the repository root after publication, the following example needs only NumPy, the standard library and the integer program module. It checks both angles and both rates for every predicted step of the first block.

~~~sh
PYTHONPATH=binary python - <<'PY'
from base64 import b64decode
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from rule_memory import Program

row = json.loads(Path("results/067-integer-rules/model.json").read_text())
program = Program.restore(row["program"])
x = np.frombuffer(b64decode(row["initial"]), "<i2").reshape(-1, 16).repeat(2, axis=0)
codes = np.frombuffer(bytes.fromhex(row["actions"]), np.uint8)
actions = np.unpackbits(codes[:, None], axis=1, bitorder="little")
future = program.rollout(x, actions)
assert sha256(future.astype("<i8").tobytes()).hexdigest() == row["state_digest"]
assert future[:, :, :2].astype("<i2").tobytes() == b64decode(row["predictions"]["rules"])
print("First body, shoulder and elbow predictions by plan, in mrad")
print(future[:2, :, :2])
PY
~~~
