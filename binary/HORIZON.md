# 068–069 · Does a finer reading replace history?

[067 results](RULES-RESULTS.md) · [Training rule](rule_memory.py) · [Test bench](horizon_control.py) · [Runner](horizon_experiment.py) · [Audit](horizon_audit.py) · [Paired comparisons](horizon_analysis.py) · [CPU costs](horizon_cost.py) · [Standalone replay](horizon_replay.py)

In 067, using only the latest snapshot worked well at eight levels per sensor. Increasing resolution to 32 levels also helped when the model retained four snapshots. We left one combination untested. **Can four precise sensor readings replace a short history of sixteen coarser readings?**

068 fills in that missing comparison on the eight-step task. 069 gives the same four models a longer sequence of changing motor commands. We will measure how well they predict a whole path and how much their errors grow. Each study fits fresh models, uses new bodies and runs independently of the other's results.

## Four models, one learning rule

A snapshot contains two angles and two rates, expressed as signed integers in milliradians and milliradians per second. Each sensor value selects an entry from its own table. Each entry contributes four integers to the predicted change in angles and rates. Add the selected entries and the motor command term to the latest state. Feed those four predictions back in for the next step.

| Rule | Snapshots | Levels per reading | Tables | Fitted arrays |
|---|---:|---:|---:|---:|
| current | 1 | 8 | 4 | 384 B |
| **compact** | **1** | **32** | **4** | **1,536 B** |
| rules, the 067 primary | 4 | 8 | 16 | 1,488 B |
| fine | 4 | 32 | 16 | 6,096 B |

Compact stores 496 bytes of integer thresholds, 1,024 bytes of table entries and 16 bytes of motor offsets. It costs 48 more bytes than the 067 primary. Both latest-only rules ignore the three older snapshots throughout fitting and inference. The independent replay uses only the four latest integers, the exported parameters and the action sequence.

All four models use the [067 fitting procedure](RULES.md#how-the-entries-are-learned). Cut points are training order statistics. Fit the action terms, then update each sensor table using errors left over after accounting for the other tables. Divide each group's total by its count plus 16, using integer rounding. Perform eight sweeps. There is no backpropagation, neural network, simulator call or floating-point calculation in the rule. Simulation, sensor conversion, statistics and timing use floating point.

### Why the rules can take longer to train

Search training sorts and stores examples. Rule training repeatedly reads them to estimate the entries that will replace those examples. With 4,096 training bodies the 16-table model makes 128 sensor-table updates across eight sweeps. That is 524,288 example visits for the sensor updates alone. Compact makes 32 updates, or 131,072 visits, plus its command updates. Elapsed time also depends on the cost per visit and fixed overhead.

[068's cost check](horizon_cost.py) uses a separate development sample. It times fitting and inference on one CPU thread for all four rule variants and ordinary packed search. Warm up once, run seven measured repetitions of each operation, rotate method order and check deterministic outputs after each timer stops. Time eight-step prediction for one and 16 independent plans without shared work. Report fitted array sizes, compact JSON sizes, raw timings, medians and estimated calls needed to recover the extra fitting cost. The crossover calculation uses the difference in median fitting times divided by the savings in median time per call, rounded up when savings are positive. It returns zero when already ahead and null when there is no lasting crossover. The study measures this CPU implementation only.

## Test bench

Use the [066 simulator, sensor noise and body ranges](ROLLOUT.md#test-bench). Each of 16 independent blocks trains on 4,096 pendulums. Starting at rest, each body experiences eight random torques lasting six ticks each. Observe both unwrapped angles and both rates at ticks 36, 40, 44 and 48. Each tick lasts 20 ms. Only the first half of the randomly drawn training bodies get a left push. The other half get a right push. Each supplies one measured 80 ms transition. Left is −0.75 N·m and right is +0.75 N·m.

Both plans for a test body begin with the same randomly chosen sequence of four commands containing both signs. The next four commands all go left on the first plan and right on the second. Predictions use no fresh observations. Save all free forecasts as bytes before simulating either outcome. Use the same starting state and sensor noise for both plans. Do not discard difficult cases.

| Study | Bodies per block | Total bodies | Paths | Steps per path | Time | Late error window |
|---|---:|---:|---:|---:|---:|---|
| 068 | 64 | 1,024 | 2,048 | 8 | 0.64 s | Steps 5–8 |
| 069 | 16 | 256 | 512 | 32 | 2.56 s | Steps 25–32 |

In 069, append six more groups of four commands each. Each pair receives opposite commands in those groups. Uniformly choose one of the 57 first-plan continuations with at least two command changes across the seven groups starting at step 5. At the end of a long path, the first plan may be pushing right. Compute its signed effect as second ending minus first ending, preserving branch order throughout. The longer study trades bodies for more steps to preserve every angle forecast within the publication budget. Use block-level uncertainty and compare early and late errors within 069.

### Other comparisons

- **fixed_gap** searches both action banks using 15 neighbors, as in 066. It retains the local midpoint and imposes a common one-step motor response from the two training medians.
- **no_action** runs compact with the rounded midpoint of its two fitted motor terms regardless of command.
- **hold** repeats the starting angles throughout.
- **packed**, in 068 only, uses the original 066 nearest-neighbor predictor with shared prefix searches.
- **refreshed**, in 069 only, gives compact the actual previously observed state after each forecast. Its first prediction must match the free forecast. It diagnoses the cost of accumulating errors. It is excluded from comparisons of models that receive no observations.

## Decisions before scoring

Use mean absolute angle error in milliradians. Average the two joints and both plans within each body. Both joints under both plans must be within 100 mrad, about 5.7 degrees, for a step to pass. A whole path must pass every sampled step. Measure final action effect error on each joint separately and averaged together. An effect pass requires both errors at most 100 mrad. Predicted rates are part of the full-state replay. Accuracy measures concern angles.

### 068 · How much history do the finer tables need?

1. **Compact replacement.** Require compact late error under 100 mrad, step 8 success of at least 50%, supported late-error gains over hold and no_action, exactly 1,536 fitted parameter bytes and exact standalone replay. For practical closeness to both rules and fine, require each control's late error minus compact error, less two paired standard errors, to exceed −5 mrad. Report each decision separately. Report the two search comparisons regardless of outcome.
2. **History and resolution.** Does increasing resolution help more with four snapshots than one? Test the difference between the two resolution gains. Report all four paired comparisons and the interaction defined below. A supported positive interaction means extra resolution helped more with history. A negative one means it helped more with one snapshot.
3. **Action effects.** Require a supported final error gain below the [R178 common-answer floor](ROLLOUT.md#when-would-forgetting-the-push-force-an-error) and a supported final effect error gain over no_action to credit command use. Separately test shoulder and elbow effect error versus fixed_gap. A claim of improved response on both joints requires a supported gain on each.
4. **Cost.** Require lower median fitting time than rules to claim compact trains faster than the original 16 tables. Require lower median prediction time than packed at both batch sizes to claim a CPU inference advantage. Report fitting overhead versus packed even on a pass.

### 069 · What happens when prediction continues?

1. **Sustained forecasting.** Require compact late error below 100 mrad, at least 50% success at step 32, and supported late-error gains over hold and no_action. Report whole-path success through steps 8, 16, 24 and 32 for every rule. A pass at the last step can follow earlier errors.
2. **Accumulation.** For each rule estimate the paired increase from steps 5–8 to steps 25–32 on the same bodies. Report the error of refreshed and the cost of feeding predictions back. Compare late errors across the same four variants as in 068. Use the interaction to assess whether history matters more at 32 levels.
3. **Effect of the command sequence.** Repeat the common-answer and separate joint checks from 068 at step 32. Give the gap error relative to fixed_gap even if the sustained forecast fails.

Small unscored development runs suggested that combining higher resolution with a shorter history could hurt long forecasts. These studies retain all four combinations and fixed evaluation windows. The scored seeds were reserved. Results apply to these simulated bodies and command sequences, with no claim of indefinite stability, closed-loop control or generalization outside the training ranges.

### How to read the paired differences

Calculate each difference within a block, then average the 16 values. One standard error is their sample standard deviation divided by four. For errors use control minus compact. For success rates use compact minus control. Gains greater than two standard errors support improvement, losses beyond two are adverse and other differences are inconclusive. Use unrounded values. Practical closeness and an adverse difference can coexist. Thresholds are study choices, with no multiple-testing adjustment.

The additional contrasts use late mean absolute errors. Their signs refer to the change described in the table.

| Field | Calculation | Positive means |
|---|---|---|
| resolution_gain_one | current − compact | Finer levels help at one snapshot |
| resolution_gain_four | rules − fine | Finer levels help at four snapshots |
| history_gain_eight | current − rules | History helps at eight levels |
| history_gain_32 | compact − fine | History helps at 32 levels |
| interaction | resolution_gain_four − resolution_gain_one | Finer levels help more with four snapshots |
| growth, 069 only | Late error − early error | Error grew |

## Reproduction

Use Python 3.12 and NumPy 2.3.5. Development bases are 15,140,000–15,149,999. The separate CPU cost benchmark uses 15,149,068. Scored bases are B + 100j for j from 0 through 15. Pilot timing and blocks use B − 600, B − 500 and B − 400. Smoke and full-size timing use B − 200 and B − 100. Use streams 68001, 68002, 68003 and 68005 in 068, and 69001, 69002, 69003 and 69005 in 069 for training history, training transition, initial test history and test measurements. Prefixes use 66004 with the fresh bases, and the longer suffix uses 69004.

| Study | B | CPU and CUDA smoke costs | Costs per full block | Peer replay |
|---|---:|---:|---:|---:|
| 068 | 16,700,000 | 894,736 | 7,157,888 | Block 12 |
| 069 | 16,800,000 | 2,107,152 | 4,214,304 | Block 4 |

Only the comparison searches and the shared [reference fixture](horizon-results/cpu.json) need CUDA. Require exact smoke parity. The host replays only block zero. Check all 48 counts and 42 paired rate comparisons per study. Require exact discrete model values, full-state digest, fixture hashes and observation and prediction bytes. Allow at most 0.00001 absolute error per exported float and at most one percentage point discrepancy per sampled score. Record every discrepancy.

The [audit](horizon_audit.py) reconstructs hold from the initial readings. The other seven methods and the observations use base64 little-endian signed 16-bit angles in trajectory, time, joint order. Command bytes are hex, with the earliest command in the low bit. The last two dimensions of the full-state replay are step and channel in shoulder, elbow, shoulder rate and elbow rate order. All step data remain available even where tables show only selected times.

From the repository root after publication, replay the compact models with standard Python.

~~~sh
python -I -S binary/horizon_replay.py --out results/068-compact-rules
python -I -S binary/horizon_replay.py --out results/069-long-rollout
~~~
