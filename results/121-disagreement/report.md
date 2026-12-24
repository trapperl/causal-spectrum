# 121 · Which plans should survive?

**Passed all four checks.** The planner using log loss reached **165 of 240 long goals** on 120 fresh worlds. Squared error reached 133. The new ranking kept all 133 goals reached by squared error and added 32, using the same observations, the same frozen predictor and the same budget of board updates. This replicates the secondary result from [120](../120-horizons/report.md) as the primary comparison.

Reserving slots for choices favored by squared error reduced the score. The most useful clue came from a separate diagnostic. Even when the evaluator put a correct partial plan back into search once, the planner often dropped it again on the very next step.

[Decision frozen before scoring](https://github.com/trapperl/causal-spectrum/commit/0edb90d3ec8545d43918eea90fe8218e9ac60328) · [Protocol](protocol.md) · [Pilot](pilot.json) · [Scored record](summary.json) · [Independent replay](replay.json) · [Calibration](calibration.json) · [One correction](correction.json)

## Reachable goals at four horizons

Each world provided a starting board and a random sequence of 32 binary commands. The evaluator made four goals by stopping that sequence at different times. The planner started over for each one, seeing only the requested endpoint, horizon, initial state, learned graph and inferred links. Any command sequence reaching the goal counted. All successes here recovered the generating sequence. Other solutions could exist.

| Ranking | 8 steps | 16 steps | 24 steps | 32 steps | Long goals out of 240 |
|---|---:|---:|---:|---:|---:|
| Squared error | 120 | 113 | 80 | 53 | 133 |
| **Log loss** | **120** | **116** | **93** | **72** | **165** |
| Reserve one for squared error | 120 | 114 | 87 | 67 | 154 |
| Reserve two for squared error | 120 | 113 | 85 | 59 | 144 |
| On disagreement take the ninth by log rank | 120 | 114 | 90 | 67 | 157 |

![Exact goals by horizon, wins and losses against log loss and outcomes of saved prefixes](comparison.svg)

At 32 steps, 16 complete command sequences reached the final comparison out of 4,294,967,296 possible sequences. The [planner](../../binary/scope_disagreement.py) spent 478 exact transitions and 6,910 approximate board updates per method to get there. It searched partial sequences throughout. Comparing 16 complete sequences alone would understate the work.

**All 2,400 selected endpoints matched their forecasts exactly**, even when the selected outcome missed its goal. The known commands are evaluated with the learned graph and inferred routes. The forecast used to judge an unfinished plan averages over unknown commands and approximates correlations between cells. Accuracy in the first calculation does not imply accuracy in the second.

## What changed in the math?

Suppose two candidate plans assign a required event probabilities of 0.01 and 0.0001. Their squared errors are 0.9801 and 0.9998. Their negative log losses are 4.61 and 9.21. The log score gives much more influence to events that the plan makes extremely unlikely. Each rule adds its penalties over the same board. The final comparison uses exact cell mismatches for every rule.

On 32-step tasks the generating sequence still survived after eight commands in 86 log searches and 78 squared-error searches. By step 16 the counts were 72 and 56. All 72 surviving log searches reached the goal, compared with 53 of the 56 surviving squared-error searches. Across the six world families, log loss gained between two and eight long goals per family.

## What did disagreement tell us?

When the two top-eight sets disagreed, the replacement policies kept shared winners and dropped the lowest log-ranked options among the log-only winners. They tried the best one or two squared-only alternatives. The control tried the ninth option by log rank instead. Once a policy changed its survivors, it evaluated its own candidates at the next step.

| On 240 long tasks | Slots replaced | Tasks where a swap saved the generating sequence | Of those, goals reached | Gains over log | Losses to log |
|---|---:|---:|---:|---:|---:|
| Reserve one | 5,030 | 5 | 0 | 1 | 12 |
| Reserve two | 8,000 | 5 | 0 | 1 | 22 |
| Ninth by log rank | 4,861 | 8 | 3 | 3 | 11 |

A save means a swap admitted the start of the generating sequence when log loss would have dropped it **on those same candidates**. A task can have more than one save. The last two columns compare complete searches. Changing the competing plans can help even if a swap never admits the generating sequence directly. For instance, on world 22100017 the one-slot policy solved the 32-step goal this way. On 11 of its 12 losses, a swap directly evicted the generating sequence.

### What if the planner got one perfect hint?

This is an exploratory replay using the answer key **after scoring**. For every missed long goal, [reconstruct](../../binary/correction121.py) the first step at which log loss dropped the generating sequence. Keep the seven best log candidates and put the true prefix in the eighth slot. Finish all remaining steps with log loss and no further help. Execute the chosen word and check the forecast.

| Horizon | Original misses | Reached after one hint | Dropped the sequence again |
|---|---:|---:|---:|
| 24 | 27 | 14 | 13 |
| 32 | 48 | 5 | 43 |
| Both | 75 | 19 | 56 |

Of those 56 second drops, **46 happened on the next command**. In world 22100001 the correct five-command prefix ranked 13th by log loss and 14th by squared error. After being restored it was gone by step six. In world 22100004 the correct 15-command prefix ranked tenth and seventh respectively. Restoring it once was enough to solve the 32-step goal.

On 66 of the 75 initial misses both rankings would have discarded the solution on the same candidates. Of the nine where squared error would have kept it, just three succeeded after the one-time correction. This points to a recurring problem in how the planner evaluates continuations. A one-time intervention can work, particularly at 24 steps. The experiment does not establish which feature would let a planner identify the right cases unaided.

## How credible are very small probabilities?

A [development replay](../../binary/calibration121.py) used the 72 worlds of 119, with paired random suffixes following each possible initial action. It checked the saved routes, outcomes and original errors. At 32 steps, among 173,616 free-site observations where the less likely event had positive probability at most one in a million, it occurred **264 times**. The average predicted probability in that bin was about 0.000000045. For the separate 458,608 observations with a forecast of exactly zero or one, none contradicted that forecast.

| Horizon | Observed rare events in that positive bin | Best tested floor for normalized log loss |
|---|---:|---:|
| 2 | No cases | 0.000001 |
| 4 | No cases | 0.000001 |
| 8 | 1 / 1,232 | 0.000001 |
| 16 | 26 / 51,312 | 0.0001 |
| 24 | 115 / 120,128 | 0.001 |
| 32 | 264 / 173,616 | 0.001 |

These are correlated cell observations. The calibration check clipped both sides of the probability distribution symmetrically for normalized log loss and compared means across worlds. The ranking rule floors only the probability of the goal event. Raising that floor mechanically lowers its loss on fixed observations. We retained the original 0.000001 for every scored arm. Whether better calibration improves decisions on the candidates encountered during search remains open.

## Paired results and checks

Average the two long outcomes within each world. Values below are percentage points across 120 paired worlds. A positive result requires a gain above twice its paired standard error. Only the first row decides the replication. Secondary comparisons have no multiplicity correction.

| Difference | Gain | Paired SE | Worlds better / tied / worse |
|---|---:|---:|---:|
| Log minus squared | +13.33 | 2.42 | 27 / 93 / 0 |
| One minus log | −4.58 | 1.45 | 1 / 107 / 12 |
| Two minus log | −8.75 | 2.02 | 1 / 99 / 20 |
| Ninth minus log | −3.33 | 1.54 | 3 / 106 / 11 |
| One minus ninth | −1.25 | 0.93 | 1 / 115 / 4 |
| Two minus one | −4.17 | 1.52 | 1 / 109 / 10 |

The pilot missed the gain threshold. The scored result passed it. Inference recovered all 552,960 links across 120 maps, using 3,121 measured transitions and 2,056,640 grains. Every method used 332, 1,660, 4,012 and 7,388 board updates at the respective horizons. The counts include work shared by identical candidates. They do not equate elapsed time. The first CPU pass used 154.84 seconds wall time, 153.42 seconds CPU and 54,661,120 peak host bytes.

Full regeneration reproduced the decision and all per-step rankings. The [independent replay](../../binary/replay121.py) reconstructed the survivors, swaps and costs from the saved ranks and checked the final ordering of every candidate using flat proposal counts. All 2,400 selections and 240 pilot selections matched. All 231 tests in the [reproduction guide](../../binary/ROUTES.md) passed.

These results concern reachable goals in deterministic synthetic worlds with controllable probes and a known search window. The 74-byte graph from 110 excludes learned link tables, the interpreter, projection and search. The next [scaling test](../../binary/PLANNING-SCALE.md) should separate learning better rankings from simply retaining more candidates.
