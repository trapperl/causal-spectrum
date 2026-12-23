# When should a binary model question a unanimous answer?

**Three devices agreeing was much stronger evidence when they had separate sources.** A unanimous answer was wrong 13.65% of the time if all three shared a source and 0.50% of the time if each had its own. The model learned which devices tended to fail together, then used that information to decide whether to request a check.

In 51,200 simulated trials, checking split votes raised accuracy from 91.22% to 96.97%. Also checking unanimous votes with weak independent support raised it to 97.64%. The extra checks of unanimous votes caught 398 mistakes and introduced 55. The net gain was positive in each of five worlds.

[Measured results](source-results/sources.json) · [Example groups](source-results/11.json) · [Decision loop](source_policy.py) · [Reproduce](#reproduce)

## The question behind the experiment

The [previous study](EVIDENCE.md) asked which measurement could distinguish two memories that fit the same clues. Now several devices can make those measurements. A device can be informative about the state and still share its errors with other devices.

We reused the five binary sensory models and their learned sensor response tables. Three exact pairwise comparisons leave two complementary memories possible. In each trial 12 devices each report one of the three measurements that can distinguish those alternatives. The model uses the learned tables to translate different sensor readings into votes for the same two alternatives. The order of devices is random, and all methods see the same initial three and the same potential follow-ups.

The [simulator](source_world.py) hides five upstream groups among the 12 devices. The largest group has three to five devices depending on the world. With probability 12% an upstream fault reverses every vote from its group. A further independent 3% chance of reversal applies to each individual device. This gives every device a marginal error rate of 14.28%. We supplied this mechanism in the simulator. The learner receives neither the wiring nor the fault rates.

## Discovering the groups

The [group learner](source_groups.py) uses the project's packed binary signatures to count overlaps between unexpected readings. It does this two ways.

- **Known past outcomes.** For each of 768 prior episodes per world, compare each device's reading with the response predicted from the intact memory. If devices make $a$ and $b$ mistakes over $n$ episodes, random alignment predicts $ab/n$ simultaneous mistakes. Link pairs with excess overlap greater than four standard deviations under random alignment. Join connected devices into groups.
- **No answers for the grouping episodes.** Use an earlier estimate of pooled reliability $p$ from 512 separate calibration histories per world. Independent devices of equal reliability disagree with probability $2p(1-p)$. Link pairs with unusually few disagreements using the same four-standard-deviation cutoff. This version has prior calibration, but it does not see which answer was right in the episodes used for grouping.

We chose the cutoff and supplied both mathematical tests. The number and membership of groups were learned. The implementation compares squared integer counts. The cutoff is a heuristic and connected components can propagate a spurious link.

We tested inferred memberships by flipping each hidden upstream bit in turn while holding the physical state, choice of sensor and local errors fixed. **Both methods recovered all 59 same-source pairs and all 271 separate-source pairs** across the five worlds. A control using agreement on the preferred memory alone linked all 330 pairs. Correct devices tend to agree even with separate sources.

The intervention was available to the evaluator only. The model learned statistical dependence. That alone cannot distinguish a common upstream cause from copying or another mechanism producing the same error pattern.

## How the loop works

The first three readings give a provisional majority. Each inferred source then contributes at most one vote, based on the majority within that group. A tied group contributes none. On an overall tie the loop keeps the initial majority. Each follow-up uses the next device in random priority order from a group that has yet to contribute a reading.

The [earlier stopping calculation](evidence_policy.py) compares the estimated cost of a wrong answer with the cost of buying another reading, up to five usable group votes. It uses the measured reliability, equal initial odds for the two memories and an approximation that group votes have a common reliability and are independent. Its main setting prices a mistake at 100 readings. With these calibration data it requested a check for every split and every unanimous answer supported by just one or two groups. It stopped immediately for unanimous answers from three groups. That stopping behavior is specific to these data, costs and horizon.

The loop can read up to seven devices in total. A duplicate vote may add no independent support. The selected memory's 11 stored bits were reinserted into the original model. After 16 more ordinary taps without extra checks, both future outputs were correct in 49,994 trials for the main policy.

## Results

Five worlds contribute 1,024 held-out histories each. Each history has ten fresh draws of the order, measurements and faults. These are 51,200 paired trials on 5,120 histories. All accuracy values reflect complete memories, including decisions left unchanged. Reading counts exclude the initial three.

| Strategy | Correct | Accuracy | Extra readings | Mistakes fixed | Correct answers overturned |
|---|---:|---:|---:|---:|---:|
| First three devices only | 46,704 | 91.22% | 0 | 0 | 0 |
| Always take five devices, ungrouped | 47,821 | 93.40% | 102,400 | 1,895 | 778 |
| Adaptive checks, assume each device is independent | 47,821 | 93.40% | 21,285 | 1,895 | 778 |
| Learned groups, check only a split | 49,651 | 96.97% | 25,003 | 3,300 | 353 |
| Learned groups, lower cost of a mistake | 49,791 | 97.25% | 26,979 | 3,448 | 361 |
| Learned groups, check splits and weak agreement | 49,994 | 97.64% | 48,270 | 3,698 | 408 |
| Always exhaust the available five groups | 49,997 | 97.65% | 128,263 | 3,677 | 384 |
| Randomly reshuffle the inferred memberships | 47,783 | 93.33% | 45,033 | 2,245 | 1,166 |

The main loop used 62.4% fewer additional readings than checking every group. The difference of three correct decisions is too small to draw a strong accuracy conclusion. Raising the mistake cost to 1,000 produced identical choices. Lowering it to 40 saved 21,291 readings for 203 fewer correct answers. At a fixed price of 100 readings per error, the cheaper policy actually had a slightly lower observed total cost. The shared reliability approximation does not guarantee optimal decisions.

### Where checking helped

| First three readings | Trials | Initially wrong | Wrong after checking | Errors caught | New errors |
|---|---:|---:|---:|---:|---:|
| Split vote | 16,008 | 3,850 | 903 | 3,300 | 353 |
| Unanimous, one source | 1,385 | 189 | 30 | 168 | 9 |
| Unanimous, two sources | 16,637 | 372 | 188 | 230 | 46 |
| Unanimous, three sources | 17,170 | 85 | 85 | 0 | 0 |

## Failure cases and controls

- **Independent devices.** The method using earlier correct memories found no false links among 330 pairs. The version using just calibrated disagreement produced three false links. Calibration error matters.
- **Changed wiring.** Using old groups after reassignment gave 93.23% accuracy. Refitting on a new batch of observations recovered 97.64% with either method. We supplied the refit opportunity. The model did not autonomously detect the change.
- **One shared failure.** When all devices shared one upstream source, the learner found no independent group to consult and stayed at 87.77%. Reading five devices anyway reached 87.97% by reducing local noise. Repetition alone could not isolate the shared fault. The model still returned an answer.

These are synthetic binary checks. Exact initial comparisons, calibrated past experience, stationary faults within each test, and an available alternative measurement are strong assumptions.

## Reproduce

Use Python 3.12 with NumPy 2.3.5. The saved sensory and evidence checkpoints are part of this branch. Run from the repository root.

~~~sh
python -m pip install numpy==2.3.5
python -m unittest discover -s binary -v
python binary/source_train.py
python binary/source_bench.py --workers 3
python binary/source_verify.py
~~~

The [trainer](source_train.py) and [benchmark](source_bench.py) write checkpoints, decision traces and aggregate counts to `runs/sources`. Use the same `--out` folder on each script for a separate run. The [verifier](source_verify.py) checks recorded readings against the physical simulator, reconstructs group majorities and recounts the scores. Each nonnegative log entry stores twice the zero-based device index plus the normalized vote. The two vote labels index the possible memories in increasing internal code order. A negative entry is unused.
