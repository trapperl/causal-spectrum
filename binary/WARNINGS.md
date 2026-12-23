# Can a binary predictor discover its own warning rules?

**It rediscovered the 12-agreement warning and found two useful patterns involving earlier readings.** Across three simulated types of sensor failure, the learned policy made 12,272 more correct predictions than the [previous policy](REVISIT.md) in 786,432 decisions. Giving both policies the same pause length left an advantage of 9,747 correct predictions. The new patterns helped with the two timing-dependent failures. They cost some accuracy on stable streams.

[Learned rules and development scores](warning-results/model.json) · [Fresh simulations](warning-results/evaluation.json) · [Matched pauses and rule removals](warning-results/controls.json)

## What the learner could see

Each round starts with a prediction from one of 49 recurring [binary memories](reuse-results/bank.json) and a primary observation that contradicts it. A hidden fair coin decides which is true. A policy chooses one of three anonymous sensors and predicts the bit it receives. Initially one sensor reads the truth with 10% error, one copies the primary with 10% error, and one guesses. A separate check arrives 16 rounds later with 10% error. The simulator hides the sensor roles, the change time and the clean truth.

Every policy cycles through the sensors for 96 rounds, then ranks them by $(h+3)/(n+4)$, where $h$ is the number of matches among $n$ checks released in the last 144 rounds for that sensor. A warning can set aside the sensor just read starting on the **next** round. If all three are paused, the normal ranking applies. Every policy still receives only one reading per round.

The [training simulations](warning_world.py) include stable streams and three kinds of failure. At an unannounced time, the former copier becomes reliable and the previously reliable sensor starts reporting a noisy version of one of three signals.

- **Current copy** uses the primary bit.
- **Delayed copy** uses the previous round's primary bit.
- **Parity** uses whether the current and previous primary bits differ.

## How the rules were learned

The [search](warning_discover.py) uses the project's [packed Boolean operations](logic_rules.py). Its six inputs are the primary bit and the selected sensor bit in the present and previous two rounds. It enumerates every Boolean function of one to three of these inputs that depends on every input it uses. That gives 4,522 functions. Testing each over 8, 12, 16 or 20 rounds with zero or one exception gives **36,176 candidate warnings**. We supplied this search space, the prediction target and the option to pause. We supplied no dedicated agreement feature or fault label.

1. From the feedback-only policy's records, find windows followed by at least two disagreements with delayed checks in the next four readings. Require one sensor throughout the 22-round history and the following four readings, with all four checks released by the end of training. This leaves 302,239 eligible windows, of which 53,250 meet the target. The future readings are used only for retrospective scoring.
2. Rank positive associations with at least 64 occurrences by an integer contingency-table calculation. Keep 512 candidates and greedily choose up to six, each time rescoring the windows left uncovered.
3. Test whether acting on these warnings improves agreement with delayed checks in new streams. The first attempt tried increasingly long prefixes of the six ranked candidates with pauses of 4, 16 or 48 rounds. **Every option lost to leaving warnings off.** The top candidate flagged windows with a 37.99% future disagreement rate against a 17.62% background, yet acting on it hurt performance.
4. In a follow-up [selection step](warning_train.py), test each candidate separately, including a stricter version requiring zero exceptions. For each pause length, combine candidates in order of their individual gains and allow doing nothing. The two best combinations on the first batch differed by only 21 out of 466,944 decisions. We kept the combinations fixed and pooled five development batches before scoring on fresh test streams. The winner matched 1,865,344 of 2,334,720 released checks, up from 1,859,728 without warnings.

### Which patterns survived?

The selected [policy](warning_policy.py) pauses the current sensor for **48 rounds** when any of these tests holds continuously for the indicated number of rounds on that same sensor. Let $p_t$ be the primary and $s_t$ the sensor bit at round $t$. Each row lists every input combination that passes one application of its test.

| Rule in saved order | Input bits in order | Accepted combinations | Consecutive passes |
|---|---|---|---:|
| 0 · table 121 | $p_{t-1}, s_{t-1}, p_{t-2}$ | 000, 011, 100, 101, 110 | 20 |
| 1 · table 185 | $s_t, s_{t-1}, p_{t-2}$ | 000, 011, 100, 101, 111 | 20 |
| 2 · table 9 | $p_t, s_t$ | 00, 11 | 12 |

Rule 2 exactly matches the old streak detector. Rule 0 accepts all triples consistent with the previous sensor reading being the parity of two primary readings, plus 100. Rule 1 accepts all triples consistent with the previous sensor reading copying a primary bit one round older, plus 101. These are approximate clues to the simulated faults. The search also proposed exact parity and lag relations, but the final policy retained these variants.

## What changed in fresh simulations?

Each condition has 1,024 streams of 1,024 decisions. The table scores the 256 decisions starting at the hidden switch, or the matched time in controls. The first three rows use new draws of the failure types represented during training. Their equal-weight aggregate excludes stable streams and the five additional stress tests.

| Sensor behavior | Feedback only | Old rule, 16 rounds off | Old rule, 48 off | Learned rules, 48 off |
|---|---:|---:|---:|---:|
| Current copy | 79.37% | 81.47% | 82.69% | 82.62% |
| Delayed copy | 79.34% | 79.31% | 79.18% | 81.18% |
| Parity | 79.33% | 79.26% | 79.13% | 80.92% |
| **Three failures pooled** | **79.35%** | **80.01%** | **80.33%** | **81.57%** |
| Stable | 89.45% | 89.36% | 89.25% | 89.17% |
| Reliable sensor swaps with guesser | 79.36% | 79.39% | 79.30% | 79.25% |
| Inverted primary with noise | 79.32% | 79.23% | 79.12% | 79.25% |
| Stuck at one bit | 79.33% | 79.22% | 79.10% | 79.01% |
| Current copy and check both inherit primary | 50.09% | 57.38% | 62.79% | 62.82% |
| Every sensor copies primary throughout | 49.79% | 49.80% | 49.79% | 49.79% |

The [evaluation](warning_bench.py) pairs the same random draws across methods and conditions. Pooling all three changes within each stream gives 1,024 paired units. The learned policy gained **1.56 percentage points** over the original (paired standard error 0.077 points) and **1.24 points** over the old rule at the same pause length (0.064 points). Holding both pauses at 16 rounds gave 80.69% with learned warnings versus 80.01% with the old rule.

**The main benefit was recovery.** In the first 16 decisions, before a check from the changed sensor could arrive, the learned policy added just 60 correct predictions out of 49,152 over the original. That is 0.122 points with a paired standard error of 0.065 points. Evidence for earlier detection is weak.

The [rule removal tests](warning_controls.py) replay the same streams with each rule omitted in turn and the pause fixed at 48 rounds.

- Removing rule 0 lowered parity accuracy from 80.92% to 79.09%.
- Removing rule 1 lowered delayed-copy accuracy from 81.18% to 79.22%.
- Removing rule 2 lowered current-copy accuracy from 82.62% to 79.32%.

### How informative was a warning by itself?

In a separate replay, warnings were logged with pauses disabled. The evaluator verified that sensor choices stayed identical to the feedback-only policy. It then counted windows followed by at least two **actual errors** in the next four readings. These counts include the whole eligible stream and require the same sensor to remain selected. Windows overlap.

| Failure type | Error event among all eligible windows | Error event among flagged windows | Fraction of error events flagged |
|---|---:|---:|---:|
| Current copy | 9.00% | 65.63% | 9.68% |
| Delayed copy | 9.04% | 64.42% | 6.24% |
| Parity | 9.01% | 66.38% | 5.61% |

Warnings were informative but missed most error windows. The model learned useful patterns within a small, predefined family of Boolean tests. The primary signal here is deliberately uninformative. If it becomes accurate, agreement can be useful. A next experiment could vary primary reliability and test whether the model learns when to suppress a warning.

## Reproduce on CPU

From the repository root with Python 3.12.16 and NumPy 2.3.5, run the commands below. Discovery uses 96 streams per condition and seed 630101. Initial selection, individual scoring and pooled selection each use 128 streams per condition per batch, with seeds 630102, 630103 and 630104–630108 respectively. Development adds 100 times the condition index to each seed. Testing uses the same seed 630109 across conditions. The results reproduced byte for byte in two runs.

~~~sh
python binary/warning_train.py --out runs/warnings
python binary/warning_bench.py --out runs/warnings
python binary/warning_controls.py --out runs/warnings
cmp runs/warnings/model.json binary/warning-results/model.json
cmp runs/warnings/evaluation.json binary/warning-results/evaluation.json
cmp runs/warnings/controls.json binary/warning-results/controls.json
python -m unittest discover -s binary -p 'test_warning*.py' -v
~~~
