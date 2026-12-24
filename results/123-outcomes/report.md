# 123 · Can a planner learn when to change its mind?

[Protocol](protocol.md) · [Math and usage](math.md) · [Model](model.json) · [Training pairs](pairs.json) · [Pilot](pilot.json) · [Scored record](summary.json) · [Independent replay](replay.json) · [Timing analysis](timing.json)

**The new stopping rule preserved 395 successes and added four on 480 fresh goals. The earlier 122 retry added eight for the same search budget.** On the two long horizons, learned timing and a fixed change at step seven each added three goals. Experiment 123 passed four of its nine required checks. None of the five planned gains cleared the threshold. Keep 122 available as the better observed retry on this sample. The head-to-head difference remains uncertain.

## Fresh results

Each of 120 new worlds contributed one goal at each horizon. A protected method starts with the original log search. If its forecast misses, the retry starts from scratch. The plan with fewer predicted wrong cells wins, with ties going to log. The rows show this protected performance. The last column shows what each second planner would achieve by itself at 24 and 32 steps.

| Method | 8 steps | 16 steps | 24 steps | 32 steps | All 480 | Long goals alone |
|---|---:|---:|---:|---:|---:|---:|
| Original log | 120 | 116 | 104 | 55 | 395 | 159 |
| Horizon-dependent floor | 120 | 116 | 104 | 56 | 396 | 156 |
| Bonus at every eligible step | 120 | 117 | 105 | 56 | 398 | 134 |
| Bonus only at step seven | 120 | 116 | 107 | 55 | 398 | 159 |
| 122 learned ranking | 120 | 117 | 107 | 59 | **403** | 156 |
| 123 learned timing | 120 | 117 | 106 | 56 | **399** | 159 |

![Long goals gained by each retry and the timing of 123's changes](comparison.svg)

The new search alone gained three long goals and lost three. Its protected version reduced wrong cells on long goals from 45,484 to 43,110. The protected 122 ranking reduced them to 40,684. In the two families excluded from training, log solved 53/80 long goals, protected 123 solved 54 and protected 122 solved 55.

Each retry method paid for all 85 forecast misses, including four at 16 steps. Across all horizons that raised logical board updates from 1,607,040 to 2,158,092 (+34.3%). On the long goals alone the total rose from 1,368,000 to 1,912,412 (+39.8%). These counts exclude ranking arithmetic. The benchmark shares identical updates across policies and computes standalone search results even if the protected method would stop.

## When did the change help?

On the 81 long misses, the 123 retry changed its selection **before** the log search dropped the generating prefix 57 times, **at** the drop eight times and **after** it 16 times. It used the change by step eight in 78 cases. The [timing analysis](../../binary/timing123.py) uses the answer key only after scoring. A different command word could also solve a goal.

On five of those eight same-step changes, the generating prefix was ranked ninth through twelfth, so it came back into the search. **Four of the five were lost again on the very next step.** In three other same-step changes its rank was below the reach of the bonus. Once a prefix has been removed, the search cannot recover that word by extending surviving prefixes.

| World | Horizon | First change | Original drop | What happened |
|---|---:|---:|---:|---|
| 22300039 · shuffled | 32 | 6 | 9 | Changing the competing prefixes earlier prevented a later loss. The 122 retry solved this too. |
| 22300040 · double | 24 | 4 | 7 | An early change kept the solution viable. The fixed step-seven change also worked. |
| 22300067 · changed | 16 | 6 | 6 | Rank twelve was retained. The 122 retry also worked. |
| 22300067 · changed | 24 | 8 | 8 | Rank nine was retained. Three other retries also worked. |

All four rescues reproduced the generating word. Each was solved by at least one comparison method. Two of the three long rescues came from changing competing prefixes earlier. This helps explain why training only on the step where the answer disappears would miss useful interventions.

## Did the result clear the frozen criteria?

The work, map, forecast and retention checks passed. The remaining five checks each required an improvement above twice its paired standard error. For each world, average the two differences in exact success at 24 and 32 steps. Rows below use percentage points. The last column counts worlds.

| Protected 123 compared with | Mean difference | Paired SE | Better / tied / worse |
|---|---:|---:|---:|
| Log alone | +1.25 | 0.72 | 3 / 117 / 0 |
| Protected floor | +0.83 | 0.83 | 3 / 116 / 1 |
| Protected repeated bonus | +0.42 | 0.72 | 2 / 117 / 1 |
| Protected step seven | 0.00 | 0.59 | 1 / 118 / 1 |
| Protected 122 | −1.67 | 1.01 | 1 / 114 / 5 |

Very few worlds distinguished the retries. A supplementary [sign-flip calculation](timing.json) counted every way to exchange the paired outcomes of each differing world, preserving the two horizons together. Under exchangeable signs, the fractions at least as favorable to 123 as observed were 5/16 against floor, 4/8 against repeated bonuses, 3/4 against step seven and 63/64 against 122. These one-sided descriptive checks do not revise the frozen decision.

## Did it warn of a later failure?

At step eight of the 32-step log search, a large gap between the first and eighth log losses still anticipated success. Treating a high estimated benefit of intervention as a warning was close to chance. The benefit was fitted on old misses and has little reason to distinguish misses from successes.

| Step-eight signal, higher predicting success | All 120 | 86 with generating prefix still present |
|---|---:|---:|
| Best-to-eighth log gap, ROC area | 0.868 | 0.798 |
| Negative intervention score, ROC area | 0.509 | 0.518 |
| Paired difference, 123 minus gap | −0.359 ± 0.064 | −0.280 ± 0.083 |

Uncertainties are one paired standard error. The restricted group is retrospective. These exploratory scores never informed log selection. Knowing that a planner is in trouble and knowing which change will help remain separate problems.

## What the planner learned from completed searches

In [122](../122-retain/report.md) the training label told the model which partial plan matched the commands used to make the goal. Keeping that prefix once often led to another loss a step later. Different commands might also reach the same board. This time the simulator scored **what each completed plan actually achieved**.

Take a decision with 16 children. The original planner keeps the best eight by log loss. The alternative keeps the best four plus ranks nine through twelve. Both branches start from the same parents and finish under the original log rule with identical work left. During training, compare the final number of wrong cells and give a large extra reward for an exact goal. At deployment, only a trained score and a threshold decide whether to make the change. No additional branches are simulated to make that decision.

The training sample contained 84 predicted misses across 59 earlier worlds, with 16 possible intervention steps per goal. The 1,344 comparisons yielded 329 improvements, 716 ties and 299 worse endpoints. **39 changes solved 23 distinct goals.** Some goals had multiple useful intervention points. These counts describe the training opportunities. They do not show how often the planner could identify the right moment in advance.

The [trainer](../../binary/train123.py) spent 526,064 board updates on the original searches and 3,992,576 on the alternate suffixes, excluding calibration and simulator checks. Training used 24- and 32-step goals from [121](../121-disagreement/report.md) and 122. It excluded the shuffled and merged families. The new start, goal and seed range on the scored run were separate from training. The 32-step horizon itself was seen during training.

## One opportunity to intervene

The fitted score was positive on 1,152 of the 1,344 rows. Repeated intervention would have put the search in situations absent from the training comparisons. We used an approximate optimal stopping rule. It spends the one permitted change when its estimated reward exceeds the estimated value of waiting. That value comes from a backward calculation on the training scores. The simple one-change control always acts at step seven, which gave the highest total training reward. Step nine was close at 35,612 against 35,714.

The [12-world pilot](pilot.json) preserved all 38 original successes and added one 16-step goal. Long successes stayed at 15/24. We [froze the method and checks](https://github.com/trapperl/causal-spectrum/commit/4c62417b95e709087e76ca7a352c76f58634aa9f) before the full run.

## What stayed intact

The predictor and learned routes were accurate even on unsuccessful plans. All 552,960 links were correct after 3,120 observed boards with 2,057,108 grains. Every one of the 2,880 selected endpoints matched its forecast. The missed goals therefore arose in search. The approximate rankings of unfinished plans could still be wrong.

The [independent replay](replay.json) checked the recorded permutations, legal switches, final rankings, selected words, predicted boards, protected choices and work totals. It recovered all 144 local graph cases. All 240 complementary 32-step paths were exact before and after attachment. On 120 separate eight-step goals, 121 log and 122 log, floor and learned choices reproduced. Removing the module preserved the log decisions in all 120 cases. The [pilot replay](pilot-replay.json) checked another 288 selections.

An [independent historical replay](legacy.json) checked the sequential interface on all 407 previously solved tasks from 122. With the original retry selected, 404 ended after the first search and three used the second. Every selected word, ranking and endpoint matched. Some historical tasks also contributed training data. This is a regression test.

Changing the selected retry matters. On those same three rescues the new module left 540, 606 and 188 wrong cells. The interface preserves the first planner's predicted successes. It cannot guarantee that a different retry will reproduce another module's rescues. The [usage guide](math.md) shows how to select either one or detach both.

## How far did integer arithmetic go?

The [16 coefficients](model.json) were fitted by solving regularized linear equations over rational numbers. The model rounds them once, then uses integer products, sums and threshold comparisons. A separate [exact rational calculation](precision.json) reproduced all 1,344 threshold decisions and all 84 first-switch choices on the training features. The published fit bounds every partial score by 476,624 in magnitude. The JSON occupies 1,001 bytes. A packed layout for just the weights and distinct threshold tables would use 160 bytes.

These measurements cover the new decision rule. The underlying mean-field projections and loss calculations still use floating point. The prediction graph still needs a routing system, observations and search workspace. The comparison concerns deterministic synthetic worlds with full goal boards and controllable observations. It makes no claim about performance against transformers.

## Reproduction and next step

Full regeneration reproduced [the saved result](summary.json). Retraining reproduced the pairs and model byte for byte. The 254 previous tests and 24 new tests passed. The initial scoring pass took 322.61 seconds of wall time and 721.20 seconds of CPU time with four threads, using a peak of 70,717,440 host bytes. The run used an AMD EPYC 9V74 CPU, Python 3.12.16, NumPy 2.3.5 and the optional GCC kernel. CPU work overlapped with other checks. These timings cover all six policies together. Single-user latency remains unmeasured.

For [124](../../binary/ROUTES.md#next-proposed-study--124), test whether changes in the original ranking gaps can locate a useful intervention and whether keeping new candidates for a second decision helps. Compare with both published retries under the same board budget.

[Commands to reproduce and verify](../../binary/ROUTES.md#reproduce-and-verify)
