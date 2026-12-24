# 122 · What did the discarded possibilities teach the planner?

**The separate component worked as an add-on. Its benefit over simpler alternatives remains unproven.** We trained 32 coefficients and loaded them alongside the unchanged prediction graph from 110 and the planner from 121. On 480 fresh goals the combined system kept all 404 original successes and added three. A simpler change to the scoring rule also added three at the same cost. The [frozen decision](https://github.com/trapperl/causal-spectrum/commit/67c4c180f1656538e81a86c3a8406a6a0ef69099) passed four of seven checks and missed all three gain requirements.

One 32-step goal was solved only by the full learned component among the five single searches. It kept the correct partial plan twice when the original ranking would have discarded it. This is a useful example of transfer to a longer horizon. The experiment did not establish a general new capability arising from the combination.

[Protocol](protocol.md) · [Math and usage](math.md) · [Trained module](model.json) · [Pilot](pilot.json) · [Scored record](summary.json) · [Independent replay](replay.json) · [Historical successes](legacy.json) · [Retention audit](retention.json)

## Adding the skill versus replacing the planner

Start with the original log-loss search. If it forecasts a perfect match, use that plan immediately. Otherwise run the new planner and choose its plan only if the predicted number of wrong cells is lower. This rule preserves an existing success whenever the model predicts that success correctly. It was deliberately built into the interface.

Each row below uses the same starts, observations and goals. A single search has eight slots. Each retry starts over with eight slots and the same budget. The two long horizons are the primary comparison.

| Ranking | 8 steps | 16 steps | 24 steps | 32 steps | Long goals alone | Long goals with retry |
|---|---:|---:|---:|---:|---:|---:|
| Original log loss | 120 | 120 | 97 | 67 | 164 | 164 |
| Change the probability floor with time | 120 | 120 | 97 | 66 | 163 | 167 |
| Fit without parent history | 120 | 119 | 96 | 52 | 148 | 166 |
| Fit on survivors only | 120 | 119 | 98 | 67 | 165 | 165 |
| Fit on all candidates and parent history | 120 | 119 | 97 | 54 | 151 | 167 |

![Long goals, gains and losses for a single search and a second pass](comparison.svg)

**Replacing the original planner would have been a mistake.** On the 240 long goals the full learned ranking gained three and lost 16. It also lost one short goal. Adding it as a second opinion avoided all 17 losses. All 76 original misses were on the long tasks. The protected policy paid for those 76 retries, changing the final choice 26 times. Total wrong cells on the long tasks fell from 41,500 to 39,598, including errors on goals that still failed.

A single pass took 1,368,000 board updates across the long goals. Every retry method took 1,851,840, an increase of 35.4%. Across all 480 goals the increase was 30.1%. The benchmark shares identical calculations and evaluates every method for comparison. These totals represent what a deployed policy would use. They count exact and projected board updates, excluding ranking arithmetic.

## A solution that survived two bad rankings

The [demonstration](../../binary/case122.py) reran the actual sequential interface on the [three new successes](cases.json). The second pass saw the same initial conditions and goal. It had no access to the generating commands. Only after execution did we trace them through the rankings.

| World | Steps | Wrong cells under the original plan | What the second search changed |
|---|---:|---:|---|
| 22200048 · paired | 24 | 550 | At step 9 the true prefix rose from tenth to fifth. The no-history version also solved it. |
| 22200096 · paired | 32 | 606 | The true prefix rose from ninth to first at step 19, then from twelfth to sixth at step 21. Only the full learned version solved it. |
| 22200098 · merged | 32 | 188 | The competing plans changed earlier. The true prefix never needed a direct rescue. The time-based floor also solved it. |

Each ranking comparison uses the same candidates in the second search. Once the old search loses the generating sequence, it no longer sees the same options. The step 21 comparison is therefore a counterfactual ranking of the new search's candidates.

Across all long tasks, the learned ranking directly saved the generating prefix on 19 tasks. On six it saved the prefix multiple times. Only three of the 19 reached the goal, and two of those were new successes. In the other 16 the solution fell out later. The result echoes [121's one-hint replay](../121-disagreement/report.md), where putting a correct plan back once often failed to keep it alive.

## What was trained separately?

The [trainer](../../binary/train122.py) replayed 80 of the earlier worlds, excluding the merged and shuffled families. It used 16- and 24-step goals, including four extra 24-step goals per world. A smaller development fit had only 14 discarded positive examples. We expanded training and gave first-loss decisions eight times the usual weight before the final pilot and freeze. The final fit used 143,360 candidate rows from 8,960 decisions. Only **59 of 71,680 rejected candidates** were the start of the generating sequence. Each goal can have other solutions.

The full fit combines ranks, loss differences, rare-event penalties, time left and four measurements from the previous step. Its 32 double-precision coefficients occupy 256 bytes. The JSON includes two comparison fits and metadata. The rest of the system still needs the graph, interpreter, search code, forecasts and per-layout routing tables. New layouts still require observations. The fitting procedure is logistic regression using iteratively reweighted linear solves. The predictor was never refitted.

The merged and shuffled worlds at 32 steps test two changes at once. Neither family nor the horizon contributed training rows to the ranker. Those families and the horizon were present in previous research and in development pilots. On these 40 new goals the log planner reached 20, the learned planner alone 16, and their protected combination 21.

## Can the new component anticipate a future miss?

We never trained it to predict the final success of a search. At step eight of each 32-step **original** search, we instead recorded how strongly the fitted component favored its best candidate among the eight survivors. The score stayed out of the decision. A simple alternative uses the difference in log loss between the original planner's first and eighth choices.

The [warning test](warning.json) reports ROC area. A value of 0.78 means a randomly paired future success and failure were ordered correctly about 78% of the time, counting ties halfway. Accuracy at a single fixed threshold is a different measure.

| Signal at step eight | All 120 searches | 93 with the solution still present |
|---|---:|---:|
| Original log-loss gap | **0.853** | **0.781** |
| Full learned score | 0.777 | 0.756 |
| Survivors-only score | 0.772 | 0.754 |
| No-history score | 0.780 | 0.756 |

In the second column of results, 67 searches eventually succeeded and 26 failed. This retrospective subset tests anticipation of later losses. The planner cannot check membership in this subset without an answer key. The full learned score beat chance in both subsets by the project's criterion. The full fit did not clear either control. A useful early warning was already available in the old rankings. These data do not show that learning from discarded rows created that ability.

## Decision

Each world contributes the average of its two long-goal indicators. Differences and paired standard errors are percentage points over 120 worlds. The first three rows are required gains. Each must exceed twice its paired standard error. The other rows are secondary, with no multiplicity adjustment.

| Comparison | Gain | Paired SE | Worlds better / tied / worse |
|---|---:|---:|---:|
| Protected full vs original log | +1.25 | 0.72 | 3 / 117 / 0 |
| Protected full vs protected survivors only | +0.83 | 0.59 | 2 / 118 / 0 |
| Protected full vs protected time-based floor | 0.00 | 0.84 | 2 / 116 / 2 |
| Protected full vs protected no history | +0.42 | 0.72 | 2 / 117 / 1 |
| Full alone vs original log | −5.42 | 1.75 | 3 / 101 / 16 |

The pilot also missed all three gains. The budget, map, forecast and retention checks passed on the fresh run. Inference recovered all 552,960 links after 3,121 observations with 2,056,256 grains. All 2,400 selected endpoints matched their forecasts, including failed plans. The first scoring pass used 232.56 seconds of wall time, 231.31 seconds of CPU and 50,110,464 peak host bytes.

## What changed at the cutoff?

After fitting, the indicator for having at least eight strictly better log scores stood out. Its learned coefficient was +3.705, plus a small time correction. The corresponding weights are zero in the survivors-only model because it never trains on such a row. With the rank slope included and all other measurements held fixed, the mechanical jump from rank eight to nine is about **+3.34 logit units** at ten remaining steps. Actual candidates differ in many features. This coefficient alone does not tell us which candidate is good.

We ran a [post-fit intervention](../../binary/boundary122.py) on the same 240 long goals. We either removed the two terms for this indicator or transferred only those terms to the survivors-only model. No other weight changed. This is a diagnosis of the scored run and does not revise its decision.

| Change | Exact goals alone | Gained vs log | Lost vs log | With protection |
|---|---:|---:|---:|---:|
| Full trained model | 151 | 3 | 16 | 167 |
| Remove the two terms | 164 | 1 | 1 | 165 |
| Survivors only | 165 | 1 | 0 | 165 |
| Add the two terms to survivors only | 154 | 3 | 13 | 167 |

Removing the terms eliminated all three gains of the full model and restored 15 of its 16 lost successes. Its one new success was also solved by the survivors-only model. Transferring the terms produced three gains, of which only one coincided with a full-model gain. The [complete comparison](boundary.json) shows that the cutoff strongly influences which alternatives get explored. The rest of the fit matters for which of them succeed.

## Which earlier abilities were preserved?

- The [historical replay](../../binary/legacy122.py) reran all 401 exact log successes of 121 with the new component attached. All 401 used one pass and reproduced every ranking, command sequence and forecast. This includes 118 successes from the two families excluded from fitting. Some other replayed tasks also provided training rows. This is a regression check.
- On the 120 fresh worlds the [retention audit](../../binary/retention122.py) recovered the observations and route hashes, verified all 144 local cases of the original graph, and reproduced all 240 complementary 32-step paths exactly before and after attachment. It also recovered every original log search on 120 separate eight-step goals with the learned policy active.
- The [independent replay](../../binary/replay122.py) decoded the recorded permutations, checked the surviving prefixes, costs, terminal rankings, endpoints and protected choices. All 2,400 fresh selections and 240 pilot selections matched. It takes intermediate ranks from the record. Full regeneration recomputed those scores and reproduced the decision. The refit reproduced the same model bytes. All 254 tests in the handoff passed.

These checks cover the tested graph, inference and planning tasks. They cannot guarantee every earlier project ability in an arbitrary environment. The system still assumes deterministic outcomes, complete goal boards, controllable probes and a known search window.

## A next test

Train the second planner specifically on **when a different decision leads to a better completed plan**. During training, branch at a disputed cutoff and finish both searches under equal budgets. Reward a rescue only if it improves the actual final outcome. Compare with a fixed cutoff bonus and the time-based probability floor. Use the original log gap as a simple warning baseline. The learned model currently gets credit for matching a generating prefix even when the planner loses it immediately afterward.

[Reproduction commands and handoff](../../binary/ROUTES.md)
