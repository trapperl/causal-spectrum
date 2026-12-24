# 123 · Can a planner learn when to change its mind?

Freeze this protocol, the [fit](model.json), [training pairs](pairs.json), [planner](../../binary/scope_outcomes.py), [pilot](pilot.json) and [independent checks](../../binary/replay123.py) on the research branch before scoring 22300000–22300119. Use CPU throughout. Keep the decision and earlier studies unchanged after scoring.

## Intervention and feedback

Reuse 119's observation procedure, 110's frozen graph and 121's log search. Search keeps eight command prefixes. Both commands extend each parent. At steps 4 through 19, excluding the final step, compare two selections on **exactly the same 16 children**.

- Log keeps ranks 1–8. Lower marginal log loss wins, then smaller command word.
- Give ranks 9–16 a bonus of eight rank positions and break ties in original rank order. This interleaves the two halves. The retained ranks become 1, 9, 2, 10, 3, 11, 4, 12.

Use the published 121 and 122 worlds, excluding shuffled and merged layouts. Include the 24- and 32-step goals whose original forecast misses, the condition that would actually pay for a retry. The training horizon now includes 32. All published drops on these two horizons occurred by step 19. This is a development choice. The [trainer](../../binary/train123.py) verifies source digests, inferred routes, measurements, start, goal, complete log rankings, chosen word and endpoint. It uses the requested word to recreate the goal. No word label enters the fit.

Change **one** cutoff at a time. After the intervention, finish with ordinary log ranking and choose the terminal word by exact forecast Hamming error. The original search supplies the unchanged completion for every fork. Each comparison has the same parents, number of slots and remaining board updates. Execute both locked words in the simulator. Check forecasts even on misses.

For errors A before and B after the intervention, use reward

~~~text
4608 × (1[B = 0] − 1[A = 0]) + A − B
~~~

An exact rescue outweighs any partial error reduction. Negative examples include worsened endpoints. Unchanged outcomes receive zero. [Each row](pairs.json) stores seed, horizon, step, A, B, alternate word and 16 features. Multiple decisions share a world and an original completion. Count unique goals as well as rows.

## Fit a single intervention

The [gate](../../binary/fork123.py) compares the four entering children to the four leaving. Features include pairwise wins minus losses for parent rank and six existing measures, sibling relationships, diversity of parents, position in search and time remaining. Use 122's floating projections and measures. The new model consumes ordinal comparisons and integers. Fit ridge regression with penalty 256 on every coefficient, including the constant column. Solve the normal equations over rational numbers and round coefficients times 256 to the nearest integer, ties to even. No floating-point normal equations or optimizers are used.

A positive score alone would switch on 1,152 of 1,344 historical decisions. Training estimates a **single** change followed by log. Limit the new retry to one change. For each eligible step estimate the value of waiting by backward induction. Start with zero after the last eligible step. Set the threshold at step t to the value at t+1. For the value at t, take the rounded mean over training rows at t of the maximum of the integer score and the threshold. Pool both training horizons. Truncate the recursion at the earlier of step 19 and the penultimate step of the requested horizon. At inference, switch at the first score strictly above this threshold, if any. This is an approximation. Future scores can depend on current evidence.

The fixed one-time control chooses the step with the largest total realized reward on the same training pairs, breaking ties early. This selects step 7. We examined training rewards and score distributions before choosing the controls and stopping rule. Only the new 120-world score tests generalization.

## Fresh comparisons

Use 20 repeats of 119's six groups in their existing order. Include unresolved layouts. Use start tag 123101 and word tag 123102, with a uniform 32-bit word and its 8-, 16- and 24-bit prefixes. Restart search independently for each horizon. The development pilot uses two repeats starting at 15400123. Earlier pilots used overlapping seed ranges.

| Policy | Ranking before terminal selection |
|---|---|
| log | 121 log, probability floor 0.000001 |
| floor | 122 horizon-dependent floor |
| fixed | Fixed eight-position bonus at every eligible decision |
| scheduled | Same bonus at step 7 only |
| learned | Frozen full 122 ranker |
| outcome | Fitted stopping rule with at most one bonus |

Run every arm alone for diagnosis. For deployment run log first. Skip a retry on a predicted exact goal. Otherwise run a second search from scratch and switch only for strictly lower **predicted** error. For comparison, identical updates across policies can be shared. Charge each policy all logical board updates, including the entire retry when applicable. Single-pass totals are 332, 1,660, 4,012 and 7,388. Ranking arithmetic and fitting are separate. Equal board work need not mean equal time.

## Nine required checks

1. All single-pass budgets agree with the formula, and all protected retries pay for the same misses.
2. All inferred maps are complete and correct.
3. Every selected endpoint forecast matches execution across the six arms.
4. Protected outcome loses zero exact log successes at any horizon.
5. Protected outcome improves exact long goals over original log.
6. It improves over protected floor.
7. It improves over protected fixed.
8. It improves over protected scheduled.
9. It improves over protected learned from 122.

For each gain, average the paired differences of the 24- and 32-step exact indicators within each world. Require the mean to exceed twice the sample standard deviation divided by the square root of the world count. All nine conditions must hold. Report the component results even if the joint decision misses. Report other horizons, excluded families, reductions in wrong cells and single-pass performance separately.

At step eight of the 32-step log search, test whether a lower predicted switching benefit anticipates eventual success. Compare ROC area with the best-to-eighth log gap, counting ties halfway. Use [122's paired uncertainty estimate](../../binary/warning122.py) and require at least five goals in each class. Repeat on the retrospective subset where the generating prefix still survives. Never use this diagnostic in search. These analyses are exploratory with no multiplicity adjustment.

Regenerate the complete score. Independently replay recorded orders, costs, terminal rankings, forecast checks and protected selections. Recheck the local graph, inferred routes and both complementary 32-step paths before and after attachment. Compare 121 log and the three reused 122 arms on separate eight-step goals using tags 123201 and 123202. Check log again with the module removed. Report discrepancies even if all primary checks pass.

## Development result

On the 12-world pilot the original and protected outcome planners both reached 15/24 long goals. Outcome recovered one 16-step miss. The 122 retry reached 17/24 long goals. All five gain checks missed and the other four checks passed. Proceed without retuning.
