# 124 · Can the first search locate a useful retry?

Freeze the [code](../../binary/scope_guard.py), [training evidence](training.json), [fit](model.json), [development pilot](pilot.json) and [replay](pilot-replay.json) before scoring seeds 22400000–22400119 on CPU. Keep the frozen decision even if a secondary comparison looks better.

## Why try one more step?

In [123](../123-outcomes/report.md) four of five direct long-goal rescues disappeared again on the very next step. Let the first search finish. If its endpoint forecast misses, use the history of score gaps and surviving parents to choose one intervention. Test whether keeping one continuation for each of the four newly admitted prefixes helps the final plan.

## Historical training

Use the same 84 forecast misses from 59 worlds as [123's training pairs](../123-outcomes/pairs.json). These are the 24- and 32-step goals from 121 and 122 after excluding merged and shuffled layouts. Keep all 16 choices of intervention time, steps 4 through 19 inclusive, on each goal.

The [collector](../../binary/collect124.py) checks the fitted maps, observations, starts, goals, full original rankings, predictions and chosen words against their source records. It reuses 123's one-step results, checking their executed words against the simulator. It separately completes the two-step alternatives from the same parents and compares forecasts against execution. Generating commands construct the goals and support retrospective checks. Neither those commands nor the actual first loss step enter the timing model.

At step t rank 16 candidates by marginal log loss, then word. Give the bottom half an eight-position bonus, keeping original order on ties. This retains ranks 1, 9, 2, 10, 3, 11, 4 and 12. The one-step strategy resumes log immediately. The two-step strategy gives the best child of each of ranks 9–12 a slot at t+1, then fills the other four slots in log order from all remaining children. Preserve log order within the kept and discarded sets. At every later decision use log. All terminal rankings use exact forecast Hamming error, then word.

## Fitting the timing

At each nonterminal step of the original search, retain the loss gap from first to last survivor (up to eighth) in sixteenths, rounded to nearest even and saturated at 65,535. Also retain the number of distinct parents represented. The original forecast gives the final predicted error. The [timing rule](../../binary/trace124.py) uses a four-step window ending at t+1, changes in the gap, parent counts, step, horizon, and interactions with the final error. This window is available because the original search has already finished. At test time choose among steps 4 through min(19, horizon minus 2). Both changes must precede terminal selection.

The [fit](../../binary/train124.py) assigns each completed intervention the 123 reward of 4,608 per extra exact hit plus the reduction in wrong cells. Fit separate rankings for one and two steps using all 120 unordered pairs of times within each goal. Regress reward differences on differences of 16 integer features with ridge penalty 8,192. Solve exactly, round coefficients times 256 to nearest even and select the highest integer score. Break ties toward earlier steps. The fixed two-step control chooses the eligible step with largest summed two-step training reward. This is step seven at horizons 16, 24 and 32 and step five at horizon eight. No timing decisions are revised on the fresh sample.

## Head-to-head test

Use 20 repetitions of 119's six groups in their previous order. Infer all routes from observations, including any uncertain cases. Reuse 110's frozen graph. Draw a common start and uniform 32-bit word per world with tags 124101 and 124102. Use its 8-, 16-, 24- and 32-step prefixes as the four reachable goals. Restart each search from the given board. The pilot uses two repetitions beginning at 15400124. Its seed range overlaps prior development runs.

| Name in the record | Choice after a predicted miss |
|---|---|
| log | No retry |
| learned | Frozen 122 ranking |
| outcome | Frozen 123 stopping rule |
| fixed | Fixed two-step schedule from the training rewards |
| one | Timing fitted on one-step completions, no extra protection |
| same | Two-step model chooses the time, no extra protection |
| two | Two-step model chooses the time and protects one continuation per new parent |

Run log once. A perfect forecast ends the task for all methods. Otherwise pay for one fresh search per retry method. Adopt it only for a strictly smaller predicted error. The matched comparison of **two versus same** isolates the next-step quota with identical timing. Comparing **two versus fixed** tests timing at identical protection. Score all selected plans against the simulator. The benchmark can share identical calculations, charging each method its full deployment budget.

A pass costs 332, 1,660, 4,012 or 7,388 board updates at increasing horizons. These sums include exact graph steps and projected steps. Report timing and trace memory separately. Equal numbers of board updates need not imply equal runtime.

## Ten required checks

1. Every pass obeys the horizon budget. All six retry policies pay for exactly the same predicted misses.
2. Every inferred map is complete and correct.
3. Every executed endpoint matches its forecast.
4. The protected two-step model loses no exact log success at any horizon.
5. The two-step model improves long exact goals over log alone.
6. It improves over 122.
7. It improves over 123.
8. It improves over the fixed two-step policy.
9. It improves over the separately trained one-step policy.
10. It improves over the same timing without the extra protection.

For each of the six gains, average paired differences in 24- and 32-step exact indicators within each world. Require a strictly positive mean exceeding twice its paired standard error, using the sample standard deviation across worlds divided by the square root of the world count. All ten checks are required. Error reductions, withheld families, counts of prefix rescues and losses, and the single horizons are secondary. No multiplicity adjustment is applied.

Recompute the record and [independently replay](../../binary/replay124.py) saved decisions. Check 110's local graph, both 32-step paths per world before and after attachment, and 122 and 123 choices on separate eight-step goals using tags 124201 and 124202. Exercise every retry there even on successes. Verify log after detachment. Replay the 123 deployment history with the new module attached. Report any regression.

## Development evidence

Leave one historical world out at a time, excluding both its goals if present. The two-step timing fit solved seven of the 84 misses, the fixed control ten and the matched one-step retry six. The 12-world pilot gave 36/48 original successes and 37/48 with the two-step retry. Every arm reached 13/24 long goals. The four integrity checks passed and the six gain checks missed. Proceed without tuning on the fresh worlds.
