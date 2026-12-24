# 119 · Perfect replay, missing explanations and 24-command planning

Freeze this design, [implementation](../../binary/scope_counter.py), tests and [pilot](pilot.json) before opening seeds 21900000–21900071. Report the decision unchanged. Development uses 15400119–15400130 and the single failure of [118](../118-pair/report.md). No filtering by model success or simulator behavior.

## Fresh worlds

Repeat paired, changed, merged, shuffled, double and ordinary in order 12 times. Use 118's 48 by 48 torus, frozen predictor from 110, two commands, radius-six displacement window, target layout and source observations. The first four families are deliberate stress cases. The last two repeat 118's unselected masked and ordinary controls. Each layout has a shared three-class partition. Allow two classes to use the same move. The set of moves established on the source is present on the target. Their class pairing can change.

For the first four groups, hide the rare source grain on both commands. Randomize command order. One command separates two crossing column residues from a blocked horizontal direction. The other has a visible move across rows and two horizontal motions. The two observed source motions on this command share a column residue. The original four target panels use row colors and conceal both horizontal moves. In **paired** the two layouts use the same assignment. In **changed** the two horizontal moves swap on the target. In **merged** both horizontal moves are identical from the start. **Shuffled** permutes the paired target labels uniformly. Keep all observations even when the intended geometry fails to produce the expected evidence.

## Inference

Share the 115 calibration used by 118, with eight source transitions, four target panels and at most one isolated query per command. Each policy then has at most two additional single-step target boards. Charge each policy for the observations it consumes. The learner sees measurements and known displacements, without seed, world type, true routes or later outcomes. Reuse 118 when the new inference cannot operate. Compare to 118 on identical observations throughout.

When three displacements on one command fix all target classes and a second command replays perfectly with only two, [build the remaining explanations](../../binary/scope_alternatives.py). Use all permutations of the two observed displacements and any allowed third one, **including repetitions**. Filter by departures and exact replay on the original panels. Partition surviving explanations by the response they predict to a proposed board before observing the answer. Retain the entire response partition in the evidence. Certify a new map only with one remaining explanation in the policy's family.

| Policy | Decision |
|---|---|
| Safe | Minimize the sum of squared response class sizes for a single grain. Break ties by the same criterion on source-compatible explanations, then lowest origin. Retain all target-compatible explanations until the answer. Repeat if needed. |
| Target | Same single-grain search, breaking ties solely by lowest origin. |
| Pair | Look for two grains together whose open private destinations distinguish every remaining explanation. Otherwise fall back to the target policy. |
| Trust | Restrict the initial family to assignments matching source witnesses if any, then use the single-grain search. Test false certainty when the assignment changes. |
| Prior | Unmodified 118 joint strategy. |

A source witness needs singleton moves at the same origin for both commands. Restrict the full command to its three established moves, allow the entire window on the other. Distinguish accuracy, certainty, calibration replay, observation costs, and exact complementary 32-step paths. Use the two paths per world as in 118.

## Planning

Keep the [eight-command exhaustive check](../../binary/pair_challenge.py) from 118 on a separate start with four goals per world. Its joint label denotes the safe policy. For the long test draw a new start with tag 119101 and one uniform 24-bit command word with tag 119102. Give the [planner](../../binary/scope_flow.py) only the start, reachable goal, inferred routes, frozen graph and search settings. Run every selected program in the true world after planning. Count any program reaching the whole goal. Report original words separately, along with Hamming errors to the goal and between forecast and outcome.

Use a beam of eight prefixes ranked by a mean-field projection through the remaining steps. At every depth, advance both children with the exact graph compiled into local tables. For each child propagate probabilities of grain occupancy under equally likely commands, multiplying marginal probabilities for an open destination and no rival senders. Rank by squared difference to goal occupancy. Use exact cell errors at the last step. Break ties by smallest command word. This approximation can discard the winning prefix.

Compare with direct current-board Hamming ranking at widths 8 and 110 using the same safe routes, plus the same flow planner on 118 routes. Charge one update per exact board transition and one per approximate board step mixing the two commands. Include batched items individually. Cap each method at 4,096 updates per goal. These counts measure work in board steps. The two operations can have different runtime costs. Identical searches can share results. No complete enumeration of the long problem.

## Frozen requirements

Require all ten checks. A supported gain must exceed twice its standard error computed on paired worlds. No adjustment for multiple comparisons.

1. All 48 stress worlds show multiple target explanations, zero initial errors on the incomplete command and perfect 118 replay of the target panels.
2. Safe, target and pair certify the correct maps on every stress world.
3. Safe uses fewer grains than target with a supported gain across paired and shuffled worlds combined.
4. Trust makes at least one falsely certain prediction in changed worlds. Safe makes none anywhere.
5. Pair uses one extra board per stress world. Safe spends no extra board on ordinary worlds.
6. Safe achieves all exact maps and both exact paths per world with zero replay errors.
7. Safe forecasts all 256 short endpoints in every world.
8. Respect observation and long search caps. Flow evaluates at most 16 complete words per goal.
9. Flow reaches at least half the long goals and shows a supported gain over both direct and wide search.
10. Flow predicts the actual outcome of its selected plan exactly on every world, including any misses.

The 12-world pilot missed the third check. A mean saving of 0.50 grains on four stable worlds had paired SE 0.289. The pilot recovered all maps and reached 7/12 long goals. Verify by full regeneration and [independent flat-count replay](../../binary/replay119.py). A supplemental timescale diagnostic is separate from the decision.
