# When should a planner ask for evidence?

Freeze [the planner](../../../binary/spectrum_choice.py), [worlds](../../../binary/spectrum_choice_worlds.py), [evaluation](../../../binary/spectrum_choice_check.py), limits and this protocol before scoring. Development used previous planning worlds including the first recorded challenge, plus short checks. This is a CPU test of the combined decision. The thresholds are engineering choices, not calibrated probabilities of success.

## Cases

Use 60 distinct seeds 53182000 through 53182059. Rotate through the following conditions in order, 12 independent worlds each. No selection or replacement. For each seed use the demo layout 3 and challenge 20, a 24×24 board with 144 pieces and one reachable target after 32 moves. Give the planner the start, goal, horizon, observations, any rule packets and the promise of reachability. Keep the seed, generating actions, hidden map and condition private.

1. A valid shared rule. The target has four horizontal reset boards and one vertical board.
2. A single hidden exception to a shared rule, with the same readings.
3. Two competing rules, one valid and one with one hidden exception, with the same readings.
4. No sender. Seven reset boards leave one vertical stripe unmeasured.
5. A broken rule with six hidden exceptions, with the same readings as case one.

Each rule costs a separate sender eight prior reset boards. The target gets the packet only. Draw exceptions without replacement from the 432 vertical directions omitted by the first vertical stripe. The sixth-error case stresses a deliberate mismatch with the single-error assumption. Never compare the absolute difficulty of conditions as if they used identical observations.

## Decisions and controls

Every policy starts from the same serialized evidence on each world, except the full reference. A unique tested map permits one quick width-16 plan. Without one, observations must resolve ambiguity or the model abstains. An available direct reply always overrides a conjecture. Enable a temporary one-exception hypothesis for all policies after one newly detected discrepancy in a previously selected rule. Multiple detected discrepancies, an unresolved map or a remaining proof contradicting promised reachability cause abstention. Never restore a rejected rule to trusted memory.

* **Adaptive.** Ask if there is no resolved map or if a necessary reachability test rejects the current map. Otherwise charge one cell for a reset and up to two more for giving up search, capped by the initial endpoint mismatch for that extra credit. Model zero faults and one uniformly placed hidden fault with equal weight. Ask if the expected change covered by the proposed reading strictly exceeds the charge. Otherwise accept an exact prediction or search harder.
* **Fixed.** Always read the first unfinished stripe.
* **Targeted.** Always ask the same type of targeted question available to adaptive.
* **Think.** No extra reading. Spend the full search allowance if a usable map exists. Count abstentions in the denominator. Separately report the 36 worlds starting with a unique checked rule so that unavailable maps cannot explain the entire comparison.
* **Measured.** Obtain all eight target readings directly. Run the unchanged two-stage planner. This is a reference with extra evidence.

The targeted question separates competing packets if necessary. With a unique rule, maximize coverage of possible single repairs to any contradiction, then total endpoint sensitivity to sign reversals, then newly measured signs. Use the existing integer placement optimizer. At most one new observation is allowed. Recheck the old plan on a changed map. A query buys 144 readings and trades away half the candidate width. After a query allow a width-24 retry and 17,920 ranking updates. Without one allow width 48 and 32,864 updates. These are explicit work choices. The reset exchange rate is supplied, not a measured law. No timing cutoff. Charge decision CPU including diagnostics, the callback, any retry and forecast. Exclude initial evidence collection and independent scoring. Rotate policy order. Run up to three independent worker processes with one numerical library thread each, no GPU.

## Scoring

Execute all returned plans in the independent simulator. The primary comparison is exact executed goals for adaptive versus fixed with all 60 cases in the denominator. Require more hits and a two-sided paired exact binomial p-value below 0.05 on discordant worlds to claim superiority over fixed. Other comparisons and subgroups are descriptive. Report resets, total target boards, abstentions, wrong forecast cells and paths, predicted exact endpoints that failed, certified paths, endpoint errors on attempted plans, CPU, peak per-worker resident memory and maximum serialized memory. A certificate covers the complete path under arbitrary assignments of unmeasured signs. Any wrong certified path is a correctness failure.

Keep the first run for timings. Replay deterministic outputs independently of timing and check the earlier measured-map regressions. Report losses and ties. The question is whether this policy helps in these simulated settings. The test cannot establish an optimal price or an advantage in another domain.
