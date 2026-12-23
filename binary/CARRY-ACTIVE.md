# 063 · Does it help to choose a different experiment for each pendulum?

[Probe selector](carry_active.py) · [Tests](test_carry_active.py) · [Measurements](CARRY-HIDDEN.md) · [Batch plan](CARRY.md)

Suppose two pendulums respond almost identically to the first motor command. The next useful command might be one that separates them. Here the learner tries that idea using its memory of other pendulums. To test whether the choice depends on the particular body, we also give every target the sequence chosen for a different target.

## Observation budget

Use the [062 measurement design](CARRY-HIDDEN.md) with fresh random draws. Each of 16 independent blocks has its own labeled library of 4,096 bodies and 128 unseen targets. Both rod lengths, tip mass and both friction coefficients are hidden on every target. Each intervention starts hanging at rest, runs for 0.96 seconds and yields 48 sampled numbers or bits. All 16 available programs have identical duration, squared torque integral and zero net impulse. The body resets between interventions. No target gets the same program twice in one policy.

The first program is always number 0. Pair noise by target and program across policies. Freeze estimates after two and four programs, costing 1.92 and 3.84 simulated seconds per target, excluding resets. No target measurement from an unselected program enters a choice. All estimates and schedules are final before the evaluator checks any hidden property or forecast.

## Choosing the next program

1. Take the 48 closest training bodies under accumulated Hamming distance from the responses seen so far. Resolve ties by original library order.
2. Consider the recorded training responses for a candidate program alone. In turn, hide each of those 48 bodies' labels and predict them by averaging the labels of its four closest **other** bodies under the candidate's Hamming distance. Ties prefer the earlier member of the current neighborhood.
3. Divide errors by the five training range widths. Average the squared errors across all 48 bodies and five properties. Choose the unused program with the smallest loss. Ties prefer the lower program number.
4. Measure that response on the target and update the distances. Rebuild the neighborhood before making another choice.

This is a local prediction heuristic. It can mistake noise for a useful distinction. For final inference, every binary method uses the same 16-neighbor estimator over the full library from 062, independent of the selector's smaller internal prediction task.

| Method | Program selection | Response representation |
|---|---|---|
| active | Choose after each observation | Binary |
| yoked | Assign target i the entire active schedule of target i−1, wrapping at the start | Binary |
| random | Uniformly permute the remaining programs after the common first pulse | Binary |
| fixed | Programs 0, 1, 2, 3 in order | Binary |
| continuous | Same fixed programs | Standardized numerical readings |

The yoked control has exactly the same set of sequences in every block as the active method. It receives its own sensor readings. A gain over random alone could simply mean that a few programs are generally better. A gain over the yoked control tests whether matching actions to individual histories helps. The continuous comparison changes both the schedule and encoding. Compare fixed with continuous in 062 for the isolated encoding test.

## Decisions fixed before scoring

The [062 thresholds](CARRY-HIDDEN.md) apply unchanged. Joint identification requires all five errors to be within 15% of their respective range widths. The held-out forecast uses a separate motor program with relative RMS error at most 10% for each joint rate under the supplied simulator.

- **Primary question.** After two programs, require supported gains in joint identification over yoked, fixed and random schedules. A supported loss against any is adverse. Otherwise a missing gain leaves the claim unsupported. Report all three paired differences and their uncertainty, including small effects.
- **Does the benefit last?** Report the same three contrasts after four programs. Separately check the unseen forecast at both budgets. Report each property, since a useful trajectory forecast can coexist with poorly estimated friction.
- **Can we halve measurement time?** As a secondary test, require the active two-program rate minus the fixed four-program rate, less twice its paired standard error, to exceed −5 percentage points for both joint identification and forecast. Also report the comparison with four random and four adaptive programs. The five-point margin is a proposed practical tolerance.

Use one paired difference per independent block and the [shared decision rule](CARRY.md). The 2,048 targets share libraries within blocks. These comparisons are exploratory.

## Verification

Each target requires 17 scans of the 4,096 library rows. The four binary policies share the first scan, then make three more each. The continuous policy makes four. Including the standard fixture yields 1,124,112 exact candidate costs on the 16-target smoke test and 8,992,896 per scored block. The summary contains 78 scores and 62 paired contrasts. The exported block contains all schedules and the first eight examples. Regenerate the library with the saved base and [bank](carry_hidden.py). All blocks retain outcome bits in the evidence export.
