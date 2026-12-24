# 125 · Can the model identify a missing alignment before planning?

Freeze the code, pilot and this decision before opening the score. Use the CPU runner with Python 3.12 and NumPy 2.3.5. Keep every seed. Do not tune on the score.

## Cases

Cycle through paired, changed, unique, blind and mixed in that order. Pilot on 15400125–15400134. Score 12 cycles on 22500000–22500059, splitting by whole world. Each target is a fresh 48 × 48 layout with two commands and a common hidden partition. Offsets must come from the measured history. Only the generator and scorer receive the true field and laws.

* Paired and changed use [119's calibration](../../binary/scope_counter.py) with a rare direction hidden on the source. The two commands expose opposite strips of the target. In changed, command 1 exchanges two classes on the target. Both are primary, even on a failed detection.
* Unique uses the ordinary calibration and fresh motion laws. Do not spend an extra observation on a solved world.
* Blind uses cyclic row panels on which neither command distinguishes two horizontal shifts. Mixed uses two-row bands, changing the ambiguous pair by row, and measures command 1 at the first mover under command 0 when available. These two deliberate stresses must retain uncertainty. No claim of impossibility follows from abstention.

See [the generator](../../binary/layout125.py) and [an identical-observations test](../../binary/test_layout125.py). The family name, source pairing and seed never enter the new proposal. The [110 graph](../110-probes/summary.json) and planners stay frozen.

## Comparison

First run the [certificate](../../binary/probe125.py) on calibration alone. Require two possible alignments, evidence for a binary choice at every independent free origin, a separating witness, blocked calibration landings, successful replay for both alignments, internal triples under both commands and a valid stripe split. Try either command. Lock the two panels before either answer. The [conditional proof](../124-guard/alignment.md) assumes the complete displacement sets, common partition, exact graph and noiseless reset observations. A count from constraint propagation alone is insufficient.

Use the frozen safe procedure from 119 as the no-change comparison. It may leave its budget unused. Compare the two planned boards with a fixed row-major division and a shuffle of exactly the same sites, commands and panel sizes. Give those three arms the same decoder using arrivals, departures and both possible alignments. Keep the compatible completion closest in link Hamming distance to the frozen guesses. Flag every non-invariant link and count errors even on abstention. Use the unchanged safe procedure if the construction is unavailable. Count source, calibration and additional interventions separately from evaluation. A probe failure must never trigger a new scoring seed.

Each arm predicts both complementary 32-step paths and attempts one independent reachable 16-step goal. Score the executed word, including when the predictor is wrong. Compare width-eight log search across arms. Also report the protected 122, 123 and 124 retries, preserving log on ties. The latter three are descriptive. No planner receives the generating word. Keep repeated forecasts and goals paired within world.

## Decision

Require all of the following on the recorded worlds.

1. On every primary world, certify the minimum and achieve it with two boards and exactly one grain per free site plus one witness. Match costs across the three two-board schedules. Certify every link correctly, keep every path exact, and predict all selected plans' endpoints exactly.
2. Record zero incorrect certified links across all arms and worlds. Pass the unique and stress checks above. Add no interventions on any world the frozen method solved exactly.
3. For primary worlds separately compare the fraction of exact paths and the indicator of a reached log goal against each other arm. Each of the six paired mean gains must exceed two sample standard errors across worlds. These are descriptive thresholds with no multiplicity adjustment.

In the [first development pass](development.json), retaining frozen guesses independently left all four fixed and shuffled point maps inconsistent with some follow-up observations. Before freezing, we changed the point estimate to the closest compatible completion in each arm. The development file is a historical record, excluded from replay. The [revised pilot](pilot.json) met all checks except the planning comparison. Log reached 4/4 primary goals after design and 2/4 after shuffling. The difference was 0.5 with standard error 0.289. The decision is unchanged for scoring.

Run `python binary/scope_run.py results/125-witness` once on a clean checkout of the freeze. Add `--audit` to regenerate and compare the entire result from a saved record. Use `--pilot --audit` for development replay.
