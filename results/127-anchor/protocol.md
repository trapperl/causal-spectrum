# Experiment 127 · Creating a witness

Can a learner identify the missing relation between commands from a pair of new boards when calibration supplies no witness? Establish the placement lower bound, check when two boards suffice and retain an exact three-board alternative. Run on CPU. Do not use the 126 training job, its weights or its evaluation streams.

## Data and evidence

Freeze this protocol, [study](../../binary/scope_anchor.py), [detector and decoder](../../binary/bridge127.py), [search](../../binary/schedule127.py) and [pilot](pilot.json) before opening any score seed. Use the existing 125 blind calibration and the 110 prediction graph. No model weights change. The generator supplies the displacement laws and fields only to observation and evaluation code. Only the calibration inputs, replies, measured displacements and pins enter the new design. The geometry comes from the observed evidence. Search has no access to the hidden map, the source pairing, family name, goal, evaluation seed or future replies.

Use one cycle at seeds 15400127–15400132 for development and eight cycles at seeds 22700000–22700047 for scoring. Each cycle contains four ordinary blind layouts followed by one saturated layout and one obstructed layout. No rejection sampling or seed replacement.

* The **32 primary layouts** are fresh draws from the [125 blind family](../../binary/layout125.py). Horizontal shifts are hidden on both commands in the row calibration. Vertical movement identifies the third class.
* The **eight saturated controls** have 32 entirely free rows and 16 rows of the third material. Two boards have no room for the repeated placement.
* The **eight obstructed controls** force one free row, use horizontal pairs (−6, −5) and (−4, 4) and retain the other drawn shifts. The full row cannot be split into two universally readable sets. These deliberately hard controls do not estimate the natural frequency of either obstruction.

For each layout evaluate two worlds. Exchange the two hidden horizontal directions of target command 1 for the second world. Require identical calibration histories, including all source data, and lock the same schedules for both worlds before receiving any replies. Both twins share starting boards, command sequence and goal-generating word. Count 48 independent layout units, 96 evaluations. Never treat the two pairings, individual paths or cells as independent replicates. Report historic 125 cases and their constructed twins in a [separate replay](legacy.json).

## Method

Require the [conditions of the proof](math.md) before using the new construction. With F independently free sites and one global alignment bit, there are exactly 2^(F+1) joint maps. Spend one placement per free site plus one extra at an anchor under the opposite command. All claims of minimum board count refer to guaranteed recovery of every compatible map with **F+1 placements**, probing only free sites on noiseless single-command reset boards chosen in advance.

For each row, assign the free origins to two boards. Treat every grain as an edge between its two possible landings and collapse the occupied vertices to a common root. Adding an edge or an occupied vertex can create a cycle. These failures persist under further additions, so reject that branch, forcing a grain to the other board when possible. Otherwise try the less populated command first in column order, then backtrack. A full row must have 24 grains under each command. Rotating a solution can put column zero on the first board. Deleting origins preserves readability, so reuse a solved partition on a subset.

If an ordinary partition is impossible, an anchored one is impossible too. Otherwise try every possible single insertion into the retained partitions. If necessary, redo that row with the repeated origin fixed in both sets. Row independence makes one successful insertion sufficient. A limit of 50,000 search nodes per layout forces the three-board schedule without certifying that two are impossible. A budget stop counts against the guarantee check. Verify full column rank from the arrival equations independently of the search before querying.

## Comparisons

1. Frozen 125 leaves its blind guesses provisional and uses no extra boards.
2. Shuffling preserves the anchor and its two occurrences, other origins, commands, number of boards and each board's size. Only the division of the other origins changes.
3. The three-board reference uses two stripes under command 0 and a singleton under command 1.
4. The proposed method uses the certified split when possible and the three-board procedure otherwise.

The three purchasing arms use the identical decoder. For each of the two possible alignments, reduce arrival parity and departure constraints. Recheck candidate completions against the entire history. Count all unresolved links and use a compatible point map nearest to the frozen guesses in link Hamming distance. Score errors even on provisional links. A correct guess is not a certificate.

Use two complementary 32-step paths per world and one independent reachable 16-step goal, scored with the frozen width-eight log planner. Also report the protected 122, 123 and 124 retries and their endpoint forecasts. These three are descriptive. The planning code never receives the generating word. Report calibration and additional costs separately.

## Decision fixed before the score

* Require minimum-cost certificates in every layout, exact maps with no pending links in all 96 worlds, exact forecast paths and exact predictions of the endpoints of all selected words under the designed method. A search may still miss the goal. Require no false link certification by any arm.
* Require the three-board reference to recover every map and match the designed goal counts for all four policies.
* Report the raw two-board success fraction on the primary layouts, including any exceptions. Require the fraction minus two sample standard errors across the 32 layouts to exceed one half. The proof supplies explicit counterexamples to a universal two-board claim.
* Require each hard control to use a certified third board for its specified reason.
* For both exact path fraction and realized log goal success, require a supported gain over each of frozen and shuffled on the primary layouts. Average the two paired differences within a layout first. A supported gain exceeds twice its paired sample standard error. No multiplicity adjustment.

All checks must pass. Keep misses. The pilot passed all checks with two boards on 4/4 primary layouts. Its 8 primary worlds reached 8 log goals against 1 after shuffling and 0 for frozen. Both stress layouts needed the third board. The pilot includes one earlier development seed and is not a test.

## Reproduction

Use Python 3.12 and NumPy 2.3.5. From the frozen code commit run `OPENBLAS_NUM_THREADS=1 python binary/scope_run.py results/127-anchor` once. The runner refuses to overwrite records and immediately recomputes the full study. After publication use `--audit` to verify the saved score, or `--pilot --audit` to verify development.
