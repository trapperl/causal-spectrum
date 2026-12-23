# 005 · Does a spreadsheet get easier with practice?

A learner gets 16 worked rows and six unnamed formula buttons. It can change input values, try buttons, observe recalculation and build a formula for a new goal. Can it solve the next problem with fewer experiments? Does it still benefit when the buttons move?

This is a **small simulated spreadsheet**. The learner discovers button behavior by interaction. We supply the cell interface, two-bit value encoding, search procedure, goal examples and three-formula structure. The experiment measures transfer of observable button behavior. It does not teach a model to operate the Excel interface or invent arbitrary spreadsheet syntax.

[Simulator](sheet_world.py) · [Learner](sheet_learner.py) · [Program search](sheet_search.py) · [Study](sheet_experiment.py) · [CPU pilot](sheet-results/pilot.json) · [Runner](sheet_run.py)

## An actual attempt

In the first workbook at seed 749500 the learner tried all 96 button and input combinations to solve goal one. On goal eight it chose the following three instructions from 16 new example rows without another exploratory edit.

| Cell | Learner's instruction, zero-based | Meaning decoded afterward |
|---|---|---|
| D | Button 0 on C, B | MAX(0, C − B) |
| E | Button 5 on A, B | MAX(A, B) |
| F | Button 2 on D, E | ABS(D − E) |

Four programs tied on the examples. The selected one gave the correct output for every possible input row. Other ties led to wrong answers in this pilot.

## What counts as learning?

The [sheet](sheet_world.py) has three editable inputs A, B, C in the range 0–3. Setting D and E to formulas on pairs of inputs, then F to a formula on D and E, creates a persistent calculation. All three recalculate when an input changes. The scalar sheet and batched evaluator are checked against each other. A button computes one of minimum, maximum, sum capped at 3, subtraction floored at 0, product capped at 3 or absolute difference. A new random assignment hides their identities in each workbook.

A **probe** is one sandbox evaluation of a single chosen button on one ordered pair of input values. We count these and the number of program searches separately. We do not count presentation of the goal examples, internal table lookups, writing the final three instructions or scoring by the evaluator as probes. Zero probes still involves computation and 16 goal examples.

Each workbook has eight randomly ordered goals. Their full output tables differ and each depends on all three inputs. The generator uses three distinct buttons and two different input pairs. The learner can also try repeated buttons or repeated inputs. It receives 16 randomly sampled rows per goal. The evaluator runs the submitted formula on all 64 inputs, including **48 unseen rows**. It counts a goal as solved only for 64 correct answers. A matching formula need not reproduce the generating program. The learner never sees the hidden program, button names, audit answers or scores.

## Where the mathematics enters

- Each observed button response is a pair of bits indexed by button and context. An unobserved entry stays unknown. Replaying local tables through the intermediate cells lets the learner compose discoveries. Unresolved inputs propagate to the next cell.
- The [search](sheet_search.py) tries 54 choices for D, 54 for E and six for F. It ranks all 17,496 programs by fewest known errors, then most resolved examples, then program order. Each unresolved example costs 1 and each contradiction costs 17. Only a plan matching all 16 examples with no missing information can stop the ordinary learner.
- For a proposed plan, count how often each missing context is needed across the examples. Try the 12 most demanded unobserved contexts, breaking ties with a shared random order. Fill unused slots with fresh contexts. Replan after each batch until the examples fit. The stable sheet has only 96 primitive responses. Learning the entire table is possible and provides a simple ceiling.
- When controls move, use [contextual equivalence](../docs/context.md). Two previous buttons can be distinguished by a pair of inputs on which their known outputs disagree. For each current button, test the context distinguishing the largest number of surviving pairs. Remove incompatible old candidates, leaving unknown responses possible. Transfer a cell only if every surviving candidate explicitly agrees on its answer. The set of available operations must be preserved. This test does not identify entirely new operators.

All search scores and button responses use integer arithmetic. CUDA accelerates the batched search. The simulator, probe selection, auditing and bookkeeping run on the CPU. This is a binary rule learner with a supplied planning algorithm. There are no neural weights or language-model calls.

## Matched comparisons

All arms face the same targets, demo rows and tie-breaking orders. The four active learners start identically. Only the table of observed responses can persist across goals.

| Arm | What it knows before each goal |
|---|---|
| Fresh | Starts empty every time |
| Carry | Keeps every response it needed on earlier goals |
| Random | Starts empty and probes in random order throughout |
| Practice | Stores 12 new goal-directed observations per previous goal |
| Random practice | Stores 12 random new observations per previous goal |

For the two practice arms, at goal $j$ the learner knows exactly $12(j-1)$ contexts. Each assessment runs on a copy and may continue to a complete example fit. **These extra observations are discarded.** The continuing practice stream spends exactly 12 probes on that goal, including when it already has a solution. Both arms use the same directed search during assessment. Report additional probes separately from earlier practice. The carry arm measures actual cumulative cost, including initial learning.

We also replay the eighth goal with all six button positions moved by a random nonzero cyclic shift. Start from the carry table after goal seven. Compare starting fresh, blindly submitting the best old plan, identifying buttons with distinguishing tests, and identifying them in fixed input order. Count every identification probe. The two identification arms are told reassignment is possible. They get no button identities or shift. Blind submission can fail even on the examples.

## CPU pilot only

Two batches of four workbooks with seeds 749500 and 749600 gave the following **56 goals after the first**. The pilot is a rehearsal. The GPU run uses separate seeds.

| Method | Mean new probes | Solved within 24 new probes | Solved at stop |
|---|---:|---:|---:|
| Fresh | 85.07 | 0 | 45 |
| Carry | 2.36 | 47 | 48 |
| Practice | 40.07 | 20 | 46 |
| Random practice | 41.14 | 17 | 45 |
| Random | 95.36 | 0 | 48 |

Across all 64 goals including the first, carry used 768 probes and solved 54. Fresh used 5,400 and solved 51. Carry had exhausted the small table by the fourth goal in this pilot. Practice used 79.5, 76.5, 64.5, 45, 40.5, 24, 21 and 9 **additional** probes on average at positions 1–8. Random practice also improved. Remembering responses and choosing better tests are separate hypotheses.

On the eight remapped goals the distinguishing tests cost 10 probes on average and fixed-order identification cost 37. Both solved five goals, as did starting fresh. Blind reuse solved none. The remaining three mistakes show how sparse examples can leave competing programs.

## Reading the full study

The primary comparison is the difference in the fraction solved with at most 24 new probes on goals 2–8, practice versus fresh. Also compare practice with random practice at equal prior cost. Measure final exact accuracy and mean new probes alongside it. A lower probe count with poorer final accuracy is a tradeoff. Check the eight position-specific results for plateaus or reversals. Additional probes falling at later positions is compatible with simple caching. Performance relative to random practice measures any added value of the practice strategy.

Each of 128 independently seeded blocks contains 256 workbooks, giving 32,768 eight-goal sequences and 262,144 distinct goal instances before paired replays. Positions within a workbook share history. Differences and standard errors are paired across whole, equally sized blocks. In the summary, positive gains mean more exact goals, more exact within 24, or fewer new probes for the first arm. A gain within two block standard errors of zero is inconclusive. Look at the raw counts of demo failures, held-out failures, ties and searches as well. The smoke and timing blocks are excluded from all results.

## Reproduce

Use the project environment with Python 3.12 and NumPy 2.3.5 from the repository root. Use a fresh output directory. The [smoke reference](sheet-results/cpu.json) covers 978 searches, each with a winner, a score and a tie count.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p runs/sheet-tmp
export TMPDIR="$PWD/runs/sheet-tmp"
python -m unittest discover -s binary -p 'test_sheet*.py' -v
python binary/sheet_run.py --profile pilot --stage smoke --out runs/sheet-pilot
python binary/sheet_run.py --profile pilot --stage full --out runs/sheet-pilot
~~~

For the CPU replay, compare the digest in the resulting summary with the pilot JSON. Timing and environment metadata can differ. The overnight profile requires a pinned Git revision, CUDA parity and measured clearance under the [compute rules](../COMPUTE.md).
