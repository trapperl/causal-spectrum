# Multiple outcomes under one deadline

The revised solver decided **40 of 42 fresh promised inputs** within four seconds per circuit. The previous solver decided 35 of the same 42. All decisions matched the exact reference. Both solvers classified all six inputs with probabilities strictly inside the promise gap. Both remaining candidate misses were timeouts, one YES and one NO.

| Fresh readout | Promised inputs | Previous solver | Revised solver |
|---|---:|---:|---:|
| Direct measurement at varied depths | 6 | 6 | 6 |
| Clean AND flag | 12 | 12 | 12 |
| Perturbed computation followed by reversal | 12 | 8 | 12 |
| Perturbed reversal with spectator rotations | 12 | 9 | 10 |

There were 48 unfiltered circuits, with 10, 14 or 18 data wires. The revised solver gave 21/22 correct YES decisions and 19/20 correct NO decisions. Thirty-nine of the 42 promised inputs had acceptance probabilities strictly between zero and one. The direct measurements included two at 3/4 and one at 1/4. The other three promised direct measurements were deterministic.

## Where the five additional decisions came from

Four of the previously unanswered inputs admitted a single sufficiently probable string. A change to the contraction kernel let the solver evaluate each half of a 20-variable bucket separately. The largest product table in that step had 19 axes. The extra planning option and an alternative endpoint guess let the witness search reach cases that the earlier bounds left open. Total work and the number of possible table entries may still grow exponentially.

The fifth additional decision used a two-string block at 18 data wires. A Hadamard gate only mixes those two strings, and both produce output 1 after the remaining reversible gates. Before the mixing step, one string alone had probability at least 0.38403. Conservation of the block's probability gives the same lower bound on output 1 after the mixing step. That exceeds 1/3 and certifies YES under the promise. Independent validation gave an acceptance probability of approximately 0.88404. No claim about either individual member's final probability is needed.

The six known 18-wire development misses were replayed separately. The previous solver timed out on all six. The integrated solver certified all six, including the three that the previous single-amplitude probe had left unresolved. Times ranged from 1.45 to 2.94 seconds. All six decisions had a sufficient individual basis outcome.

## Is literal pooling useful?

The witness-only diagnostic independently decided 6/12 fresh spectator-rotation cases. Two answers came from summing distinct, individually insufficient outcomes. Four came from an invariant Hadamard block. Four cases exhausted the witness list and two timed out. Diagnostic calls had separate deadlines and contribute no extra decisions to the integrated score.

For example, in a 10-wire circuit two YES outcomes together carried 0.343115 of the probability. In a 14-wire circuit another pair carried 0.368634. Each pair crossed the decision threshold and neither member of the tested pair did so alone. The integrated solver had already answered both of these inputs by exact contraction.

For any circuit, each basis string is disjoint from every other. The masses found among output-1 strings give a lower bound on acceptance. The masses found among output-0 strings give an upper bound by subtracting from one. The measured answer can therefore be certified early as soon as one side rules out the opposite promised value. Picking a productive group and computing its mass cheaply are still open algorithmic problems.

## What the two misses tell us

With the deadline removed, the same bounded witness list spent 12.84 and 10.19 seconds on the two fresh misses. In each case it found about 19.1% of the mass on the correct side. Exhausting that list never certified either answer.

An exact post-test enumeration found the two most probable strings on the correct side. For the NO case they contributed 19.21% and 19.17%. For the YES case they contributed 19.29% and 19.23%. The totals were 38.38% and 38.52%. In both cases the two strings differed in just one bit. No individual string could have sufficed on either circuit. The diagnostic used the reference state to discover these pairs, so it is excluded from solver timing and coverage.

There was a gate-list-only way to find a sufficient group. In each missed circuit the differing bit was one of the last two spectator rotations in the supplied circuit. The frozen witness search simplified the gates first, cancelling or moving some of those rotations. The resulting circuit has the same output probability but presents a different choice of nearby strings to the heuristic. Keeping the original terminal Hadamards, and checking which output bit all four members of the corresponding block share, certified NO in 1.63 seconds and YES in 1.23 seconds on separate retries. The certified mass on the correct side exceeded 76% for both. This retry used only the gate list, the input and the measured wire. It received its own deadline after inspecting the failures. The blind result is still 40/42.

The next independent comparison should allow the candidate to inspect both the original and simplified endings within one shared deadline. Include circuits with no explicitly appended spectator rotations, and equivalent gate orderings that obscure a candidate group. This tests whether a useful choice of basis can be recovered from ordinary circuit structure.

## Reproduction and scope

The paired benchmark, the development replay and the standalone witness diagnostic used the solver and protocol at the freeze commit (source revision `c5b29bfb37`). The four-second limit is enforced by the benchmark subprocess. Timing depends on the host. No statevector or reference label enters a timed solver.

A subsequent synthetic test exposed an error in the sliced kernel when a unary arbitrary-precision array produced a Python integer scalar. The published implementation converts that scalar back to an array and includes an exact large-integer regression. The frozen benchmark recorded no such error. After sharing the reference state constructor with the pair diagnostic, all 48 reference probabilities reproduced exactly. Self-tests also compare the two contraction kernels and check witness bounds against a distinct sparse reference on 120 small random examples.

Run from this directory with Python and NumPy.

```sh
OPENBLAS_NUM_THREADS=1 python cancellation_geometry_v72_checks.py --selftest
OPENBLAS_NUM_THREADS=1 python cancellation_geometry_v72_checks.py
OPENBLAS_NUM_THREADS=1 python cancellation_geometry_v72_checks.py --development
OPENBLAS_NUM_THREADS=1 python cancellation_geometry_v72_diagnose.py
OPENBLAS_NUM_THREADS=1 python cancellation_geometry_v72_diagnose.py --oracle-pairs
OPENBLAS_NUM_THREADS=1 python cancellation_geometry_v72_diagnose.py --raw-block
```

[Protocol](cancellation_geometry_v72_protocol.md) · [Solver](cancellation_geometry_v72.py) · [Fresh paired rows](cancellation_geometry_v72_confirmation.jsonl) · [Development replay](cancellation_geometry_v72_development.jsonl) · [Unlimited-time witness trace](cancellation_geometry_v72_diagnostics.jsonl) · [Largest pairs from exact reference](cancellation_geometry_v72_pairs.jsonl) · [Original-basis retries](cancellation_geometry_v72_rawblock.jsonl)
