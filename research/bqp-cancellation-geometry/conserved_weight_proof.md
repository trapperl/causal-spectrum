# A promised circuit the decision portfolio leaves unresolved

**Result.** The 60-wire, 420-gate input in [the gate list](conserved_weight_witness.json) has acceptance probability exactly 1/4. The unchanged Round 75 integrated solver returned UNRESOLVED with interval [0, 1−7/2⁴⁰]. It completed in approximately 259 seconds on the run reported here. Its prior benchmark's four-second timeout was disabled. Twenty-three additional gate readers declined. A new gate-only certificate decides this input and an infinite family by verifying conservation of Hamming weight.

The comparison uses the research branch at commit 75ed7f1fc580fdb00b57815f12601fbb0bb44abd. The [tool inventory](tool_inventory.md) distinguishes direct gate solvers from algebraic primitives that require a supplied residual or decomposition. This result disproves completeness of the frozen decision portfolio. A single finite witness cannot establish an asymptotic lower bound for altered budgets, different combinations of the primitives, or classical simulation in general.

## Circuit and exact answer

Start with twenty zero data bits and forty zero helper bits. Apply H to each helper. Compute the AND of each disjoint pair of helpers into a fresh data bit using a Toffoli. Leave the helpers untouched thereafter. A measurement of the data alone now has twenty independent Bernoulli(1/4) outcomes. In fact its reduced density matrix is diagonal: different helper strings are orthogonal. Each data string x with weight w has probability 3^(20−w)/4²⁰.

Apply 120 controlled swaps to data wires only. The file contains the three elementary gates for each swap. For control c and targets a,b these are CX(a,b), CCX(c,b,a), CX(a,b), in that order. When c=0 the action is identity, and when c=1 the two targets exchange. Every block is a permutation inside each weight class. All strings in a class have equal probability, so the entire distribution is invariant under each block. In particular the measured wire 0 has probability 1/4 after the final gate. Appending X to wire 0 gives a promised YES with probability 3/4. The historical comparison below concerns the uncomplemented gate list.

The layout and gate count are exact. The gate JSON has SHA-256 6b80d4b2920a54a7bf110deb177fd36167a9af5b001e97948cd01350cea4ca84. An independent calculation executes the 360 reversible primitive gates on every one of the 1,048,576 data strings, and sums the original integer weights on those that finish with bit 0 set. This reproduces 1/4 without using the conservation test or a 60-qubit statevector.

## What the archived methods did

| Method | Result on the same gate input |
|---|---|
| Round 75 standalone parity probe | [0,1]. The full Round 75 call, including Round 74 and earlier fallbacks, finished with [0, 1−7/2⁴⁰]. |
| Round 71 observable contractions | Forecast maximum bag sizes 61 (raw temporal), 82 (reduced temporal), and 55 (reduced min-fill), against its limit 19. The reduced polynomial still had 260 variables. These are costs of the actual candidate orders. |
| Rounds 42–47, 51 and 59–66 plus eight specialist readers | All 23 returned their unsupported-input exception. Round 42's local Boolean predicate exceeded its three-input limit. The shared two-phase parser found zero layouts. Eight named readers are listed in the replay code. |
| V5 exact Pauli, quotient and hybrid engines | Each exceeded its default 100,000-term budget. Their interval variants with the same budgets also exceeded the limit. |
| V5 diagram, tensor and statevector | The diagram hit 100,000 nodes. Tensor contraction reported width 9 or excess work at a width cap of 8. The statevector exceeded 262,144 amplitudes during preparation. |
| V5 signed sum and signed interval; modular evaluator | The two signed routes declined at their 1,200-variable limit (1,286 compiled variables). The modular elimination order exceeded width 24 at width 25. |
| V5 reflection and bounded basis witnesses | Reflection returned [0,1]. The witness routine cannot decide even with perfect amplitudes for all its requested vectors, by the bound below. |
| Separate Round 56 correction search | No result before an external 90-second cutoff. Its eventual verdict is unverified. The cutoff is separate from the completed Round 75 result. |

The automatic exact solvers in versions 1 through 5 were also run individually. Each exhausted its built-in engines and raised its budget exception.

For the bounded basis witnesses, there are exactly 2⁴⁰ computational basis amplitudes of magnitude 2⁻²⁰. Reversibility preserves their distinctness. In the computational basis any single vector has probability at most 2⁻⁴⁰. In the other tested basis, H on all 59 unmeasured wires, the triangle inequality bounds every amplitude by 2⁴⁰·2⁻²⁰·2^(−59/2), and therefore its probability by 2⁻¹⁹. Even all 24 default witnesses in a basis contribute at most 24·2⁻¹⁹, below the 1/3 needed to exclude either promised answer. The routine combines different bases by intersection of intervals, as required. This bound holds independent of its signed-count subroutine's runtime.

## A discovery rule that closes this miss

The [new solver](conserved_weight.py) receives the gates, measured wire and zero input. It verifies a prefix of fresh helper Hadamards followed by disjoint two-helper AND preparations. It checks that the suffix acts only on the prepared data, with an optional final output complement. No block labels or swaps are supplied.

For a fixed positive block limit b, consider every consecutive block of at most b reversible primitive gates after a reachable boundary. It touches at most 3b wires. Run its local truth table to check that the number of occupied bits before and after agrees on every input. Mark the end reachable when this succeeds. Induction on suffix length proves that the reachable boundaries are exactly those prefixes admitting a partition into verified conservative blocks. As each gate is reversible, conservation implies a permutation of every local weight class. Consequently every accepted partition preserves the data law. The decision uses L·2^O(b) local operations up to wire-index costs, and O(L) storage for fixed b. The default b=3 covers the displayed encoding. Other conservative circuits may require a different recognition argument.

Controls include 32 complete small statevector comparisons with different gate choices and both output complements. Replacing the conservative suffix by one CNOT that changes the measured probability to 3/8 is rejected. A suffix touching a helper is rejected as well.

## Reproduction and scope

Use Python 3 with NumPy and SciPy in this directory. The recorded run used Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0.

    OPENBLAS_NUM_THREADS=1 python conserved_weight_checks.py check
    OPENBLAS_NUM_THREADS=1 python conserved_weight_checks.py readers
    OPENBLAS_NUM_THREADS=1 python conserved_weight_checks.py legacy
    OPENBLAS_NUM_THREADS=1 python conserved_weight_checks.py portfolio

The proof obligation that survives is joint coverage after incorporating this or other invariants. Even restricting a general coverage claim to circuits with a single layer of initial Hadamards and a reversible classical suffix leaves a significant hurdle. Such a prefix supplies independent fair coins. Any polynomial-size Boolean computation on those coins can be written reversibly with fresh workspace, retaining the inputs and intermediate bits. Distinct coin strings stay orthogonal, so measuring the output gives the original acceptance probability. A uniform deterministic polynomial-time solver for that entire promised class would already derandomize bounded-error polynomial-time classical computation. The conservative suffix is the extra hypothesis used here. [Classical and randomized circuit simulation, Corollary 25.8](https://iccl.inf.tu-dresden.de/w/images/0/0f/CT2025-Lecture-25-print.pdf)
