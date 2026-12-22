# Can gate order certify the sign of every promised circuit?

On the previously unresolved archived input, the order in which path bits leave the circuit gives the exact answer. For the universal proof target, the stronger conclusion is negative: the decision promise does not imply a small structural table width for the raw path polynomial, under *any* ordering of its variables.

## Retiring a path bit

Use the general [circuit-to-cubic compiler and decision normalization](cancellation_geometry_v67_proof.md). In its compiled observable circuit C†ZC, a Hadamard on a wire connects the old bit a to the new bit b by the sign (−1)^(ab). Subsequent diagonal gates on that wire refer to b. Once this Hadamard edge has been included, the compiler will never emit another monomial containing a. It records a in the order at that point. Fixed endpoint bits do not require summation. This optional record leaves the polynomial and its normalization unchanged.

Eliminate variables in their recorded retirement order. To bound the structural width, view the phase gates as arriving in time order. At a retirement step, a factor touching the retiring bit comes either from a gate already seen or from a previous elimination. Any other bit in those factors is still live at that cut: already retired bits have been summed, and a future bit cannot appear in an earlier gate. This property holds inductively for the product of the factors after summing the retiring bit. There is at most one current path bit per wire and possibly its replacement on the wire being updated. Thus for q wires the largest bucket has at most q+1 binary axes. Cancellation of duplicate monomials before elimination can only reduce the structural graph. The program independently checks every proposed bucket against the final polynomial's factor scopes before contraction.

With width w and L gates this gives deterministic exact evaluation in poly(L) times 2^w bit operations for compactly labeled wires. There are O(L) path bits and the integers have O(L) bits. Logarithmic verified width suffices for polynomial time. The implementation forecasts the width before allocating any large table and defaults to a width budget of 18. Width-sensitive simulation by contraction is established; the implementation reuses the project's exact integer contraction and adds the compiler-derived schedule. [Markov and Shi](https://arxiv.org/abs/quant-ph/0511069)

## Controlled replay on exactly the same polynomial

The archived 17-wire, 283-gate stress circuit has 307 free path variables and 324 compiled Hadamards. The following orders all use that same raw cubic polynomial. Entry counts exclude setup and describe the sum of the sizes of the bucket products.

| Variable order | Largest bucket width | Bucket entries | Execution |
| --- | ---: | ---: | --- |
| Path bit creation | 39 | 4,117,675,405,138 | Forecast only |
| Greedy minimum fill | 23 | 68,783,326 | Forecast only |
| Path bit retirement | 17 | 30,718,266 | Exact contraction |

The exact output probability was 16607/65536 on the original NO instance and 48929/65536 with the final output flip (YES). Both matched independent statevectors. Round 67's bounded certificate had returned [0,1] on the original. Round 11 had already computed the answer by rewriting the polynomial and using a width-19 order, reporting 12,733,750 entries. Hence this replay establishes that the gate order alone is sufficient here. It does not establish a new speed record. Another 123 compiler checks, including empty circuits, nonzero inputs and gate aliases, matched statevector probabilities. The Round 67 checks also reproduced their archived output.

## A counterexample to a universal ordering theorem

Consider the specific claim that every gate list with p≤1/3 or p≥2/3 has a variable order giving O(log L) bucket width on its raw compiled polynomial. The following construction refutes the claim.

For n=4r+2 (r≥1), apply Hadamards to all zero inputs, then one CCZ on every triple of wires, then Hadamards on all wires. Read the parity of all wires into wire zero using CNOTs. Every CCZ is implemented as H-Toffoli-H in the project's gate alphabet. The diagonal phase is the Boolean polynomial F consisting of the sum of all distinct triple products.

Flipping every bit preserves F. In F(x+1)+F(x), where 1 denotes the all-ones vector, each quadratic coefficient has multiplicity n−2, each linear coefficient has multiplicity (n−1 choose 2), and the constant has multiplicity (n choose 3). All three are even for n=4r+2. After the final Hadamards the contributions from x and its complement therefore cancel at every frequency of odd parity. The measured output is zero with certainty. Flipping that output gives the opposite promised label with certainty. Indeed for any cubic single phase and parity s the measured sign is the uniform mean of (−1)^[F(x+s)+F(x)], a quadratic sum. This is the signed-derivative identity already used by the project.

In the raw observable polynomial the phase after the first data Hadamards contributes one cubic monomial for every triple of the n initial path bits. The conjugate phase involves a different set of path bits, separated by the middle parity measurement in the observable circuit. In this gate encoding the intervening final data Hadamards and the parity readout leave a distinct forward and backward path segment on each wire: the parity network's compiled control phases meet each data wire and its target carries Z. Hence the forward triples survive literal monomial cancellation. Their primal graph contains a complete graph on n vertices. In every elimination order, immediately before the first of these n variables is summed it is still adjacent to the other n−1. The structural bucket has at least n axes. Ordinary dense tabulation therefore requires a bucket of at least 2^n entries. The circuit description has O(n³) gates, so this rules out a universal polynomial bound for this raw-table ordering strategy. It gives no lower bound for symbolic sign certificates, changes of variables, or adaptive representations.

The checks inspect the actual compiler output for all triples for n=6,10,14,22,30 and both labels. At 30 wires the retirement order has width 31; every order has width at least 30. Only the forecast was computed above the test width budget of 12. The all-size conclusion comes from the clique and the translation identity, independently of these measurements.

## Research consequence

This closes one proposed proof route. Optimizing the order of dense tables on the raw compiled observable cannot suffice for P = BQP. Even the strongest possible decision promise can coexist with exponential table width. The example has a short symbolic sign certificate nonetheless. A positive general theorem would have to control the cost of *finding and representing* cancellations, or decide the sign by another route that avoids full tables.

[Solver](cancellation_geometry_v68.py) · [Reproduction](cancellation_geometry_v68_checks.py) · [Raw results](cancellation_geometry_v68_results.jsonl)

Run `OPENBLAS_NUM_THREADS=1 python cancellation_geometry_v68_checks.py` from this directory.
