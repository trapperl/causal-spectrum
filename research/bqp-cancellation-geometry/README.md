# P = BQP? — cancellation geometry experiments

Checkpoint: 2026-12-10. This is a separate exploratory side project, not a result of the Quantum Reality research program and not a proof of P = BQP. This file preserves the original research checkpoint.

## Restart here

The goal is a deterministic classical polynomial-time decision algorithm for general bounded-error quantum computations. The working gate set is Hadamard + Toffoli (with X and CNOT). The experiments compute exact rational probabilities or certified bounds and may take exponential time. None establishes a worst-case polynomial bound.

The motivating question is whether lifting a small, difficult problem into a larger space reveals relationships, rotations or destructive interference. The working name **cancellation geometry** is provisional.

### Code and prior results

[Two parity checks on direct circuits](cancellation_geometry_v75_results.md) certify a 20-wire decision from 1,536 populated strings, show why one parity cannot certify it at the same cut, and score 3/16 on a fresh fractional-promise replication without adding full-solver coverage.

[Interior certificates and gate-dependency cuts](cancellation_geometry_v73_results.md) recover the withheld boundary on eight fresh buried-rotation draws in both gate orders, validate a mixed-readout projection bound, and expose a single-string limitation on direct controls.

[Multiple outcomes under one deadline](cancellation_geometry_v72_results.md) compares two solvers on the same fresh inputs (35/42 and 40/42), identifies two cases where every individual basis outcome was too small, and records a gate-list-only group certificate on both in separate retries.

[Blind decision benchmark and single-amplitude follow-up](cancellation_geometry_v71_results.md) record 46/46 promised answers on a development replay, 41/47 on a fresh panel, and the table budgets behind the six misses. The follow-up certified three of those six on a separate budget.

[Symbolic signs and forced-sector decisions](cancellation_geometry_v69_proof.md) solve the raw-width obstruction directly and certify promised labels from one intermediate wire, with explicit limits on sparse-column reconstruction and affine input patches.

[Gate-order test and worst-case obstruction](cancellation_geometry_v68_proof.md) recover the archived 17-wire answer and disprove a universal logarithmic-width bound for any variable ordering on the raw path polynomial.

[Universal circuit coverage audit](cancellation_geometry_v67_proof.md) connects the cubic path compiler to the recent cancellation rules, tracks the true decision margin, and identifies a promised archive input that remains unresolved by the combined bounded driver.

[Round 66 proof and checks](cancellation_geometry_v66_proof.md) recover signed cancellations in fully connected triangle readouts, contract two surviving weights using four counts, and bound which gate instances can meet the decision promise.

[Round 65 proof and checks](cancellation_geometry_v65_proof.md) give an exact deterministic evaluation of independently switched triangles, including dense coordinate rewrites, and identify a cancellation the current solver misses on fully connected readouts.

[Round 64 proof and checks](cancellation_geometry_v64_proof.md) extend the measured-direction test to quadratic cosets, give a classical sampler, and verify exact decisions on a growing family with interacting pairs.

[Round 63 proof and results](cancellation_geometry_v63_proof.md) recover the shared-mask parity planes under invertible binary coordinate changes and compute the family decision using one quadratic sum. The projection criterion also yields a deterministic promise-decision bound for a broader subclass.

[Round 62 proof and experiments](cancellation_geometry_v62_proof.md) show how the polar matrix reveals hidden parity pairs on the shared-mask family and measure the effect of changing coordinates.

[Round 61 proof and tool audit](cancellation_geometry_v61_proof.md) gives a polynomial-time certificate for the previous exponential branch, derives all affine Fourier support constraints, and tests how far the solver can discover forbidden parity patterns. See the [solver](cancellation_geometry_v61.py), [checks](cancellation_geometry_v61_checks.py), and [raw results](cancellation_geometry_v61_results.jsonl).

[Round 60 proof](cancellation_geometry_v60_proof.md) gives an indecomposable promised circuit family with simultaneously linear selector and path-difference parameters. Conditioning first on the measured parity solves this family with one quadratic sum. A second coupled family shows the limit of the split. See the [gate solver](cancellation_geometry_v60.py), [checks](cancellation_geometry_v60_checks.py) and [results](cancellation_geometry_v60_results.jsonl).

[Round 59 proof and limits](cancellation_geometry_v59_proof.md) answers the [decision research plan](decision-research-plan.md) for two cubic phase layers. A polynomial discovery step groups interference by path difference. Exact evaluation costs 2^d times a polynomial in input length, with an unbounded family at d=0 and a separate promised family at linear d. See the [solver](cancellation_geometry_v59.py), [checks](cancellation_geometry_v59_checks.py) and [results](cancellation_geometry_v59_results.jsonl).

[Round 58](#round-58--bounding-the-unfinished-last-cell) constructs a magnitude certificate for the expensive cell on seed 770047 and measures its cost against matched exact evaluation.

[Round 57](#round-57--can-cell-order-avoid-an-expensive-contraction) exhausts the ordering choices on 25 residuals and diagnoses what the uncertainty bounds would need to reveal.

[Round 56](#round-56--certifying-both-promised-outcomes) tests direct data-wire readout, separates early certificates from exact answers, and checks the method on a second set of circuits.

[Round 55](#round-55--do-guarded-splits-compound) tests repeated splits on 20 fresh circuits at four input sizes and identifies a limitation of the benchmark readout for decision experiments.

[Round 54](#round-54--when-to-decline-a-split) tests a one-proposal abstention rule on 20 fresh circuits. The [script](cancellation_geometry_v54.py), [raw timings and exact checks](cancellation_geometry_v54_results.jsonl) and [per-circuit chart](cancellation_geometry_v54_work.svg) are archived here.

[Round 53](#round-53--can-the-phase-pick-a-bit-cheaply) tests a frozen selection rule on fifteen fresh circuits, counting selection and branch-planning costs. See the [experiment](cancellation_geometry_v53.py) and [per-circuit results](cancellation_geometry_v53_results.jsonl).

[Round 52](#round-52--a-small-interface-inside-the-51-bit-block) tests which single-bit restrictions simplify the 51-bit cubic summand found in [Round 51](cancellation_geometry_v51.py). The [script](cancellation_geometry_v52.py) and [results](cancellation_geometry_v52_results.jsonl) include the full phase and exact circuit check.

| Question | Where it stands |
| --- | --- |
| Can certified bounds decide a promised case before exact evaluation finishes? | Already demonstrated on selected cases in [Round 16](cancellation_geometry_v16.py) and revisited in [Round 18](cancellation_geometry_v18.py). |
| How much degree can a sign-reversing translation require? | The arbitrary-length argument below extends the planted examples in Rounds 38–39. It gives a degree bound for this family in the chosen coordinates. |
| Can a deterministic algorithm reach a decision for every promised circuit in polynomial time? | Open. The experiments give no general bound on the work needed to find enough cancellation or control the remainder. |

When recording a new round, identify the closest earlier script or argument and the specific question the new work answers.

## Proof target and missing step

The conjecture is P = BQP. The inclusion needed is BQP ⊆ P. A sufficient target is one deterministic classical algorithm that distinguishes acceptance probability at most 1/3 from at least 2/3 for every promised circuit over a fixed universal gate set, in time polynomial in its description length. A guaranteed additive error strictly below 1/6 suffices. The time bound must include discovering any representation, performing arithmetic to the required precision, and treating all residual contributions. The recent exact zero certificates concern selected groups in a supplied chart. No bound currently takes those certificates to a decision for general circuits.

**A limitation of fixed-degree translations.** Extend the planted chain used in Rounds 38–39 to arbitrary length m. With outer bits a and inner bits u,v,w, use the cubic Boolean phase

```
F(a,u,v,w) = u + sum_{i=1}^m w_i (v_i + a_i v_{i-1}),   v_0 = u.
```

Fix a and translate the inner bits by deltas. To make the phase derivative the constant one, compare coefficients. The coefficient of v_m forces delta w_m=0. Working backwards forces every delta w_i=0. The coefficients of the w_i then force delta v_i=a_i delta v_{i-1}, and the remaining constant forces delta u=1. Conversely this assignment reverses every sign. The unique translation therefore has delta v_i equal to the product of a_1 through a_i. Uniqueness of the multilinear Boolean normal form gives degree m for the last component. No fixed degree suffices for this family in this chart. Nevertheless, all m components are obtained with m successive ANDs. This distinction matters for the proof goal: increasing degree alone establishes neither inefficient representation nor difficult simulation. This example settles a limitation of one proof approach; it gives no separation of complexity classes.

**Research focus.** Seek a structural statement connecting the circuit description to a deterministically discoverable compact computation of its acceptance decision, potentially via bounded-error treatment of the remainder. A proposed advance should identify the class of circuits it covers, its worst-case discovery and evaluation cost, and what still separates it from the general inclusion. Benchmarks can challenge a proposed lemma; benchmark speedups alone do not supply one. Standard definitions: [Watrous, Quantum Computational Complexity](https://cs.uwaterloo.ca/~watrous/Papers/QuantumComputationalComplexity.pdf).

## Files

- `bqp_experiment.py` (603 lines): initial classical decision experiments.
- `bqp_experiment_v2.py` (867): stabilizer quotient.
- `bqp_experiment_v3.py` (982): factorization hybrid.
- `bqp_experiment_v4.py` (1431): Boolean phase polynomial signed counts, rigorous interval counting, geometric overlap/witness certificates.
- `bqp_experiment_v5.py` (1497): latest standard-library implementation, affine-coordinate cancellation.
- `bqp_modular_experiment.py` (121): optional NumPy residue contraction and CRT promise-decision experiment, imports v5.
- `bqp_v*_test.log`, `bqp_modular_run.log`: recorded test/benchmark outputs.

Run from this folder:
```sh
python bqp_experiment_v5.py --test
python bqp_experiment_v5.py --demo
python -m pip install numpy
python bqp_modular_experiment.py
```

## Verified observations

1. For Boolean phase polynomial f, the signed gap is G(f) = sum_x (-1)^f(x). If f(x XOR v) = f(x) XOR 1 for every x, pairing x with x XOR v proves G(f)=0. More generally, if the directional derivative is affine, pair and solve the resulting linear constraint. For cubic polynomials, directions with affine derivative can be found by binary linear algebra on the cubic coefficients.
2. A synthetic 24-variable, 235-term cubic phase hides an anti-period. The older interval search was unresolved at 3000 search nodes, interval [-9784896, 9823168]. The coordinate method proved exact zero in one search node (plus linear algebra), avoiding direct enumeration of 16,777,216 assignments. This is a deliberately structured test, not generic evidence.
3. 600 direct exhaustive polynomial checks and 160 modular signed-count checks passed. v5 also passed 350 randomized circuit cross-checks and 30 certificate checks. These are correctness tests, not general complexity proofs.
4. Stress circuit: Random(2027), 12 initial H gates on qubits 0..11, random_circuit(16,270,rng), then CCX(3,10,16), measure qubit 16. Decision polynomial: 307 variables, 567 terms, 324 H gates in the expectation representation. Previous interval methods remained unresolved under their budgets; coordinate changes alone did not resolve it. Modular contraction at factor width 23, six ~31-bit primes (186 combined bits), excluded the negative-gap sign under the promise. Independent exact acceptance probability: 16607/65536 (25.34027%), below 1/3. Modular run ~4.8 s, peak factor size 8,388,608 entries; direct statevector ~3.2 s, peak 64,561 populated states. These are different resource units and timings are machine-dependent. No performance breakthrough on this circuit.
5. Naive lifting (adding redundant variables/constraints) did not resolve the stress case. Coordinate pairing is exact but does not guarantee a useful direction exists. Modular contraction is exponential in induced width and CRT does not remove that cost.

## Next research directions

- Seek nontrivial, efficiently constructible, answer-preserving lifts that create useful cancellation directions or enable smaller quotient representations; prove the identity and track normalization.
- Investigate nonlinear sign-reversing involutions and structured local constraints; test on adversarial and non-mirrored problems, not just manufactured symmetries.
- Quantify effective complexity by structural width, cancellation rank, fill-in, and required bit precision. Include cost of finding the transformation and memory, not only search nodes.
- Compare against strong baselines on random, structured, and deliberately hard circuit families; report failures and scaling alongside successes.
- Before claiming novelty, compare with existing literature on Boolean derivatives, tensor radicals, sum-over-paths, variable elimination, stabilizers, and algebraic lifting. A general proof would require a uniform deterministic polynomial-time algorithm over the entire BQP promise problem. Efficient decision need not compute all amplitudes or an exact probability.
- General transferable problem-solving principle: change representation to expose answer-preserving structure; do not confuse a larger but more structured problem with an automatically easier one.

Continue on this branch, keeping this side experiment separate from Quantum Reality's physical hypotheses and numbered research ledger.


## Round 6 — constructive rank lifts (2026-12-09)

Latest executable: `cancellation_geometry_v6.py` (294 additional lines; NumPy via modular module). Run `python cancellation_geometry_v6.py`. Full benchmark output is in `cancellation_geometry_v6.log`.

**Exact identity**: If f(x)=h(x)+g(x)q(x) over GF(2), lift to F(x,z,t)=h(x)+zq(x)+t(z+g(x)). Summing over t gives zero for z != g(x), and two for z=g(x); hence G(F)=2G(f). Repeated lifts have normalization 2^s. Parity lifts use g=a+b; product lifts use g=ab. A rank lift groups cubic terms with exactly one variable in a proposed cut; rows represent quadratic polynomials on its complement. Binary row reduction factors the cross-cut polynomial into linear forms times quadratic forms. Introduce parity coordinates for these linear forms, preserving the answer. Automatic grouping uses shared quadratic derivative support, with no supplied family labels.

**Structured result**: dense three-group cross-parity interaction plus independent local cubic rings. For k=24 per group, 72 initial variables / 13,896 terms, greedy min-fill width 53. Automatic rank lift discovers three rank-one cuts; adds six bits (78 total), reduces polynomial to 148 terms and min-fill width 6, exact normalized signed gap 539738904782176256 (independent ring parity transfer DP confirms). Measured lift+CRT solve time 0.139s. Previous v5 interval solver unresolved at 3,000 nodes (~3.181s); intermediate pairwise parity lifts 164 variables, 210 terms, width 8, ~1.660s. The original width-53 contraction was not executed; this is a heuristic ordering comparison, not an optimal treewidth lower bound. Structured family has easy specialized independent DP, not generic BQP-hard evidence. 100 randomized parity/product trials, 100 randomized rank-lift trials, two full dense checks and independent checks for larger instances passed.

**Negative result**: same 17-qubit stress polynomial: common parity factorization no useful lift; repeated-product lift increases width 23 to 24 (307 -> 341 variables). 62 candidate rank cuts (contiguous and random) gave no width improvement. Verified exact probability still 16607/65536. Do not equate lifting with universal tractability.

**Research next**: find low-rank cuts for less structured circuit polynomials, without relying on identical-row overlap. Explore nonlinear affine-parity factorization, adaptive lift selection by cost and signed normalization, and structural conditions on circuit-derived tensors. Test larger unstructured families. Every breakthrough earns another 500 lines, but a novel construction must be distinguished from existing techniques, and success on manufactured structure is not a proof of P=BQP.

**Literature leads** (not novelty claims):
- Matthew Amy, *Towards Large-scale Functional Verification of Universal Quantum Circuits* — https://www.mathstat.dal.ca/~mamy/Papers/pathsum.pdf (symbolic path-sums and rewrite rules).
- Bacon, van Dam, Russell, *Analyzing Algebraic Quantum Circuits Using Exponential Sums* — https://sites.cs.ucsb.edu/~vandam/LeastAction.pdf (circuit probabilities as polynomial exponential sums).


## Round 7 — bit count, matrix shape, and interaction-rank width (2026-12-09)

User hypothesis: a scaling rule might connect bit count to matrix shape/dimension or bit relationships. Latest executable: `cancellation_geometry_v7.py` (206 additional lines); run it alongside prior modules. Log: `cancellation_geometry_v7.log`.

**Bound and algorithm:** For cut A|B, split each cross ANF monomial uniquely into nonempty prefix monomial a and nonempty suffix monomial b. Define binary matrix M[a,b]=1 iff their union is a term. For a prefix assignment x, its residual shift on B is the row-vector of evaluations of A monomials multiplied by M. All such shifts lie in the GF(2) row space of M, and hence have at most 2^rank(M) distinct keys. A signed frontier DP tracks each nonconstant residual polynomial relative to untouched suffix phase, with integer weight; assignments inducing identical shifts are summed, and zero weights discarded. For fixed polynomial degree and a supplied order with r=max cut rank, time and memory are bounded by poly(n)·2^r (integer weights are O(n) bits). A polynomially constructible polynomial-size representation/order with r=O(log n) would suffice for polynomial exact signed counting on that family. It is neither a necessity nor established for arbitrary BQP. For quadratic phases this is the graph cut-rank construction, related to linear rank-width; the higher-degree matrix indexes monomials, not just variables. Rank can exceed the count of bits on either side. See https://mathworld.wolfram.com/Rank-Width.html and https://pmc.ncbi.nlm.nih.gov/articles/PMC6957011/ for the graph notion. No novelty claim.

**Verified results:** 300 randomized degree<=3 polynomials checked against exhaustive counting, per-cut frontier upper bound checked, and packed and set-based implementations agreed. On structured contiguous family n=12,24,36,48,72,96, ranks 4,6,6,6,6,6, peak nonzero residual states 4,22,23,27,27,27; independent ring DP verifies every answer. At n=96 the signed frontier plus rank profile took ~1.002s. Same family interleaved order ranks 6,14,18,22,30,38. Scrambled variable labels at n=24,48,72: rank 17->6,35->8,43->11 using automatic grouping and greedy rank-ordering, peak actual frontiers 34,128,608, exact answers verified. This is structured rather than generic evidence.

**Adversarial controls:** Sparse random cubic polynomials (one sample per size) n=12,18,24,36,48,72, natural max rank 11,18,23,34,44,68. Frontier cap reached for n>=24; no general low-rank law. Quantum-circuit natural chronology often much better than min-fill ordering for this metric. For established 17-qubit benchmark 307 path variables, natural cut rank 20 versus min-fill rank 158. Packed frontier reached 126,876 nonzero keys after 161 of 307 cuts, exceeded cap 120,000, not solved; earlier modular computation remains exact. Packed frontier solved 15-qubit control (243 path variables, peak 32,062, independent reference agreed). These are path variables, not physical qubit counts. Packed implementation preprocesses submonomials, exponential in degree if unrestricted; here fixed degree at most 3.

**Next:** Seek rank-lowering transformations for high-rank cases using answer-preserving lifts, non-chronological layouts, and hierarchical separations. Establish whether low rank is constructible for meaningful quantum circuit families beyond known easy classes. Measure actual nonzero frontier, ordering overhead, and all normalization costs. Rank bound is sufficient, not necessary, and does not imply P=BQP.


## Round 8 — constructive rank reduction on the hard circuit (2026-12-09)

Latest code: `cancellation_geometry_v8.py` (173 lines). Run normally for exact CRT controls and randomized tests, or with `--frontier` for the packed-frontier experiment. Logs: `cancellation_geometry_v8_final.log` and `cancellation_geometry_v8_frontier.log`.

**Approach:** Exact non-branching pivot identity f=u(v+g(x))+h(v,x) implies G(f)=2G(h(g(x),x)); summing u cancels inconsistent v. The identity was already used in v5; this round uses it as a representation-shaping preprocessor instead of just a recursive solver. Locally update ANF terms by symmetric difference; reject substitutions creating degree >3. Explore size-based and rank-targeted pivot choices; periodically evaluate full chronological cut-rank and min-fill contraction widths, retain best intermediate (not necessarily final) representation. 175 randomized cubic checks against brute-force exact gap passed.

**Hard benchmark:** Established 17-qubit 307-path-variable, 567-term polynomial. Baseline min-fill width 23, chronological rank 20. Size-based intermediate after 75 pivots has 156 variables, 327 terms, width 19, chronological rank 18; restored exact probability 16607/65536 via CRT. Rank-targeted intermediate after 50 pivots has 206 variables, 390 terms, width 21, rank 17, normalization 2^51 (includes one free bit). Exact CRT result agrees with reference. Rank-targeted and size-based intermediates optimize different objectives. Baseline largest factor estimate 2^23 -> 2^19 (16x fewer entries, not actual total memory). Preprocessing+width scanning (~8–10s) plus CRT solve (~0.95–1.25s) was not faster overall than prior statevector or modular runs.

**Frontier result:** R7 previously failed at cap 120,000 (126,876 nonzero keys observed at 161/307 cuts). Rank-targeted intermediate at rank 17/206 variables now completes under same cap, peak 65,536, exact restored probability independently verified 16607/65536. Preprocess+rank scan 4.804s, solve 8.854s. This shows a smaller exact representation of this previously budget-blocked computation, not a global asymptotic speedup. No P=BQP claim.

**Next:** Avoid paying too much to find the transformations; compare on an independently generated circuit family of increasing size. Explore exact rank shaping with mixed coordinate transforms or auxiliary variable lifts. A full sign matrix rank across a fixed cut cannot be reduced by invertible row/column basis changes alone; goal is scalar-preserving global restructuring, not an impossible reduction in rank of the same full map.

### Round 9: rotated constraints, reversible nonlinear shears, and auxiliary lifts

New file `cancellation_geometry_v9.py` (326 lines; run normally for exact tests and planted families; `--bench` for fixed-seed circuit comparisons). For a cubic phase f=x*g+h, g quadratic, find directions w in the radical of its bilinear form with g(w)+g(0)=1. Then g(z+w)=g(z)+1 for every z, so choosing a coordinate y along w makes g=y+g0. Sum over x and substitute y=g0, yielding an exact factor of 2 even when no ordinary axis pivot existed. Restrict candidate rotations and degree growth; optionally lift extra degree with product auxiliaries. Also test bijective triangular shears x <- x XOR g, with g independent of x. Faster axis selection uses local term deltas. No claim that these identities are new to mathematics or solve general BQP.

Validation: 210 randomized shear checks, 906 rotated-pivot checks, 176 degree-reducing lift checks, and 840 full pipeline checks (four modes, 210 phases each), all against brute force. Structured triangle-constraint chain (no initial axis pivots) at 256 variables/688 terms collapses to 64 variables/62 terms, chronological interaction rank 6 -> 2, independently verified by parity transfer DP. Randomly permuted bit labels: 32 -> 8 variables (rank 18 -> 3); 64 -> 16 (39 -> 10); 96 -> 24 (64 -> 9); 160 -> 40 (85 -> 22). Last case exceeded natural-order frontier cap 30,000; greedy reorder reduced rank to 9, peak 384 and exact oracle agreement. No universal rank bound implied. An explicit expand/rotate/shear/collapse gadget has variables 10 -> 12 -> 10, terms 6 -> 5, min-fill width 4 -> 3, rank unchanged at 3, verified gap 400.

Circuit benchmark: nine independent seeded circuits at 9,13,17 qubits plus prior 17-qubit stress. Rank-selected intermediate representations verified in nine of ten cases for all four modes; one input selected width 24 above cap 23 even though original width was 22 (selection flaw, not intrinsically unsolved). No rotated/shear/lift mode improved the minimum sampled chronological rank over faster axis-only baseline; transformed modes took longer and sometimes worsened rank. Axis-only selected width 25 -> 21 and 25 -> 22 on two independent 17-qubit circuits, while previous stress width 23 -> 20 with 0.508s preprocessing (including rank scan) + 0.731s CRT solve on this run. Timing comparisons across runs are hardware/load dependent. The added methods demonstrate exact hidden cancellation on structured examples, not an advantage on arbitrary circuits.

Next: search for direction sets that jointly reduce cut rank, not just local term count; score both contraction width and interaction rank and use width-aware fallback. Test random unplanted Boolean phases and deeper circuits, with identical budgets and independently verified probabilities.

Follow-up fallback: the seed-913 17-qubit circuit whose rank-selected representation exceeded width cap was solved exactly using its original width-22 representation. Probability 133561/524288, independently verified, CRT 6.524s. Thus all ten input circuits have exact checked answers, though one required fallback.

### Round 10: collective cancellation in the quadratic feature space

New `cancellation_geometry_v10.py` (369 lines). For an independent set X of k multiplier bits (no monomial touches two of X), write f=h(Y)+sum_i x_i g_i(Y), each g_i quadratic. With m=|Y|, the virtual quadratic feature block Q has choose(m,2) possible pair columns (store only occupied slots), plus linear and constant columns in the full constraint matrix. Rank(Q)=r gives exactly k-r independent combinations of multiplier directions with no quadratic part. Row reduction is an invertible multiplier-coordinate change; solve the affine equations by back substitution, sum redundant multipliers, and detect inconsistent constants. Separately, stack the bilinear matrices of all g_i: the common radical W gives g(y+w)=g(y)+L(w), and rank(L restricted to W) independent simultaneous response-coordinate pivots. Select systematic basis directions, rotate together and eliminate. Exact scale tracked, high-degree growth bounded or lifted. These are GF(2) linear algebra identities, not a general complexity-class proof.

Physical expansion alternative: for each of p occupied quadratic pair slots introduce z,t, adding t(z+ab) and replacing ab by z in selected constraints. G(expanded)=2^p G(original), all selected rows become affine. Up to 2*choose(m,2) additional bits; arbitrary unused slots unnecessary. The product constraints remain nonlinear, so linearizing one block alone is not a polynomial-time solution.

Validation: 320 randomized row tests, 320 column tests, 320 pipeline tests, 160 explicit expansion cases (both expansion and collective contraction assertions) against brute-force gap. Shared-quadratic structured family: k=m, m divisible by 4; every row shares a nonsingular quadratic Q, g_i=Q+y_i; differences force every y_i equal and then zero. Independent oracle G=2^m. Scramble coordinates, automatically select independent sets. At m=128 (256 bits, 8,448 terms), possible pair slots 8,128, occupied slots 64, rank(Q)=1, 127 independent affine combinations. Automatic two batches (row and column) reduce to 0 bits/0 terms, interaction rank 111 -> 0, peak frontier 1, exact match. At 8,16,32,64,128 bits ranks 5,8,16,30,53 -> 0. R9 can also solve the smaller family using other local rotations; collective result is a batch mechanism, not evidence that R9 cannot solve it. Scrambled triangle family from R9 at 256 bits ->64 bits with 4 batches, greedy reordered rank 13, frontier peak 6,144, verified oracle. Explicit expansion on shared quadratic m=32: 64 ->96 ->32 bits, 576 ->45 terms, final rank 3, exact verified.

Controls: twelve unplanted random sparse cubic phases (12,24,48,96 bits; 3n cubic terms; 3 seeds) showed full quadratic row rank in the selected independent set and no useful accepted collective move. Chronological rank remained 11–90; small cases brute or CRT cross-checked; larger cases capped. Actual occupied-pair expansion on four of these: bits 12 ->36 ->32, 24 ->88 ->78, 48 ->172 ->152, 96 ->322 ->284; chronological ranks 11 ->15, 23 ->37, 45 ->68, 87 ->127. Min-fill widths 10 ->10,16 ->16,30 ->31,59 ->58. First two exact CRT cross-checks; larger two not solved under width cap. Expansion alone did not create useful universal low rank.

Ten circuit cases, same independent seeds/family as R9, width-first intermediate selection (includes original). Axis-only exact on all ten; collective+axis verified nine, one width cap 24 vs axis width 21. Collective path selected same width on four cases, higher width on six; no width improvement over axis. Preprocessing often faster because batching, but larger factors frequently negate this. Old stress: axis width19, rank19, selected146 bits; collective+axis width21, rank22, selected126 bits. Thus fewer bits is not necessarily easier. No general logarithmic rank law established. Next experiment: rank-aware localized batching (score fill and cut rank before committing, rather than monomial count plus bit count); also examine circuit-specific constraint dependencies that survive feature expansion. Logs and commands: normal invocation, --bench, --controls.

### Round 11: symmetric rank bridges and width-aware local cancellation

New `cancellation_geometry_v11.py` (358 lines). Factor the full cross-cut ANF coefficient matrix over GF(2), including terms with two variables on either side, into r outer products A_i(L) B_i(R). For each product, replace A_i B_i by s_i*t_i + s_i*A_i + t_i*B_i. Summing both auxiliary bits yields 2*(-1)^(A_i B_i); hence G(expanded)=2^r G(original), N'=N+2r, preserving degree <=3 for cubic input. This generalizes the one-sided rank lift of R6 and uses the same underlying multiplier identity, not a claim of novel mathematics. Full-cut bridges are proposed at chronological bottlenecks, interval/cluster cuts and repeat-support groups. Select only if min-fill width or sum of estimated factor entries decreases. Bitset min-fill reproduces R6's exact heuristic order. Local batch selector considers ordinary pivots and collective rows/columns in bounded overlapping windows; shortlist by sampled cross-cut rank and then choose by (width, work proxy). Retain best intermediate and allow at most two consecutive nonimprovements. Selective expansion also tries individual repeated products and partial rank-one blocks even if term count increases.

Validation: 210 rank factorizations against reconstruction and independent rank, 210 bitset order comparisons, 150 bridge gap checks, 210 local search gap checks, 150 selective expansion gap checks, total 930 assertions/check groups. Structured dense family 12,24,48,72,96 bits ->20,40,64,88,112 bits; width 12,21,37,53,69 ->8,7,7,7,7; exact ring-oracle verification all five. At 96 bits 32,864 ->206 terms. Scrambled 24,48,72 bits ->28,52,76 bits; width 21,37,53 ->7 each; terms 536,4144,13896 ->50,98,146; two rank-one bridges inferred automatically; exact ring-oracle verification. R6 already achieved width6 on this family, so not a new best on structured examples.

Eight circuit cases (13 and 17 qubits; seeds 913/914, 912/913/914/2027/1111/1112), baseline ordinary axis preprocessing with width/work-selected checkpoint; local-axis, local-mixed, full bridges compared. All 32 selected probabilities independently verified against reference. Full bridges chose no changes on these circuits. Local mixed reduced width on two cases (21->20 seed912, 22->20 seed1112) versus baseline; local-axis matched or surpassed width gains. Seed1112 local-mixed at width20 improved work proxy 13,508,222 ->6,743,518 vs local-axis 9,214,206; prep overhead exceeds contraction time saved. No universal logarithmic width law.

Selective expansions on six 17-qubit cases: from axis-selected checkpoint, accepted additions on 5/6, reduced width on 2/6: seed912 148->152 bits, width21->19 (product lift then partial rank-one bridge, work 13,642,366->10,054,846); seed1112 102->108 bits, width22->21 via three product lifts. Remaining accepted moves left width unchanged but reduced work proxy. Old stress seed2027 no accepted expansion. All six exact probabilities verified. These demonstrate that careful expansion can reduce contraction width on nonplanted circuit instances, unlike indiscriminate expansion in R10. Search cost is not yet a net speedup; the proxies are estimates, not actual total memory/runtime. Logs: normal run, --bench, --additional.

Next: derive cheap local changes in separator geometry to predict which expansions help without running full min-fill for each. Investigate hierarchical separator structure and mixed bridge+collapse schedules under fixed time and memory budgets.


## Round 12 — Hierarchical signed interfaces (377 lines)

For a region S of a cubic Boolean phase polynomial, split its cross terms into
inside monomials and outside monomials. The GF(2) coefficient matrix M_S
maps inside monomial values to residual outside-phase coefficients. Projecting
onto echelon pivot columns is injective on its row space. Group assignments by
that signature, summing their signed internal contributions, retaining one
representative per nonzero group. Equal signatures imply equal residual phases
for every outside assignment. Two disjoint children can be combined exactly by
evaluating their mutual terms on the representatives, multiplying signed
weights, computing the parent signature and summing. The root has empty
signature. Constant phase is applied at the root.

A supplied binary tree with all cross-cut ranks O(log n) permits polynomial
time for explicit polynomial input: each node has at most
2^min(rank,region size) keys, each join enumerates the product of the
child key counts. This is a sufficient condition, not a universal bound or
a solution of P=BQP. Tree finding, preprocessing and integer arithmetic are
part of total cost. Metrics count completed nonzero table keys, completed
tables held live, and state-pair operations, not total memory or all transient
keys. Explicit caps stop contraction without returning an incorrect result.

- 945 exact comparisons with brute force (315 random small phases, 3 tree layouts), and 945 cross-rank checks passed.
- New structured family: at each internal binary-tree node p, add x_p times the parity of its left subtree times the parity of its right subtree. Flatten to cubic ANF, scramble labels, then infer a tree from complete bipartite derivatives and verify no leftover cross terms. This recognizer is family-specific, not given the planted tree. Independent parity recursion verifies results, with brute force for 7 and 15 bits.
- At 7, 15, 31, 63, 127, 255 bits, inferred hierarchical rank is always 2, peak completed table is 3, pairs are 28, 68, 148, 308, 628, 1268 (observed 5n-7). At 255 bits the ANF has 30,847 terms and peak completed live keys is 19. Same inferred leaf order as a flat chain gives rank 13, peak 248 keys, 32,592 pairs, still correct. Scrambled-index chain hits caps at 31 and 63 bits. Hierarchical benefit is not solely due to ordering.
- Dense scrambled family: at 96 bits greedy tree completes with peak 512 vs chain 1920, but uses 546,592 pairs vs 82,442; both exact. At 144 bits both balanced and greedy hit pair caps. No universal improvement.
- Five nonplanted circuit checkpoints: balanced/greedy finish only the smallest (9 qubits, 44 path bits). Chain finishes 3 of 5; 17-qubit examples hit caps. Previous methods remain useful. Sparse random controls finish at 12 and 18 bits for all modes, at 24 only chain, at 36 and 48 none under stated caps. These are resource-limited tests, not lower bounds.
- Next: jointly optimize separator rank and child pair cost, using exact affine/auxiliary rewrites from earlier rounds to manufacture low-rank hierarchical interfaces; test on unplanted circuits against prior frontier and modular methods.

Run:
```bash
python cancellation_geometry_v12.py
python cancellation_geometry_v12.py --hierarchy
python cancellation_geometry_v12.py --circuits
python cancellation_geometry_v12.py --controls
```


## Round 13 — Selective rank surgery (387 lines)

For a fixed leaf ordering, an interval dynamic program minimizes the sum of
rank-based pair bounds over all binary interval trees. With e(S)=min(|S|,
rank(M_S)), J(i,j)=min_k [J(i,k)+J(k,j)+2^(e(i,k)+e(k,j))].
The DP takes O(n^3) split evaluations and O(n^2) cut-rank computations;
these are polynomial for explicit cubic ANF. It optimizes the upper bound,
not actual pair count or elapsed time; it does not optimize all leaf orders.

An invertible linear basis change confined to one side of a cut leaves the
cross coefficient rank invariant: substitution induces invertible linear
maps on the nonconstant monomial bases (degree <= 2 for cross terms).
Therefore target cross-cut rotations, while same-side rotations may help
other cuts. Verified 700 randomized invariance checks.

Propose local surgery at expensive joins: exact axis cancellation,
quadratic product lifts, all-one rectangular partial bridges, XOR
rotations guided by shared derivatives, and optional coordinate copies.
For a copy, move selected occurrences of x to z and add t(x+z);
summing t enforces z=x and G(lift)=2G(original). Place auxiliary coordinates
near their participating variables. Rank-leverage mode tests cross-cut
shears directly at hot boundaries. Screen by a hotspot proxy, compare a
bounded shortlist using full interval DP, accept only strict improvements
in the theoretical pair bound. The proxy is not a rigorous bound on the
new tree. The random-cut control has same budget rules but may generate
different numbers of eligible moves.

- 2,024 original exact checks, enlarged suite with copy candidates 2,557
  exact small-instance checks (DP vs brute force and each candidate's
  scaling identity); 700 within-side rank checks.
- Scrambled dense 72 bits: chain 16,320 pairs, greedy 655,056, DP 5,324,
  targeted rotation 5,146; DP/search overhead substantial (65 seconds
  search in this run).
- 9-qubit 44-path-bit checkpoint: DP 15,224 pairs, targeted 11,400,
  peak 836 -> 256. Random-cut strategy no improvement.
- Strongest result, 13-qubit seed 914 (76 path bits, not planted):
  DP 513,584 pairs / peak 32,768 / bound 1,130,960.
  Targeted copy, rotation, copy grows 76 -> 78 -> 78 -> 80 bits,
  with bounds 532,944 -> 418,256 -> 356,820. Exact restored answer
  verified against independent circuit reference; 143,602 pairs,
  peak 3,212, rank 16 -> 13. Random-cut control 222,494 pairs,
  peak 8,192 and 74 bits. Contraction times .812 -> .160 seconds;
  search prep 2.158 seconds, so no end-to-end speedup here.
- 17-qubit 102 and 146 path-bit checkpoints still hit resource caps
  for both targeted/random. At 102 bits random achieves better bound.
- Fixed suite of 12 independently brute-verified 14-bit random phases:
  each strategy improves 4/12, both aggregate 15,204 pairs vs original
  15,782. No evidence of universal superiority. 30-bit random sparse
  control capped. All tests bounded; no P=BQP claim.

Run:
```bash
python cancellation_geometry_v13.py
python cancellation_geometry_v13.py --circuits
python cancellation_geometry_v13.py --copies
python cancellation_geometry_v13.py --rankrot
```

Next: exact rank-aware placement of selective copies; amortize search by
recomputing only affected interval ranks, and test a combined
rank/actual-state-width objective on held-out circuit seeds.


## Round 14 — Local rank certificates and inherited trees (261 lines)

Rather than optimizing an entire interval hierarchy for every proposed move,
inherit the old tree, prune eliminated coordinates, and graft new leaves
near their participating terms. For a new cut S and an old cut C whose
surviving old coordinates agree, unchanged monomials have identical
crossing status and inside/outside split. If no removed term crosses C
and no added term crosses S, the rank is exactly unchanged. Otherwise
update the old crossing-term set and recalculate rank on that set.
Memoize repeated queries for candidate placements. This is exact reuse,
not an approximation to rank.

Calculate the certified rank-based work bound for each inherited candidate
tree and accept a strictly improving move; optionally run full interval
DP only on the winner. Region-copy proposals additionally choose x outside
a hot subtree S, move occurrences x*g(S) wholly into S via an equality
gadget, and graft z,t at S or place t beside x. This is a heuristic
proposal mechanism; no claim that the problem determines its optimal
rewrites. No phase evaluations are used during proposal scoring.
Local-only mode performs initial ordered DP but no subsequent global DP.

- 3,244 candidate correctness checks; test independently recomputed every
  cached/updated rank, checked predicted tree cost, exact gap scale and
  measured pairs <= bound. 32,820 updated, 16,557 reused, 5,821 fresh,
  55,198 memo rank queries in test suite.
- Circuit checkpoint seed 914 (76 path bits): prior search 2.055 s +
  contraction .158 s; inherited .598 + .158, same 80-bit result,
  143,602 pairs and peak 3,212. Local-only .302 + .153, 80 bits,
  146,942 pairs, peak 3,212. Original base tree .133 prep + .825 solve,
  513,584 pairs. These are single-run times, exclude common circuit
  conversion/checkpoint selection and independent reference computation.
  Local-only accepted copy, rotation, product (not exactly R13 sequence),
  examined 201 candidate trees, reused 14,962 cut ranks, updated 5,213,
  fresh 225, memo 11,051; no winner DP.
- Held-out seeds 1401, 1402, 1403, 1404 fixed before runs. Seed 1404,
  196 path bits: base and prior search and inherited+reoptimized trees all
  hit 2.5m pair cap. Local-only copy, axis, axis: 196 -> 198 -> 196 -> 194
  bits, 2,265,182 pairs, exact independently verified answer, peak 14,942,
  search 1.846 s + solve 2.728 s. Its bound 7,682,144 is higher than
  inherited+reoptimized bound 7,125,084, yet actual contraction completes.
  This is evidence that the rank bound need not predict actual work.
- Seed 1401 inherited bound drops 15,788 -> 14,252, but actual pairs
  increase 8,356 -> 9,184; seed 1402 improves 3,094 -> 1,832 pairs;
  seed 1403 improves 463,970 -> 401,568 (local-only worsens to 526,330).
  The two original 17-qubit cases remain capped. No universal speedup.
- 12 new 14-bit random sparse controls independently brute verified:
  7 improve pair counts, aggregate 16,608 -> 15,616. No region-copy
  proposals were selected in these controls or the circuit benchmark;
  the gain came from local scoring of earlier move types.
- Next direction: replace loose algebraic-rank bounds with sharper
  reachable signature counts (e.g. condition on a small vertex cover
  of quadratic inside features, then analyze affine images), and test
  whether these predict actual cancellation better. Also optimize local
  placement without requiring a full initial ordered DP.

Run:
```bash
python cancellation_geometry_v14.py
python cancellation_geometry_v14.py --bench
python cancellation_geometry_v14.py --local-only
python cancellation_geometry_v14.py --controls
```


## Round 15 — Reachable interface geometry (315 lines)

For a cut S, the boundary signature map q_S sends Boolean assignments of
inside variables to the residual cross-phase coefficients on outside
monomials. For a cubic ANF, q_S is a vector-valued degree <=2 Boolean
polynomial. Its image is a subset of the GF(2) row span of the cross
coefficient matrix. Number of nonzero signed interface entries <=
|image(q_S)| <= 2^min(rank,|S|). The signed weights can cancel further;
this round bounds unsigned reachability, not signed cancellation.

Algorithm: quotient out the exact span of all purely linear coordinates.
The remaining quadratic interaction graph decomposes into independent
variable components, whose images sum in the quotient. Bound the image
size by product of component cardinality bounds and linear-space size,
capped by the original rank and variable bound. For small components
(up to 7 bits), count their image exactly. For a larger component, choose
a greedy vertex cover C of its quadratic edges (at most 4 bits); condition
on C=c to obtain affine maps with image sizes 2^rank(A_c). Sum those sizes
as a union upper bound (overlap may make it loose). If cover exceeds
budget, use rank bound. Fixed caps make this a polynomial-time upper
bound in explicit input size, not a polynomial-time gap algorithm.

Use R14 inherited trees and exact reuse of unchanged cross-term sets
to minimize the product-of-image-bounds join objective. Also implemented
interval DP minimizing that objective for a fixed bit order.
- 2,400 image-bound comparisons to brute force (800 cuts, 3 enum caps):
  303 strict improvements over rank, 2,223 exact image counts.
  781 independent rewrite/tree checks with exact gap and bound.
- Structured demonstration: q=(ab,ac,bc) has rank 3 but exactly 5
  reachable vectors, rather than 8. Independent copies give 5^k vs
  8^k (exact because output subspaces disjoint). At k=32 (96 inside bits)
  rank bound overestimates reach by 3,402,824-fold. This is a deliberately
  structured interface, not a claim of solving a 192-bit hard circuit.
- Seed 914, 76 path bits: rank-local 146,942 pairs, reach-local 93,948,
  baseline 513,584. Reach-local peak 2,232 vs baseline 32,768. The
  reach-optimized initial tree alone takes 146,960 pairs, prep .205 s,
  solve .175 s; reach-local on rank tree prep .451 s plus .107 s solve.
  Both exact; times single-run and exclude common circuit conversion.
- Across eight cases completed by both local strategies, reachable guidance
  improves four, worsens three, ties one compared to rank guidance.
  Seed 1403 526,330 -> 391,616; 1401 9,620 -> 6,792; 1502
  288,324 -> 264,222. Seed 1501 998 -> 1,250. Two 17-qubit
  cases still capped in all modes. Held-out 196-bit case completed with
  both local strategies (rank 2,265,182 vs reach 2,404,366 pairs).
  Reach-tree + local gives 2,450,484 pairs; base and reach-tree alone cap.
- 12 random 14-bit controls: both improve five; aggregate baseline 16,036,
  rank 15,422, reachable 15,350 pairs. No general advantage established.

Scientific positioning: preliminary reproducible computational research.
Related work includes Montanaro, Quantum circuits and low-degree
polynomials over F2 (2017), https://arxiv.org/abs/1607.08473;
Markov and Shi, Simulating quantum computation by contracting tensor
networks (2008), https://arxiv.org/abs/quant-ph/0511069;
Gray and Kourtis, Hyper-optimized tensor network contraction (2021),
https://doi.org/10.22331/q-2021-03-15-410; and Polynomial-Time Classical
Simulation of Hidden Shift Circuits via Confluent Rewriting of Symbolic
Sums (2025), https://doi.org/10.22331/q-2025-12-02-1926.
Novelty of our specific combination needs a more systematic comparison.
Exact gap computation for arbitrary cubic polynomials is #P-hard
(Montanaro Proposition 6). It is stronger than the bounded-error
decision target of P=BQP. Future work should investigate signed interface
cancellation and certified approximation to circuit decision probabilities,
plus external baselines, held-out scaling, and memory/time benchmarks.

Run:
```bash
python cancellation_geometry_v15.py
python cancellation_geometry_v15.py --bench
python cancellation_geometry_v15.py --controls
python cancellation_geometry_v15.py --tree
```


## R16 — Certified approximation and learned coordinate selection

- `cancellation_geometry_v16.py` (373 lines): capped signed interfaces with propagated L1 error; exact quadratic autocorrelations for rigorous residual cubic-gap bounds; best-first interval refinement; ridge-regression branch selection with exact certificates; adaptive orthogonal witness selection extending R5.
- Run `python cancellation_geometry_v16.py test bench learn witness`. Logs saved alongside code. All 1,890 validation checks passed.
- For subgroup H of translations, the projection inequality is |G(f)|² ≤ 2^n/|H| times the sum over a in H of G(D_a f). Cubic derivatives are quadratic; fixed subgroup rank bounds cost polynomially per residual. This is a bound, not a polynomial-time solver. Full subgroup recovers the exact squared gap at exponential cost.
- Capped-table pruning often saved work but had vacuous normalized error: none of the runs with actual discarded keys certified a decision. No unverified approximation is reported as an answer.
- Selective branch refinement did certify a 150-path-variable circuit (seed 1612, p=0.12109375) after 26 branches, leaving 8 unresolved; p interval [0, 0.4442138671875]. Complemented output certified YES as well. The simple degree bound also succeeded at 26 branches but gave a wider interval [0,0.484375]. With 64-branch budget, seed 914 (78 path variables) certified NO in 44 refinements vs 50 using degree-only bounds; other harder cases remained unresolved. These are finite examples, not scaling evidence.
- Learned linear selector trained on 1,667 synthetic candidate actions. Held-out teacher-score comparisons: better 22, tied 44, worse 33; transfer to large circuits was poor, with zero certified decisions on 5 compared cases vs 2 for incidence-guided correlation bounds. Math certificates are independent of learned selection.
- Adaptive orthogonal witness proposals use unsigned path samples only for ordering, with exact amplitude-square evidence; no mixing basis masses. One of four random circuit cases certified a decision ([0.125,0.375] after 8 attempts); R5 interval [0.0234375,0.6953125] did not. Different stopping thresholds, so not a matched runtime comparison. Planted commuting-suffix controls at 12,20,40 nonoutput wires certified p=1, not general evidence.
- Next: learn **normalized global certificate improvement** on actual circuit residuals rather than local synthetic geometry; select rotations/branch patterns with validation on held-out circuits. Compare against existing heuristics and measure end-to-end time including search and training.


## R17 — Reverse-engineering polynomial scaling with hidden quadratic subspaces

- `cancellation_geometry_v17.py` (290 lines); run `python cancellation_geometry_v17.py test bench circuits`. Logs saved with code.
- For the alternating third-derivative tensor T of a cubic Boolean ANF, a subspace W of dimension n-k has quadratic restrictions on every affine coset iff T|W^3=0. Evaluate each of 2^k cosets via exact quadratic Gauss sums using bit-packed binary matrix elimination.
- For a in W, the matrix T(a,.,.) has rank at most 2k because it vanishes on W × W. Under the additional separation promise (rank ≤2k iff a∈W), deterministic discovery takes O(n 2^(k+1)) rank queries: choose a (k+1)-dimensional subspace disjoint from the span already found, enumerate its nonzero directions, and add a low-rank direction, which must exist by dimension. Independently verify T|W^3=0; never assume separation on an arbitrary input. All bit operations and ANF processing per query/coset are polynomial. Thus exact solution for the promised family costs 2^k poly(n); k=O(log n) is polynomial.
- Validation: 225 quadratic gap comparisons, 84 planted coset sums checked against brute force, 84 checks of no false obstruction, 35 successful recovery and 49 safe rejection on small planted cases where rank separation may fail. No general novelty claim; alternating tensor isotropy and rank-based analysis are established subjects.
- Dense planted scaling at (n,k)=(12,2),(16,2),(24,3),(32,3),(48,4),(64,4),(96,5): all recovered, exact gaps checked against generator's known subspace. At 96 variables/73,786 terms: 5,709 rank queries, 32 quadratic cosets, recovery 0.352 s and solve 1.93 s (single run). Greedy coordinate-only cubic cover required 91 variables; not an optimal cover claim. Synthetic dense controls rejected at all five sizes.
- New obstruction certificate: a (k+1)-dimensional subspace U where every nonzero a has rank(T(a,.,.)) > 2k proves that no codimension ≤k quadratic subspace exists. Otherwise W∩U would contain a nonzero vector with rank ≤2k. Search uses bounded randomized proposals, but the recorded basis is verified deterministically over every nonzero combination. This establishes a structural limitation independent of the recovery heuristic.
- All 6 prior circuit residuals failed global recovery; obstruction proves minimum codimension exceeds 8,9,9,10,10 for seeds 912,914,1112,2027,1404 respectively. Seed 1402 failed recovery but no obstruction was found. Certificates recorded in circuits log. These are finite, representation-specific exclusions, not asymptotic complexity lower bounds; auxiliary/nonlinear transformations and local block structure remain possible.
- Next: find **local** quadratic subspaces or manufacture them by exact rewrites, then compose them into polynomial-size signed interfaces. For approximation, target polynomial-cost transformations with provable multiplicative reduction of normalized certificate uncertainty. Small learned policy models feasible here; mathematical verification and held-out benchmarks remain mandatory.


## R18 — Local quadratic Fourier interfaces and certified refinement

- `cancellation_geometry_v18.py` (392 lines); run `python cancellation_geometry_v18.py test bench refine`. Logs alongside source. 1,812 validation checks (612 Fourier interfaces, 210 formal merges, 630 hybrid intervals, 360 refined intervals).
- For a region S, projected boundary signature q(x)∈GF(2)^r has coordinate degree ≤2. Signed weight w(s)=sum over x:q(x)=s of (-1)^f_S(x). Walsh transform W(t)=G(f_S+t·q). As every t·q is quadratic, all frequencies share the same cubic tensor. Once a codimension-k isotropic subspace is discovered and verified, all interfaces can be evaluated in 2^(r+k) polynomial-time quadratic sums and inverted by exact Walsh transform.
- Formal representatives: solve the linear projected signature map on monomial features, not actual assignments. Each cross-output bilinear form and unilateral coefficient factors through the corresponding child signature (its coefficient is included in the full external phase polynomial); arbitrary linear preimages are safe. Exact merge tests checked against brute force. Hybrid falls back to R12 for other nodes and retains R16 L1 truncation bounds.
- Connected planted blocks inferred from cubic support alone; boundary parity couplings quadratic. Cases N=48,64,80,96,192,256 all finish; R12 capped on 80,96,192,256. At N=256, eight 32-variable blocks each use 8 quadratic sums, 11 cross-table pairs, peak 4 retained interface keys, 0.947s single-run evaluation (some extra discovery work; no end-to-end polynomial claim). Many planted gaps are zero; N=96 nonzero. Small blocks compared to independent brute per-region evaluation. Tree preparation not included in timing.
- On five existing circuit checkpoints (after R15 rewrites), local whole-region shortcuts rare: 26-variable seed1402 exact via 64 quadratic sums but slower than baseline, seed1404 192-variable case saves 584 pairs yet slower due virtual merge overhead, others unchanged or capped. 128-key truncation still uncertified on hard cases. This is not a general speedup.
- R16 branch refinement extended with exact low-codimension leaf resolution (n≤40, cap k=3 or 5). Seed914 78 variables: 44 refinements baseline interval [0.0628662,0.4957275], vs 25 with k=3 tighter interval [0.14453125,0.3212890625], vs 14 with k=5 exact p=0.232421875. Seed1612 150 variables: 26 baseline (eight unresolved), vs 16 at k=3 or 11 at k=5 exact p=0.12109375. Extra Gauss work means slightly slower single-run timings for these two despite fewer branches. Three of five cases remain uncertified at 64 refinements. Initial sign handling bug for constant phase in branch-local sums corrected and all tests/benchmarks rerun.
- Track log2 of normalized raw signed-gap interval width after each batch of up to 8 branches. Some trajectories halve every macro (seed914 k=3 and k=5, seed1612 k=3 and k=5), but other cases stall; no uniform multiplicative reduction theorem. The target remains 2^(r+k) poly(n) for local regions with logarithmic combined rank and codimension, and polynomially many regions/merge work; or certified polynomial-cost global uncertainty-halving macros.
- Next: manufacture boundaries via selective copy constraints and rotations, choose local cuts by joint r+k work estimate rather than rank alone; compare against baseline including all overhead. To improve approximation, choose actions by actual normalized certificate-width decrease per work rather than local rank only. ML can rank candidates, never replace the certificate.

### Round 19 — collective pattern reuse and manufactured boundaries
- `cancellation_geometry_v19.py` (356 lines): exact GF(2) cut rank factorization; replace crossing cubic sum q(A)l(B) by t(u+q(A))+u l(B), introducing one auxiliary pair per independent factor with signed-gap scale 2 per pair. Infer groups from cubic pair co-occurrences; use bounded lifting. Exact local normalization absorbs suitable auxiliary constraints via summation over t and substitution u=g, carrying factor 2, only if polynomial degree bounds survive.
- Canonical key uses permutation/color refinement, deterministic RREF boundary basis, and phase polynomial reduced modulo its boundary span. Restore boundary signature, phase sign, and constraint normalization factor exactly. Not complete under arbitrary permutations or GL variable changes, but exact matches are sound. 105 lifting checks, 450 canonical-table checks, 150 cached-contraction checks, 30 transformed basis/phase/permutation checks (28 of 30 verified cache hits).
- Initial benchmark (`cancellation_geometry_v19_bench.log`) showed lifting caused caps on several planted cases; after exact absorption (`cancellation_geometry_v19_bench_fixed.log`), all five planted group cases completed, with identical divided-back gap to original. Largest: 256 -> 270 variables, 105 crossing cubic terms -> seven independent lifted constraints. Original group baseline also succeeds and is faster at largest size (11.893s vs 23.284s + 1.084s prep). No general speedup.
- Separate intentionally repeated block family (initial benchmark): 128, 288, 512 variables, 8, 12, 16 blocks; 7, 11, 15 cache hits respectively, 8 quadratic sums each instead of 64, 96, 128; nonzero final gaps. This is an operation count, not a timing claim. Canonicalization/discovery/merging still cost work.
- Existing circuit checkpoints (`cancellation_geometry_v19_circuits.log`): no cache hits; lifting completes seed1402 but caps on 912, 914, 1404 and is skipped on 1112 (lift budget). New normalization overhead often makes the baseline slower. These are important negative controls.
- Next: seek repeated conditional residuals and near-equivalences, prioritize cuts by verified reusable structure and joint r+k work plus merge/normalization overhead; preserve certified error bounds if approximating. Polynomial target requires logarithmic residual complexity and polynomial discovery, number of distinct classes, and interface merge work; no P=BQP proof.

### Round 20 — signed quotient of conditional residuals
- `cancellation_geometry_v20.py` (322 lines) constructs canonical translation representatives for cubic Boolean phase functions modulo constant. Quadratic part of derivative D_a F is linear in a; quotient its image over GF(2), then for the remaining kernel quotient linear coefficients by another linear image. Track signs exactly. The kernel of the second image gives all translations preserving nonconstant coefficients; if its constant character is nonzero, G=0. Otherwise restrict pivot coordinates to zero, multiply by 2^dim(kernel). This is polynomial-time translation-orbit reduction, not general affine equivalence or general gap evaluation.
- Pending exact residual sums use a dictionary of canonical phases and integer signed weights. Same phases merge before branching; opposite weights cancel. Radius=sum |weight|*certified correlation bound; interval intersection remains exact. Cache local low-codimension solves/bounds. Optional bounded lookahead minimizes aggregate radius after merging, not rank alone. Permutation heuristic included in tests, not circuit benchmark.
- `cancellation_geometry_v20_tests.log`: 315 translation-orbit checks, 630 signed orbit/quotient checks, 1260 paired certified interval/exact completion checks against brute force.
- `cancellation_geometry_v20_layers_final.log`: planted F=G(y+A x), same fixed selector order; 4,6,8,10,12 selectors yield 16,64,256,1024,4096 raw terminal polynomials vs 1 canonical representative each. At 28 total variables/12 selectors, 8190 transitions vs 24; direct symmetry quotient to 16 variables factor 4096 in 0.004s (excluding validation/evaluation). Raw vs quotient dictionaries corroborated and small brute checks. These are planted global translation symmetries (not beyond prior affine techniques in principle), not arbitrary BQP speedups. Adding one selector-controlled unrelated quadratic destroys symmetry on half the branches: 2049 canonical terminal residuals, 4118 transitions, direct quotient retains 28 variables. This negative control shows exponential residual proliferation survives exact quotient.
- `cancellation_geometry_v20_circuits_final.log`: six existing checkpoints, raw compact key vs translation vs dimension quotient; compare identical candidate budgets. At cap k=5 and single candidate, seed912 (44 path bits) raw undecided after 64 expansions vs shift certified NO after 47, true p=.16015625; raw with 3 candidates solves exactly in 38, shift 42. Seed914 (78 bits) exact 14->13, seed1612 (150 bits) exact 11->10, with extra/roughly comparable runtime. Seed1402 unchanged one step; seeds1112,1613 undecided. In no-local-block comparison seed914 raw one merge vs shift seven, without opposite signed cancellation. Some certified widths worsen under translation because subsequent axis elimination and branching choices depend on representative. No uniform speedup. All intervals contain independent circuit reference.
- Next: try certified near-equivalence: pair residuals of same degree-three tensor whose phase difference is a low-rank quadratic, use exact difference identities / bounded correction rather than require identical orbits. Select coordinates to isolate the defect rather than canonicalizing it repeatedly. Compare against both raw and shift baselines with same lookahead and include discovery costs.

### Round 21 — quadratic reservoirs and geometry-first integration
- `cancellation_geometry_v21.py` (245 lines). Recover cubic radical (kernel of contraction of degree-three tensor), not merely exact phase translation stabilizer. Row-reduce the kernel to obtain simultaneous invertible linear coordinate transformation; no cubic monomial touches exposed sector. Integrate its free variables and coupled affine derivatives, preferentially using internal quadratic pairs, tracking exact integer scale and zero certificates. This batches related earlier affine-direction/contraction ideas; not a claim of mathematical novelty.
- Select a bridge coordinate by maximum child cubic radical dimension (both branches share surviving cubic tensor); integrate each child. No answer oracle in selection. For R20 defect family, the planted disruption is selected in all eight cases, from 12 to 80 variables. At 28 variables, 2049 terminal translation orbits from R20 replaced by two residuals of 16 and 15 variables, exact combined gap 245760. Denser 36/56/80-variable versions reduced to two residuals but not fully solved.
- `cancellation_geometry_v21_structured.log`: combine planted hidden codimension-2 core with selector-controlled quadratic defect; 20,28,40,52,64 variables; two residuals in each, eight quadratic sums total per instance, exact gaps checked against generator's inverse-coordinate construction and independent small brute sum. Largest nonzero gap -4395899027456 in 2.218s single run including prep. These intentionally structured cases are not generic circuits.
- Explicit lifting/embedding test: add Gaussian reservoir pairs a*b+a*L(x)+b*M(x)+L(x)*M(x), then random invertible linear shears. Summing each pair gives factor 2 independent of core, so G(E)=2^pairs G(F). Eight pairs add 16 variables, but all six tested circuit-derived embeddings reduce to the same dimensions as direct cubic-sector reduction. No benefit, extra overhead. Cubic tensor is pullback under projection plus quadratic terms, so radical gains added dimensions without reducing intrinsic quotient rank; padding alone cannot manufacture an easier irreducible core.
- `cancellation_geometry_v21_circuits.log`: direct/sector/bridge/embed tested at same total 64 committed expansions (stop_sign=False). Seed1612: 150 -> 64 variables, exact p=.12109375, 10 -> 8 expansions, .150 -> .103s incl prep; padded 166 -> 64, .199s. Seed1402: 26 -> 16, exact with zero further expansions, .007 -> .002s. Seed914 78 -> 54 but sector stalls, bridge exact 23 vs direct 13 expansions; seed912 bridge stalls though direct solves; 1112 and 1613 unresolved. Smaller residual is not necessarily easier. All probability bounds contain independent references.
- `cancellation_geometry_v21_tests.log`: 315 sector integrations, 315 bridge sums, 210 explicit reservoir embeddings checked against brute force.
- Next: target genuine structural embeddings that change the residual interaction geometry rather than adding removable spectator dimensions. Investigate low-rank defect windows with jointly chosen boundaries/coordinate transforms; test whether a polynomially bounded number of small correction regions suffices, cost the discovery and all residual evaluation.

### Round 22 — non-coordinate defect windows and joint boundary selection
- `cancellation_geometry_v22.py` (356 lines). Rank-two alternating slice of the cubic tensor has 2-dimensional covector rowspace; if T=T0+L wedge Q and a is in the radical of T0 and ker(L), the contraction is L wedge (i_a Q). Nonzero rank-2 slices thus propose L. Count rowspace covectors from coordinate/pair directions, verify candidates by actual radical dimension of restriction to ker(L). A proposal is heuristic; selected affine restriction and subsequent R21 integration always exact. No arbitrary hyperplane search guarantee.
- Explicit structural lift replaces F=F0+L D by F0+uD+t(u+L), where F0 is restriction to L=0 and D is derivative w.r.t. a pivot of L. This moves cubic edges to new coordinate u; signed gap becomes twice original. Split u and integrate t constraint. All benchmark lifted residual dimensions equal those from direct restriction, no independent improvement from auxiliary variables.
- `cancellation_geometry_v22_bench.log`: 12 single-boundary constructed examples with hidden six-bit covector (one selector plus five core bits), 12/20/28/40/56/64 variables, dense or planted low-codimension core; all 12 recover planted covector. At 64 dense, best coordinate restriction leaves two 63-variable phases; hidden window leaves 40,39. For structured cases 20..64 all exact with eight Gauss sums, matching known-boundary construction and factor-two lifted version; 12-variable structured shortcut fails but brute exact agrees. Dense core examples >28 not fully evaluated. Discovery costs include up to 2080 rank queries and 3.395s on 64-bit structured case.
- Rank<=4 rowspace covectors (<=15 each) propose pairs; joint top-10 candidates, 45 pair checks, verify radical on joint kernel. `cancellation_geometry_v22_multi.log`: 3/4 planted double-defect families recover span, 28/40/56-variable exact with 16 Gauss sums each; 16-variable different pair solves exactly with 12 sums verified by independent brute residuals. Random dense 16/24/32-variable controls: no rank2 or rank4 hits in scanned directions, zero radical gain, joint unavailable. Not general algorithm.
- `cancellation_geometry_v22_circuits.log`: single-window 6 existing checkpoint trials after sector preprocessing. Seed914 (initial 78 bits, reduced 54) non-coordinate weight-three form improves coordinate bridge 23->17 expansions, exact same p=.232421875; direct R20 still 13 expansions. Others no meaningful gain, three undecided. Lift same residual sizes, no uniform benefit. 
- `cancellation_geometry_v22_joint.log`: five circuits, joint vs sequential coordinate selection with 64 shared committed expansions. Seed912 joint selects two actual coordinate forms together; exact p=.16015625 in 24 expansions, .130s solve + .009s joint discovery vs sequential undecided after 64, direct R21 exact 48 expansions/.291s (timings single runs, sector prep not included for joint). Seed914 12 both; seed1612 9 both; 1112/1613 unresolved. In all five selected joint forms happen to be coordinate forms; joint non-coordinate success shown only on constructed cases. All intervals checked against independent reference.
- Verification: 280 hyperplane identities, 280 lifts, 1575 rank-two detections, 120 joint restriction identities (2255 total). Next: score by incremental residual work/certified bounds rather than radical alone; seek cuts from higher-rank pencils or nonlinear coordinate changes when low-rank directions absent. Exponential 2^k explicit branch count still limits number of windows; no P=BQP proof.

### R23 — Collective nonlinear shears and high-rank obstruction
- `cancellation_geometry_v23.py` (323 lines): for F=H+xD, involution x<-x+g changes F by D*g, preserving the signed gap. Solve all degree-four coefficient equations over F2 jointly for quadratic g; retain exact polynomial witnesses. Greedy score prioritizes cubic radical dimension, then cubic term count, then total terms; compare collective affine, individually legal monomial, and collective quadratic moves (same pivot/step caps). This is not an optimal search.
- Rank gate (proved for this move class): if the alternating quadratic form of D has rank >=6, its exterior product map on 2-forms has kernel span of its own top form. In symplectic coordinates with at least three pairs, off-pair coefficients must vanish (multiply each by a disjoint complete pair), and all complete-pair coefficients must agree (compare unions of two pairs). Hence quadratic g is affine or D+affine modulo lower degree; D^2=D as a Boolean function, so all legal changes D*g already occur for affine shifts. Rank 0,2,4 may yield genuinely new moves. Full sparse elimination independently checked equal image ranks on 352 random high-rank derivatives. No general impossibility theorem for all nonlinear transformations.
- `..._span.log`: low-rank examples with strictly larger cubic change space than affine plus all individually degree-preserving monomial shifts. Example rank4 derivative: affine/single span rank 5, collective rank 9. `..._tests.log`: 1255 legal witness gap checks and 432 optimization gap checks.
- `..._bench.log`: constructed coupled six-variable blocks with hidden nonlinear twists. At 24 variables collective yields 12 cubic terms and 16 residual bits vs affine 15/24 and single 23/18; all exact. At 36 variables baseline unresolved after 32 expansions, affine exact 8, single exact 32, collective exact 5; preprocessing .686s collective vs .252s affine, so collective is slower end-to-end. No generic speedup. `..._dense.log`: dense random 12–24, zero cubic radical; collective equal to affine with rank gate, no additional gains.
- `..._circuits.log`: five actual circuits, reference probability checked against every interval. Seed912: baseline unresolved after 64 expansions, affine exact 31, collective exact 29, p=.16015625; greater total time than affine, and previous R22 joint split 24 expansions (different preprocessing). Seed1613 64 variables: radical 3->8, residual 58->54, still undecided; seed1402 residual 13->11, exact already. Seed914 transformations increase expansions 19->27; 1612 unchanged 7. No claim of improvement over strongest prior solver.
- `..._joint.log`: simultaneously shift two independent pivots, F=H+xD1+yD2; quartics in D1*g1+D2*g2 cancel across pivots. Even when each of D1,D2,D1+D2 has rank >=6 (so every individual linear pivot combination is rank-blocked), joint moves create extra cubic directions: 9/9 qualifying six-neighbor cases, 76/76 seven-neighbor, 27/109 eight-neighbor, 0/119 nine-neighbor, 0/120 ten-neighbor, 0/120 twelve-neighbor. Explicit six-neighbor witness increases affine image rank 12->20, preserves exact gap 72. Checked each witness coefficient identity. Only structural reachability measured, not solving speed; dense large cases still obstructed. Next: find independent pivot groups and local joint shear windows, adaptive score by measured solving cost rather than radical alone, investigate scaling of joint image rank for sparse vs dense derivative pencils. No P=BQP proof.

### R24 — Local feasible-set ideals and propagation
- `cancellation_geometry_v24.py` (460 lines). For independent pivots P in F=H+sum x_i D_i, signed summation over P imposes D_i=0. Every relation R of degree <=3 on the local feasible set can be XORed into H; multiply a degree-d relation by arbitrary outside monomials of degree <=3-d (excluding P). Compute complete local degree<=3 relation basis by binary column elimination on the feasible-point evaluation matrix; local window size capped at 6/8, no global assignment enumeration. Not restricted to quadratic shifts as in R23. Window discovery uses actual derivative supports, independent overlapping pairs; greedy score prioritizes excess derivative support over cubic radical, term counts. Relations verified locally, random small phases independently gap-checked.
- `..._span.log` high-rank pairs D1,D2,D1+D2 rank >=6: local ideal strictly exceeds joint quadratic-shear image (all degrees <=3) in 1/3,23/24,38/40,20/40,0/40 qualifying cases at 6,7,8,9,10 neighbor variables. Fixed rank6/6/6 example D0 has 10 feasible assignments, joint image dimension 26 vs ideal 32; Q0=c+ac outside joint image. Can therefore attach Q0 to an outside pivot and remove it by local exact relation (not necessarily a quadratic shear). `..._tests.log`: 12,235 direct relation, 13,284 extended relation, 280 optimization gap checks; propagation and batch tests 192 each.
- `..._chain.log`: planted overlapping constraint chain with hidden links each attaching Q from previous window to next pivot; independent truth by transfer across actual quadratic links. 48-bit case ideal opens 5/6 generator windows, exact 14 branch expansions, old R23 and restricted local shear unresolved after 64; raw exact 54 and faster overall. 64-bit ideal opens 7/8, all 8 cross-links cleared, still unresolved at 64 expansions. `..._propagation.log`: targeted constant coefficient propagation opens all windows for k=2,3,4,6,8,12,16 (16–128 bits) in k-1 moves. Simple chain is already width 7 before rewrite and easy for R6 CRT, no advantage (contraction log).
- `..._contraction.log` and `..._batch.log`: harder constructed variant injects all prior Q relations into each later pivot, O(k^2) links, then batch all outside local coefficients constant on the chosen feasible set. Exact restoration of clean connected core without generator information, k-1 batches, widths from same existing greedy elimination order 7->7,11->7,15->7,19->7,30->7,41->7 at 32,64,96,128,192,256 variables. At 256 variables, 496 dependencies removed in 31 rounds, 2.2699s prep + .2308s exact CRT solve, nonzero verified answer. Raw solver width cap 16 skips larger cases; measured heuristic widths not lower bounds. For 64/96 raw exact faster end-to-end than even batched rewriting. Batch strict removal of degree >=2 terms implies <= O(n^3) accepted rounds generally with fixed window cap and polynomial scans (preprocessing only); this structured family has constant final width and polynomial exact solving. No proof arbitrary instances possess such windows.
- `..._circuits.log` five actual circuits same checkpoints/reference as R23. Seed1402 residual variables original 13, R23 11, propagation 9, ideal 5; exact already. 912 R23 29 expansions vs new ideal32, local shear47; 914 ideal 48 residual vs50 original, same19 expansions; 1612 propagation6 vs7 original with overhead; 1613 all unresolved, ideal residual56 vs R23 54. No consistent end-to-end speedup. `..._dense.log` dense random 12–32 no eligible windows/moves. Next: discover hidden local constraints in a non-coordinate basis, manufacture small feasible-set interfaces rather than relying on explicit independent pivots, compare to strong R6/R18/R22 baselines. Not P=BQP.

### R25 — Coordinate-independent local constraint windows
- `cancellation_geometry_v25.py` (425 lines). A quadratic directional derivative D depends on its essential covector space: the annihilator of translations fixing D. It equals the quadratic polar row space plus at most one linear covector representing the character D(w)+D(0) on the polar radical. For independent a,b with Delta_a Delta_b F=0, joint derivative support is the span of their essential covectors, annihilating both directions. Expose directions by RREF then covectors by a second RREF, exact invertible substitutions; verify local derivative support and apply R24 propagation. Search axis and pair directions, rank cap 6, bounded candidate scoring via window excess/radical/terms. No general recovery assertion.
- `..._tests.log` 144 single,230 pair chart/gap preservation checks, independently exhaust translation stabilizers on small phases. `..._quotient_tests.log` 1860 local quotient gap checks. `quotient_window` groups H by monomial on coordinates outside the constraint window, reduces each local coefficient modulo exact feasible-set evaluation relations, keeps degree <=3 and does not require it to be constant. 
- `..._bench.log` pivot mixing across disjoint triples of pivot coordinates: width 8/9/9/11->7 on 16/24/32/48 variables, axis propagation alone no moves. Cross (within-block neighbor changes and same-pair pivot shear) already axis-solvable width7, hidden scan overhead. Dense scrambling by 3n successive random CNOT-like linear substitutions: pair-coordinate probes mostly fail, no consistent width gain. `..._scaling.log` two constructed seeds each at 32/64/96/128 bits, all recover width7 from 9/14/23/28 or29, exact via R6 CRT checked vs clean core. 128 bits 1035->415 terms, 10 hidden batches 5 axis batches, prep 6.07–7.35s + .052–.054s solve; this is sparse pivot mixing, not arbitrary dense GL. Raw width is heuristic elimination-order result, not lower bound.
- `..._kernel.log` basis-independent randomized search: for uniform b, P subset ker(T_b) with probability at least 2^-d for joint derivative essential dimension d. Enumerate only radicals of dimension <=12, fixed 100k candidate cap; conditional on small radical, true directions are discoverable if sampled and retained, no unconditional guarantee. Dense-scrambled 16/24/32/48 widths 15/22/27/43 ->15/18/25/40. `..._quotient.log` stronger coefficient-wise reduction widths ->13/18/25/37, 48-bit terms 7985->4995 after 12 moves, 25.29s; 24+ remain above exact CRT width cap16 (not solved by this test). Random dense cubic controls n12–32 no low-rank directions and no changes (`..._dense.log`).
- `..._circuits.log` five actual circuit checkpoints: R24 axis vs rotated vs quotient, common cap6. Seed912 quotient exact p=.16015625 in 22 expansions, axis/rotated unresolved64, prior R23 29 and R22 joint24 with different preprocessing; .275s prep+.168 solve slower than prior strong methods. Seed1402 residual axis9 -> quotient4 (R24 prior full ideal5), all exact already. Seed1612 rotated4 expansions vs axis6 but slow .861s prep, quotient15; 914 no benefit, 1613 all unresolved. All intervals independently checked. Next: assemble compatible intrinsic covector windows simultaneously into one global chart, rather than repeated local chart changes, and develop more efficient direction discovery for dense mixing. No P=BQP proof.


## Round 26 — Global constraint atlas and multiplier register

**Code:** `cancellation_geometry_v26.py` (361 lines). Reproduce with
`python cancellation_geometry_v26.py tests`, `bench`, `controls`, or `circuits`.
Logs: `cancellation_geometry_v26_tests.log`, `cancellation_geometry_v26_final.log`,
`cancellation_geometry_v26_controls.log`, `cancellation_geometry_v26_circuits.log`,
`cancellation_geometry_v26_extended.log`.

### Exact rule
For cubic Boolean phase F, discover small essential covector spaces S_i from low-rank
directional derivatives; select mutually annihilating independent spaces and verify
that the entire common annihilator P is affine (all second differences along basis
pairs vanish identically, by checking the tensor contraction and constant).
Expose all S_i in one invertible chart. Then F=H(y)+sum_j x_j D_j(y), and summing
all multiplier coordinates gives 2^dim(P) times the signed sum restricted to D=0.
Perform invertible equation row elimination to find combinations supported in each
block; freeze source equations and propagate constant local coefficients across all
remaining equations. Reduce H coefficientwise by the complete degree<=3 local
vanishing-relation space, which removes artificial interactions due to the choice of
multiplier complement. No original atlas or answer used by blind recovery. Explicit
positive control supplies the planted covector spaces only to test the reduction.

317 correctness checks passed (105 pointwise chart tests, 105 register checks,
105 elimination tests, 2 scrambled gap checks; some share input cases).
Fixed cap=6, heuristic block count n/8 prioritized, bounded 200k search nodes,
500 register checks, at most 12 accepted candidate charts; sparse weight<=3 filtered
probes and dense randomized kernel probes. Score prioritizes localized constraints.
These are heuristics, not a proof of efficient discovery.

Dense scramble (same R25 family, 3n random binary shears):
| n | initial greedy width | R26 blind width | known atlas width | exact at width cap 16 (blind) |
|---:|---:|---:|---:|:---|
| 16 | 15 | 7 | 7 | yes |
| 24 | 22 | 7 | 7 | yes |
| 32 | 27 | 18 | 7 | no (verified exact with cap 18 in extended run) |
| 48 | 43 | 14 | 7 | yes |
| 64 | 53 | 53 | 7 | no |

At n=48, blind phase terms 7985 -> 451, 11/12 equations localized, 18.60 s
preprocessing; exact CRT matched reference. R25 sequential dense width 37 at
same size. Known atlas n=64 terms 15089 -> 218, prep 2.79 s, exact. All known
atlas controls solved. Sparse pivot-mixed cases blind widths 7,7,7,9,9 at
n=16,24,32,48,64; n=96,128 not improved within search budget, whereas known
atlas gave width 7. Different from R25 which did better on large sparse cases.
Random cubic n=8 improved 7->6; n=12,16,24,32 unchanged. Five actual circuit-derived
phases unchanged; three exact via existing width solver, two over cap. No general
quantum simulation speedup established.

**Interpretation:** global coordinate choice and local-ideal reduction together
can remove most nonlinear cross-links and coordinate-induced terms, even under
dense mixing. Blind candidate selection is still the bottleneck, and greedy width
is a heuristic upper bound, not a lower bound. Next: replace atlas clique search
with linear-algebraic inference of the shared multiplier subspace, then recover
local blocks from the constraint span instead of searching compatible block sets.


## Round 27 — Recovering the complementary subspace first

The solver receives the scrambled cubic Boolean polynomial and the active-variable mask. It samples directions whose contraction with the cubic tensor T has rank at most four. Let L be their span. If L lies in a subspace Y with T(Y,Y,Y)=0 and the covectors T(L,L,.) span the annihilator of Y, their common kernel recovers Y exactly. The solver checks cubic vanishing on the proposed Y. Sampling and the rank cutoff exploit the structure of this family.

To find multiplier directions it chooses a provisional basis for a complement and adds unknown vectors from Y. The cubic-null condition makes the constraints tested against Y linear in the unknown corrections. Degeneracy can leave several choices. Local support alignment and a bounded search over quadratic phase equations refine the choice. The full finite-difference test verifies the resulting register. Using both recovered subspaces in the final change of coordinates makes the remaining core quadratic. All feasible-set rewrites and final contractions preserve the signed sum.

### Main benchmark

One fixed instance per size. Width is the maximum factor width of the greedy elimination order. Times below cover preprocessing on this run.

| Dense variables | Initial width | R26 width | R27 width | Terms after R27 | Preprocessing (s) |
|---:|---:|---:|---:|---:|---:|
| 16 | 15 | 7 | 7 | 51 | 0.08 |
| 24 | 22 | 7 | 9 | 122 | 0.30 |
| 32 | 27 | 18 | 7 | 104 | 0.77 |
| 48 | 43 | 14 | 10 | 216 | 1.76 |
| 64 | 53 | 53 | 7 | 217 | 3.06 |
| 96 | 84 | — | 16 | 870 | 28.10 |

All six reduced signed sums matched their clean references within the width cap of 16. On the 96-variable example the solver found 24 verified multiplier directions, with 17 constraints still unlocalized. An independent transfer computation over neighboring blocks gave 42,295,361,536 for the 64-variable instance and 489,901,149,650,944 for the 96-variable instance. The verifier uses the known clean benchmark structure only to check answers. On the sparsely pivot-mixed series, all seven tested sizes (16 through 128) reached width 7 and matched the reference.

The ten additional dense cases (two each at sizes 16, 24, 32, 48 and 64) all matched at cap 16. Four further 64-variable seeds, 270001 through 270004, finished at widths 13, 12, 10 and 10. Their preprocessing times were 3.59–4.42 seconds. The five random cubic controls and five circuit-derived cases retained their original widths. These measurements apply to the planted family. Efficient discovery and bounded residual width for general circuit-derived phases remain open.

### Reproduction

From this directory run `python cancellation_geometry_v27.py tests`, `bench`, `alternate`, `controls` and `circuits` (the last four are alternative arguments to the same script). Run `python v27_transfer_check.py` for the independent gap check and `python v27_fresh64.py` for the final four-seed replication. The five main logs have the prefix `cancellation_geometry_v27_dual`. The test log records 168 quadratic-solver checks, 48 phase interpolation checks, 48 affine restriction checks and six full signed-gap comparisons.


## Round 28 — Selective recovery on circuit-derived phases

Round 27 rejected the pooled low-rank directions on all five circuit benchmarks. This pilot uses a subspace on which the cubic tensor vanishes. Fixing k independent parities then leaves one quadratic signed sum on each of 2^k cosets. Round 17 already implemented this identity. Round 28 tests selective growth and local exchanges against a certified minimum coordinate hitting set. The method can return the coordinate solution. The final subspace is maximal under extension and verified on all basis triples. The search gives an upper bound on the best parity count.

For an existing cubic-null basis W, an admissible extension a must annihilate the covectors T(w_i,w_j,.). The solver obtains extension candidates from their common kernel. It tests low-rank starts, coordinate starts and bounded one/two-direction exchanges. The exact verifier checks the full signed sum against the circuit statevector reference after the same preprocessing as Round 27.

| Seed | Residual bits | Minimum fixed coordinates | Selected parities |
|---:|---:|---:|---:|
|912|42|13|12|
|914|54|14|13|
|1612|64|13|13|
|1613|64|17|17|
|1402|16|4|4|
|280914|66|16|16|
|281612|46|9|9|
|281613|32|9|8|
|281402|34|9|8|

Five original circuits and five fixed-seed variants were attempted. Preprocessing resolved fresh seed 280912, leaving nine residuals. All nine completed exactly with cap k=17. Four halved their coset counts against their optimal coordinate covers. All nine ran slower than the existing direct modular elimination solver in these single runs. Timings exclude shared circuit preprocessing. Seed 1613 took 8.71 s for parity search plus contraction and 0.043 s for modular elimination. The result measures geometry and does not establish a practical speed advantage.

The polar matrix of a quadratic restriction changes affinely with the coset label. If two cosets have the same polar matrix, their difference extends W while preserving cubic vanishing. Hence every coset has a distinct matrix for an extension-maximal W. All nine pilots verified the linear independence of the matrix updates. On seed 1613, ten of seventeen bit flips change the 47-dimensional polar matrix by rank two. Assigning the smallest ranks to the most frequent flips in binary reflected Gray order gives 130,944 rank-two changes among 131,071 transitions. A follow-on implementation can update a factorization and track the linear term, constant and signed-sum normalization. The profile measures the opportunity; the timed solver still does fresh Gaussian elimination per coset.

Run `python cancellation_geometry_v28.py tests`, then use `bench`, `holdout`, or `profiles` as the argument. Run `python cancellation_geometry_v28_cover.py` for the coordinate-cover checks. The logs record all parity masks, reference gaps, timings and update ranks. Sixty-four small signed gaps matched exhaustive enumeration. All 540 cover checks passed.

## Round 29 — Reusing the work between quadratic restrictions

Round 28 found different polar matrices in every coset and many rank-two differences between neighbors. This round tests two ways to exploit those differences. Each method computes the exact signed sum of the same reduced Boolean phase.

* The Gray traversal maintains the polar matrix, linear term and constant when one outer bit changes. Rebuilding the quadratic factorization on this traversal isolates the cost of fresh elimination.
* For a rank-two difference, the sequential solver changes basis until the perturbation touches at most two hyperbolic pairs and two radical axes. It refactors at most six coordinates, including their quadratic signs. Changing basis and projecting the linear character still take dimension-dependent work. The list and packed-integer versions use the same mathematics. Higher-rank changes trigger a full rebuild.
* The grouped solver uses at most eight fast outer bits in each block, giving at most 256 cosets per block. The intersection of the kernels of their polar differences is shared. It eliminates paired directions in that space once, then uses unpaired directions to impose linear constraints on the remaining bits. Any surviving signed sum is quadratic on a smaller set of variables. Linear and constant signs are retained throughout.

All nine totals matched the independent exact statevector-derived gap. The list update, packed update and grouped solver also agreed with fresh elimination separately on each of the 218,128 individual cosets. They include positive, negative and zero sums. The benchmark uses five original circuits and the same four nonempty fixed-seed variants as Round 28. The fifth variant was resolved by the common preprocessing.

In seed 1613, ten rank-two axes accounted for 130,944 of 131,071 changes. The eight fast axes had a 31-dimensional common kernel inside the 47 inner variables. Across 512 blocks, final dimensions of 8, 9, 10, 11 and 12 occurred in 8, 64, 128, 224 and 88 blocks respectively. There were 9,968 nonzero individual contributions among 131,072. The exact sum was 408,424,546,304. Other circuits had different geometry. For example, seed 1612 retained 29 active quadratic variables in every block.

Seed 1613 timings are medians of three wall-clock runs with Python 3.12.16. All columns exclude shared circuit preprocessing and independent reference verification. The total charges subspace discovery and stream compilation to each method that uses them. Each other residual was timed once. The existing direct modular solver was fastest on all nine.

| Method | Solve (s) | Total (s) |
|---|---:|---:|
| Round 28 coset solver | 8.5909 | 8.8576 |
| Gray traversal with fresh elimination | 8.1521 | 8.4347 |
| Rank-two update, list basis | 5.7594 | 6.0266 |
| Rank-two update, packed basis | 4.7287 | 5.0112 |
| Grouped elimination, 256 cosets per block | 1.2054 | 1.4727 |
| Existing direct modular elimination | 0.0478 | 0.0478 |

The grouped solver still loops over all `2^k` outer assignments. These timings apply to these circuit residuals. A polynomial bound for general circuits would need a way to bound or eliminate that enumeration as well as control setup cost.

A separate diagnostic searches for one inner translation `z` that reverses the sign for every member of a block. For each outer assignment `a`, require both `B_a z = 0` and `q_a(z) + q_a(0) = 1` over the binary field. Then each assignment `x` pairs with `x + z` at opposite signs. For fixed slow bits and fixed `z`, the second condition has degree at most two in the fast bits. Its values at zero, singletons and pairs determine it completely. For eight fast bits this takes at most 37 coefficient probes per block. On the common radical those coefficients are linear functions of `z`, so Gaussian elimination finds a witness whenever a fixed translation exists.

Across 853 blocks in nine circuits, direct measurement found 332 whose members all had zero signed sum. A single translation per block certified 144 of them. On seed 1613 this was 140 of 263, on 912 it was 4 of 5, and on 280914 it was 0 of 64. The six other circuits had no all-zero blocks at this grouping. An independent pass checked the sign-reversal conditions on all 36,864 certified cosets. The benchmark table times the grouped solver before this diagnostic was added. Its runtime benefit remains unmeasured. The [certificate results](cancellation_geometry_v29_zero.jsonl) include example translations. A next test is to let one outer bit select between two translations and measure how many previously missed blocks that certifies, along with the cost of finding them.

Run the following from this directory using Python 3.12. Each command uses only the standard library and the checked-in project modules.

```sh
python cancellation_geometry_v29_stream.py
python cancellation_geometry_v29_update.py
python cancellation_geometry_v29_shared.py
python cancellation_geometry_v29.py --methods update packed shared8 --check-each
python cancellation_geometry_v29.py
python cancellation_geometry_v29.py --seeds 1613
python cancellation_geometry_v29_zero.py --seeds 912 914 1612 1613 1402 280914 281612 281613 281402
```

The [correctness log](cancellation_geometry_v29_tests.log) records the small tests. The [per-coset comparison](cancellation_geometry_v29_verified.jsonl) records all nine totals and the block profiles. The [nine-residual benchmark](cancellation_geometry_v29_bench.jsonl) and [two additional seed-1613 passes](cancellation_geometry_v29_repeats.jsonl) contain the elapsed times.

## Round 30 — Can one bit select a cancelling flip?

Fix the slow outer bits of a Round 29 block and try each of its up to eight fast coordinate bits. A block qualifies if one inner translation reverses the sign for every member on the zero side, and a second translation does so for every member on the one side. A fixed translation is tried first. The choice of bit and translations can change from block to block. The selector search sees only the phase coefficients.

For each half, the translation must lie in the intersection of the polar kernels of its quadratic restrictions. On this intersection, the derivative in that direction is constant in the inner input, linear in the translation, and of degree at most two in the remaining fast bits. Setting its constant coefficient to one and every other coefficient to zero gives an exact binary linear test. The new solver works directly with the coefficients and reuses the kernel equations common to multiple blocks. If no coordinate works, the timed solver evaluates the block by the existing grouped quadratic elimination.

| Seed | Blocks whose every member cancels | Certified by one fixed flip | Additional blocks certified by a coordinate bit | Total certified |
|---|---:|---:|---:|---:|
| 280914, target | 64 | 0 | 0 | 0 |
| 1613 | 263 | 140 | 91 | 231 |
| 912 | 5 | 4 | 1 | 5 |
| Other six residuals | 0 | 0 | 0 | 0 |
| Total | 332 | 144 | 92 | 236 |

There were 853 blocks and 218,128 individual quadratic restrictions. Fresh elimination verified every restriction, and the nine gap totals matched the independent exact statevector reference. The checker also verified the claimed sign reversal on all 60,416 members of the certified blocks. Small truth tables from the original polynomial agreed on the existence of fixed and coordinate-selected certificates for all 8,843 blocks from 1,101 phases. The suite includes an all-zero block that can use a parity selector and has no valid coordinate selector. The nine circuit residuals are the same ones used in Round 29. Seed 280914 was selected for follow-up because its all-zero blocks were already known.

### Why the target resisted two flips

The separate diagnostic examines only the 64 known all-zero target blocks and uses the individual restrictions. For each block, it checked all eight candidate axes and both sides, each of 128 members. Of 1,024 sides, 104 admitted a fixed flip. Each of the remaining 920 contained a member where every translation in the half's common polar kernel preserved the sign. All those kernels had dimension 2–4. The union of the successful sides covered 10,496 of 16,384 restrictions. In 32 blocks it covered 128 members, in 24 it covered 192 and in eight it covered 224. These are diagnostic counts. The timed solver skipped only whole certified blocks.

A second exact check allowed an arbitrary assignment-dependent choice between two translations within each block. A pair must include a valid translation for an anchor member. Enumerating that member's choices was inexpensive here, with eight choices in each block. For each first choice, the second must flip any member that the first leaves uncovered. Enumerate the choices for one such uncovered member and test them on the rest. This exhausts all possible covering pairs. Across 64 blocks it tried 512 first choices and 5,824 second choices. No pair covered any whole block. In this chart and grouping each of those 64 blocks needs at least three distinct inner translations to cover all its members. The test does not determine the minimum above that lower bound.

### Timings

Median wall-clock totals from five repeats on the two focal circuits, in seconds. Every total includes the setup, certificate search and exact fallback work used by that method. Shared circuit preprocessing and reference verification are outside all timings. The no-pruning control traverses surviving blocks in the same order as the pruning methods. The nine-circuit benchmark also includes the original Round 29 implementation as a control.

| Seed | Grouped, no pruning | Fixed flip | One-bit selector | Direct modular solver |
|---|---:|---:|---:|---:|
| 280914 | 0.7500 | 0.7534 | 0.7780 | 0.0365 |
| 1613 | 1.5019 | 1.3172 | 1.1046 | 0.0479 |

One-bit certificate discovery alone took a median 0.0295 s on 280914 and 0.0485 s on 1613. On the target it skipped zero blocks. On 1613 it reduced the time of the matching grouped solver by 26%. The exact gaps were 264,677,359,616 and 408,424,546,304 respectively. The direct modular solver was fastest on all nine residuals.

Run from this directory with Python 3.12.

```sh
python cancellation_geometry_v30_check.py
python cancellation_geometry_v30_verify.py
python cancellation_geometry_v30_structure.py
python cancellation_geometry_v30_bench.py --repeats 3
python cancellation_geometry_v30_bench.py --seeds 1613 280914 --methods plain fixed one-bit direct --repeats 5
```

The [exhaustive small tests](cancellation_geometry_v30_tests.log), [per-circuit verification and sample shifts](cancellation_geometry_v30_verified.jsonl), [target structure counts](cancellation_geometry_v30_structure.jsonl), [all-circuit timings](cancellation_geometry_v30_bench.jsonl) and [five-run focal timings](cancellation_geometry_v30_focal.jsonl) record the measurements. Partial pruning would let a valid half skip work even when the other half needs evaluation. Its full search cost and benefit across unlabeled blocks still need measurement.

## Round 31 — Partial pruning inside a block

This experiment tests the Round 30 proposal on the same nine residuals and block coordinates. Search each block for a fixed flip first. Otherwise test each side of each fast coordinate independently. A successful side lets us discard every assignment on that side, including when the opposite side contains nonzero contributions. When both sides of an axis succeed, the entire block vanishes. The search uses the phase coefficients and has no access to the reference values.

The complement of the union of certified halves is especially simple. For every successful half, fix its fast bit to the opposite value. The other bits remain free. This leaves either an empty set or a single smaller subcube. The solver initializes the phase at that subcube’s anchor, computes the common kernel for the remaining axes, and walks only the surviving assignments in Gray order. Kernel and traversal setup for each free-axis mask are reused across blocks.

Fresh quadratic elimination checked every skipped and retained contribution across 218,128 subproblems. All nine total signed gaps agreed with the statevector-derived references. In all, 136,512 contributions were skipped, including 62,616 in blocks that also contained a nonzero contribution. Seed 280914 yielded 10,496 skips in the 64 all-zero blocks and 20,224 more in mixed blocks. It reproduced the signed gap 264,677,359,616. Separate small truth tables checked the exact union of eligible halves and the signed remainder across 4,560 blocks from 400 phases.

The table gives median seconds across four runs with rotated method order. Grouped methods pay their chart discovery and compilation costs. Pruning methods also pay for finding certificates. All methods exclude common circuit preprocessing and reference verification. The whole-block implementation is the one-bit solver from Round 30. The partial solver both skips certified sides and recomputes the common kernel on each surviving subcube. The timing comparison includes both changes.

| Seed | Subproblems skipped / total | Grouped without pruning | Whole-block pruning | Partial pruning | Direct modular |
|---|---:|---:|---:|---:|---:|
| 912 | 2048 / 4096 | 0.0950 | 0.0921 | 0.0869 | 0.0085 |
| 914 | 3840 / 8192 | 0.1974 | 0.2012 | 0.1903 | 0.0198 |
| 1612 | 5632 / 8192 | 0.3747 | 0.3789 | 0.3242 | 0.0502 |
| 1613 | 94272 / 131072 | 1.3887 | 1.0449 | 0.7936 | 0.0422 |
| 1402 | 0 / 16 | 0.0271 | 0.0271 | 0.0272 | 0.0017 |
| 280914 | 30720 / 65536 | 0.7821 | 0.8068 | 0.7255 | 0.0380 |
| 281612 | 0 / 512 | 0.2156 | 0.2162 | 0.2162 | 0.0117 |
| 281613 | 0 / 256 | 0.0623 | 0.0624 | 0.0622 | 0.0060 |
| 281402 | 0 / 256 | 0.0514 | 0.0520 | 0.0522 | 0.0074 |

On the target, partial pruning took less time than whole-block pruning on all four runs, and less than the unpruned comparison on three of four. The median reduction was 10% against whole-block pruning and 7% against the unpruned method. Four residuals gave no skips. The direct modular solver remained fastest on every residual. This experiment measures finite workloads, and the solver still enumerates all surviving outer assignments.

```sh
python cancellation_geometry_v31_check.py
python cancellation_geometry_v31.py --verify
python cancellation_geometry_v31.py --repeats 4
```

[Source](cancellation_geometry_v31.py) · [Small truth-table checks](cancellation_geometry_v31_tests.log) · [Per-circuit verification](cancellation_geometry_v31_verified.jsonl) · [All timing samples](cancellation_geometry_v31_bench.jsonl)

## Round 32 — Can a single flip skip unopened groups?

Retain Round 31’s chart and its groups of up to 256 fast assignments. A node leaves all fast bits and some slow bits free. The solver searches for one inner translation that reverses every sign throughout that node. It uses the phase coefficients directly. On the intersection of all varying polar kernels, the sign derivative is linear in the translation and has degree at most two in the free outer bits. Requiring all nonconstant coefficients to vanish and the constant to equal one gives the certificate. Success discards all descendant groups before any individual group is inspected. Failure fixes a slow bit and tries both children. Surviving single groups go through the original Round 31 partial search. The two traversal orders fix slow coordinates from highest to lowest or lowest to highest in the existing chart.

| Seed | Groups | Unopened, descending | Unopened, ascending | Round 31 (s) | Descending (s) | Ascending (s) | Direct (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 912 | 16 | 0 | 4 | 0.0940 | 0.0923 | 0.0911 | 0.0094 |
| 1613 | 512 | 140 | 64 | 0.8023 | 0.8066 | 0.8414 | 0.0419 |
| 280914 | 256 | 0 | 0 | 0.6504 | 0.6467 | 0.6812 | 0.0362 |

Neither order skipped groups on the other six residuals. Timings are medians of four runs with rotated method order. Totals include setup, unsuccessful node searches and the exact fallback each method requires. Common circuit preprocessing and independent verification are excluded. On seed 1613 the descending tree tested 495 internal nodes. Eight wins of four groups and 54 wins of two groups saved 140 leaf inspections. Both traversal orders still evaluated 36,800 final quadratic restrictions, the same count as Round 31. The existing solver already discarded the covered contributions once it inspected those leaves. The tree saved leaf-level certificate work but had its own discovery cost.

### A parity rule covering 64 groups

A separate exhaustive geometry audit tries every neighboring pair of slow assignments and then joins successful parallel faces, retesting their union for a common witness. This enumerates all successful coordinate subcubes spanning multiple groups because every face of a certified cube inherits its witness. This diagnostic can inspect many candidate cubes and its outcomes were never supplied to the timed tree.

On seed 1613, the counts of coordinate cubes covering 2, 4, 8, 16 and 32 groups were 314, 258, 104, 22 and 2. No larger coordinate cube qualified. The two 32-group cubes have identical free axes and admit the same flip. Number the nine slow label bits from zero, starting at the least significant, and number the inner bits similarly in the compiled chart. Whenever slow bits 3 and 7 are zero and bits 1 and 2 differ, toggling inner bits 7, 19 and 31 reverses the sign everywhere. That one rule covers 64 groups or 16,384 individual restrictions. Every signed derivative was checked directly. This union is an affine subspace. Each timed coordinate tree found certificates covering smaller sets in its particular split order. A next experiment is to infer parity conditions from the input coefficients and charge for their discovery before attempting to prune with them.

Seed 280914 had no successful edge among all 1,024 adjacent group pairs. That rules out a single flip covering an entire multi-group coordinate subcube in this chart. The check leaves open other affine subsets and rules acting on only part of each group.

### Checks and replication

For both orders all individual contributions across 218,128 restrictions matched fresh elimination, and all nine totals matched their statevector-derived references. Exhaustive small truth tables checked the existence and correctness of a common translation on 7,260 subcubes. A deliberately constructed cubic family with a known selector used three node tests and opened zero groups as the group count grew from four to 1,048,576. This demonstrates what successful scaling looks like on that family. The nine circuit results give no general bound on search-tree size.

```sh
python cancellation_geometry_v32_check.py
python cancellation_geometry_v32.py --verify
python cancellation_geometry_v32.py --repeats 4
```

[Solver](cancellation_geometry_v32.py) · [Small and planted checks](cancellation_geometry_v32_tests.log) · [Verified witnesses and cube counts](cancellation_geometry_v32_results.jsonl) · [Full timing samples](cancellation_geometry_v32_bench.jsonl)

## Round 33 — Inferring parity rules from coefficients

Can we recover the seed-1613 parity rule without supplying the known flip or its parity conditions? This is a targeted rediscovery experiment on the same circuit. The solver receives only the compiled chart. For each chart with slow bits, it probes the all-zero group label and each one-hot label, seeking one common sign-reversing translation at each probe. It deduplicates the candidates. This probe heuristic can miss flips.

For a candidate translation, multiplying the affine polar matrix by the translation gives linear equations on the slow label. Requiring the coefficient of every nonconstant fast monomial in the sign derivative to vanish gives additional constraints. On the resulting affine space, the remaining slow sign is a polynomial of degree at most two. The implementation retains candidates for which this polynomial is affine and solves the final parity equation. For each retained candidate these equations describe its full valid group domain. A nonlinear residual sign or a failed probe may leave certifiable groups undiscovered. The implementation expands each retained domain to label IDs and scans group IDs for the fallback. A compact certificate does not by itself remove this enumeration.

On seed 1613 ten probes yielded two rules covering 64 and 32 groups, with four overlapping. Of the 92 distinct covered groups, 86 had never been probed. The first candidate independently gave the Round 32 equations on slow bits: bits 1 and 2 differ, bit 3 is zero, and bit 7 is zero. Its flip toggles inner bits 7, 19 and 31. The second rule’s equations and flip are in the verification log. All 24,576 claimed individual sign reversals passed direct checks, including duplicated checks in the overlap. Seed 912 yielded four groups. The other seven residuals yielded no rules, including 280914. The small original-phase truth tables exhaustively checked all 541 returned domains in 3,900 candidate/width cases.

| Seed | Unique groups covered | Discovery alone (ms) | Total with rules (s) | Round 31 (s) | Direct modular (s) |
|---|---:|---:|---:|---:|---:|
| 1613 | 92 / 512 | 1.13 | 0.851 | 0.841 | 0.046 |
| 280914 | 0 / 256 | 0.97 | 0.638 | 0.632 | 0.038 |

Discovery alone is the median of seven calls on the compiled chart and includes expanding the rules to covered labels. Total times are medians of three rotated runs, including the setup each method needs and excluding shared circuit preprocessing and reference verification. All nine exact totals matched the independent circuit references. Timings show that recovery of the known rule is inexpensive on this chart. They do not establish an end-to-end speedup.

```sh
python cancellation_geometry_v33_check.py
python cancellation_geometry_v33.py --verify
python cancellation_geometry_v33.py --repeats 3
```

[Source](cancellation_geometry_v33.py) · [Recovered equations and verification](cancellation_geometry_v33_verified.jsonl) · [Timing samples](cancellation_geometry_v33_bench.jsonl) · [Small truth-table checks](cancellation_geometry_v33_tests.log)

## Round 34 — Exact integer tables and repeated slices

A retrospective pointed to three earlier observations. Round 18 benefited from small sets of boundary values on planted blocks. Round 26 extracted exact powers of two when summing multiplier variables. Rounds 29–33 found exact sign flips on circuit residuals, while direct modular variable elimination still won the wall-clock comparisons. This experiment applies related tests inside the direct factor tables.

A historical clarification: Round 16 did train a ridge-regression branch selector on 1,667 synthetic candidate actions. It certified zero of five circuit decisions under that comparison budget. The deterministic incidence-guided correlation heuristic certified two. The recent parity-rule solvers and this integer solver use no fitted weights. Circuit seeds specify reproducible random circuit instances.

The integer solver uses the modular solver's greedy variable order. It works on signed integer factors, represents independent unary signs separately, and sums the two slices at each elimination step. A bound of twice the product of the actual input factors' maximum magnitudes guarantees signed 64-bit safety when it fits. Otherwise the operation uses Python integers. An optional normalization extracts the largest power of two shared by the result into a global integer scalar. An optional compression checks whether the two slices along each remaining axis are equal or negatives. Equal slices remove dependence on the axis. Opposite slices remove it from that factor and contribute a separate unary sign.

All 14 exact gaps matched the independent statevector-derived references, comprising nine existing circuit residuals and five new instances with the same recipes and seed offset 340000. There were no width-cap skips. Six rotated repetitions per circuit charge for order selection and solving, excluding shared circuit preprocessing and verification. Cases used widths 4–17. A second CRT baseline reuses a prime list computed outside the timed region. Both CRT baselines reconstruct the exact signed answer. Comparisons between CRT and integer methods include the implementation differences described above. The four integer variants directly isolate the two optional compression checks.

| Circuit seed | Existing CRT (ms) | CRT, cached primes (ms) | Plain integer (ms) | Integer with signed-slice checks (ms) |
|---|---:|---:|---:|---:|
| 1613 | 42.69 | 37.84 | 18.06 | 29.18 |
| 280914 | 34.94 | 30.40 | 17.29 | 25.95 |
| 340914, new | 33.75 | 29.39 | 16.10 | 24.35 |
| 341612, new | 1.52 | 0.31 | 0.39 | 0.56 |

Plain integer elimination beat the original CRT on 14/14 and the prime-cached version on 11/14 (8/9 original, 3/5 new). Searching for signed slice equality slowed the plain integer variant on all 14, removing 26 equal axes and one opposite axis in total. Extracting powers of two produced no consistent timing gain. All 14 plain runs stayed within native arithmetic; signed 80-bit controls exercised the promotion path. There were 864 small exhaustive comparisons and eight overflow controls.

Table size still grows exponentially in the induced factor width. This round improves the practical baseline and supplies a comparison for future proposals to reduce that width. It supplies no general polynomial bound.

```sh
python cancellation_geometry_v34.py --tests
python cancellation_geometry_v34.py --repeats 6
python cancellation_geometry_v34.py --fresh --repeats 6
```

[Integer solver](cancellation_geometry_v34.py) · [Historical circuit timings](cancellation_geometry_v34_bench.jsonl) · [Fresh circuit timings](cancellation_geometry_v34_fresh.jsonl) · [Exact checks](cancellation_geometry_v34_tests.log) · [Round 16 learning log](cancellation_geometry_v16_learning.log)

## Round 35 — Predicting redundant dimensions before joining factors

Round 34 found 26 equal axes and one opposite axis by scanning finished tables. We replayed its exact scan and made signed-axis predictions before each product. If a one-bit input factor has exactly one nonzero entry, it forces the eliminated bit to that value. For a proposed remaining axis, the audit checks the restricted input factors separately. If each is unchanged or negated on flipping the axis, the product of those signs predicts the relation in the output. The audit ran outside timing. Predictions on the original fourteen circuits accounted for 15/27 removals, all equal axes, with no incorrect predictions. The separate five-circuit replication (the usual recipes with offset 350000) gave 4/8, also all equal and all correct. No width-cap skips occurred. The predictor is sufficient, and other mechanisms can create equal or opposite slices upon summation.

The timed solver only needs to recognize the pin, which costs a two-entry check when a one-bit factor is produced. Once a bit is forced, its sum reduces to one term. Substitute into each input factor and retain them separately. Constant factors contribute to the scalar; a one-bit factor with opposite entries contributes a unary sign. A combined product table is never formed for this elimination. One variant waits for the scheduled elimination; the other eliminates a forced variable as soon as it is available. The default integer solver retains its original unpinned behavior.

The benchmark uses eight rotated wall-clock runs per method and circuit, charging the same greedy order preparation to all methods. All final gaps matched the independent circuit references. The numbers below are sums of per-instance medians and sums of product table entries over one run per instance. Entries count the size of each completed elimination product before summation; intermediate or input table views are outside that metric.

| Cases | Plain integer (ms) | Scheduled pin (ms) | Immediate pin (ms) | Round 34 postscan (ms) | Product entries, plain → immediate |
|---|---:|---:|---:|---:|---:|
| 14 previously tested | 120.94 | 121.05 | 120.14 | 179.94 | 2,327,542 → 2,314,960 |
| 5 newly generated | 45.98 | 45.90 | 46.15 | 64.66 | 575,770 → 572,602 |

Seed 1613 went from 692,358 to 680,294 product entries, with median times 17.79 ms and 17.47 ms for plain and immediate. Seed 350914 yielded 4 predicted axes, with 33.26 ms and 33.45 ms respectively. The rule is exact, but these finite comparisons do not establish a general wall-clock gain over plain integer elimination.

A constructed control has phase `tx + x(y1 + ... + yd)` and deliberately eliminates t, then x, then the leaves. Summing t forces x=0; all leaf sign factors become one. For d=18 the immediate solver materialized four product entries in total, versus 1,048,578 for the plain solver, with the same exact answer. A better order also avoids the large star contraction. This control demonstrates the shortcut's mechanism under a fixed order.

Small validations included 720 comparisons with original-phase truth tables, four planted forced-bit tests covering both bit values, and two signed large-integer checks. The Round 34 regression checks passed. Potential extensions include detecting when an eliminated bit equals another live bit and measuring whether such dependencies occur in the largest contractions.

```sh
python cancellation_geometry_v35.py --tests
python cancellation_geometry_v35.py --control
python cancellation_geometry_v35.py --repeats 8
```

[Experiment](cancellation_geometry_v35.py) · [Exact tests](cancellation_geometry_v35_tests.log) · [Per-circuit predictions, work counts and timings](cancellation_geometry_v35_bench.jsonl) · [Fixed-order controls](cancellation_geometry_v35_control.jsonl)

## Round 36 — Does one live bit determine another?

An intermediate factor certifies `x = y XOR c` when every assignment carrying nonzero weight satisfies that equation. Both values of x must occur. Checking this condition only requires the factor's zero pattern, so negative weights cause no ambiguity. Upon discovering the relation, the solver substitutes the later bit in the existing order for the earlier bit throughout its current factors. A factor containing both bits keeps its diagonal or antidiagonal. A factor containing just the eliminated bit is relabeled and optionally reversed. The witness factor retains its signed weights, and any unary sign is transferred to the surviving bit with the correct global sign. The sum over the eliminated bit has exactly one potentially nonzero term for each remaining assignment.

The narrow search checks newly produced two-bit factors. The broader search also checks factors of three to six bits (at most 64 entries) and takes the first qualifying pair per factor. The cap bounds search overhead and makes the counts implementation-specific. Both variants include Round 35's immediate forced-bit substitution. Timings include search and greedy order planning. Circuit preprocessing and the independent statevector check are outside timings. All 24 final gaps matched their references, including five new circuits generated at a fixed seed offset of 360000.

| Cases | Variant | Equal / opposite substitutions | Product entries | Sum of per-circuit median times (ms) |
|---|---|---:|---:|---:|
| 19 previously tested | Forced bits only | 0 / 0 | 2,887,562 | 164.31 |
| 19 previously tested | Two-bit tables | 7 / 0 | 2,885,206 | 164.76 |
| 19 previously tested | Up to six bits | 9 / 0 | 2,855,126 | 167.92 |
| 5 new | Forced bits only | 0 / 0 | 835,662 | 63.73 |
| 5 new | Two-bit tables | 3 / 1 | 744,846 | 63.09 |
| 5 new | Up to six bits | 7 / 1 | 541,590 | 63.30 |

Eight rotated runs per case and method. Product entries count each completed elimination product before summation. They exclude smaller input slices, substitution work and detection overhead. The broader search applied relations on ten circuits. Across all 24, it reduced product entries from 3,723,224 to 3,396,716 and changed the sum of median times from 228.04 to 231.21 ms. These measurements do not establish an overall speed advantage.

Seed 361613 showed the largest absolute reduction. Four equality substitutions dropped product entries from 296,518 to 97,326. Median total time went from 10.57 to 10.17 ms. A separate twelve-repeat profile recorded median order preparation of 7.52 ms and arithmetic times of 2.77 ms (forced) and 2.53 ms (broader pair search, including discovery). Other cases include seed 361612, where a real opposite relation was applied but the larger search gave minimal timing benefit. The profile motivates testing whether the existing min-fill order can be obtained more cheaply while preserving its deterministic tie breaks.

A fixed-order constructed control forces a pair through `t(x+y+c)` and makes x interact with d leaves before y is scheduled. Both choices of c give the same exact gap. At d=18 the previous solver materialized 2,097,156 product entries and pair substitution materialized 12. The order intentionally exposes the effect and does not demonstrate an advantage over optimal ordering.

All 272 support masks of two- and three-axis factors were checked against exhaustive enumeration, in addition to 720 random small signed sums, eight planted sign/substitution checks and two large signed checks. The Round 34 and 35 regression tests passed.

```sh
python cancellation_geometry_v36.py --tests
python cancellation_geometry_v36.py --control
python cancellation_geometry_v36.py --repeats 8
python cancellation_geometry_v36.py --profile --repeats 12
```

[Relation detection and substitution](cancellation_geometry_v36_pairs.py) · [Benchmark](cancellation_geometry_v36.py) · [Per-circuit timings and work](cancellation_geometry_v36_bench.jsonl) · [Setup and arithmetic profile](cancellation_geometry_v36_profile.jsonl) · [Tests](cancellation_geometry_v36_tests.log) · [Constructed controls](cancellation_geometry_v36_control.jsonl)

## Round 37 — Maintaining the exact min-fill order incrementally

Round 36 found that greedy elimination-order planning took more time than arithmetic on some circuit residuals. This experiment replaces repeated full-graph rescoring with local maintenance while exactly preserving the old lexicographic key (number of missing neighbor-neighbor edges, degree, original bit ID). It keeps the same width definition and the same failure at a width cap. The incremental planner is a separate callable and the experiment uses it directly with Round 36 pair substitution.

Neighbor sets are packed into Python integers. When eliminating x, its neighbors S form a clique. Vertices outside S retain their neighbor sets. Each new edge (a,b) within S decreases the fill score of every outside common neighbor of a and b by exactly one. The scores in S are recomputed against the completed graph. If S was already a clique, each remaining neighbor's score simply loses its missing pairs between x and vertices outside S. A heap uses current degrees and scores to discard stale keys. The four-cycle check covers a case where updating just the immediate neighbors would change a tie break.

| Test set | Original plan | Bitset rescan plan | Incremental plan | Original plan + solve | Bitset rescan + solve | Incremental plan + solve |
|---|---:|---:|---:|---:|---:|---:|
| 24 previous residuals | 176.13 ms | 70.77 ms | 31.47 ms | 235.28 ms | 127.50 ms | 88.01 ms |
| 4 fresh residuals | 27.20 ms | 12.15 ms | 5.56 ms | 37.88 ms | 21.80 ms | 15.00 ms |
| All 28 | 203.33 ms | 82.92 ms | 37.03 ms | 273.17 ms | 149.30 ms | 103.01 ms |

These are sums of per-circuit medians from nine rotated runs of each method. Each timed solve includes constructing the graph from the residual phase, selecting an order, and contracting the signed factors with Round 36's up-to-six-bit pair search. Common circuit preprocessing and the independent reference check are excluded. Fresh offset 370000 used the same five recipes; 370912 produced no nonempty residual to time. All 28 nonempty residuals completed within width cap 17. Every timed run checked the exact order, width and signed gap. The incremental planner had the lowest median on every residual, with 6,624 full fill-score computations versus 35,827 for rescanning. The separate bitset rescan control measures how much of the benefit comes from representation alone. Incremental updates reduced aggregate planner time by a further factor of 2.24 compared with that control.

On seed 361613 the planner went from 7.65 ms to 1.61 ms and the complete residual solve from 10.39 ms to 4.24 ms. The arithmetic receives the same ordered variables, so these results leave induced widths and the exponential dependence of factor size on width unchanged.

Correctness checks covered all 33,868 labeled simple graphs on zero through six vertices, 600 sparse-variable-label/cap comparisons (including higher-degree polynomial terms and disconnected graphs), and a four-cycle tie regression. The original planner remains available unchanged for reproducing earlier rounds.

```sh
python cancellation_geometry_v37.py --tests
python cancellation_geometry_v37.py --repeats 9
```

[Incremental planner](cancellation_geometry_v37_planner.py) · [Benchmark and oracle tests](cancellation_geometry_v37.py) · [Per-circuit raw timings, orders and work counts](cancellation_geometry_v37_bench.jsonl) · [Test results](cancellation_geometry_v37_tests.log)

## Round 38 — Can the cancelling flip itself be a formula?

On the chart from Round 28, keep the slow outer label fixed and write the fast label as a. Seek a single vector-valued Boolean polynomial z(a) that makes the inner translation x → x + z(a) reverse the sign for every x and every fast assignment. The primary hypothesis was affine dependence: one constant mask and one mask per fast bit. The follow-up admits an additional mask for each unordered pair, toggled only when both bits are set. All arithmetic in these rules is binary. The discovery routine reads the quadratic restrictions from the phase coefficients and receives no candidate masks or truth labels.

### Complete bounded-degree test

The polar matrix B(a) of the inner restriction is affine in the label, its linear coefficient has degree at most two, and its constant drops out of the derivative. A shift is valid exactly when B(a)z(a)=0 and q_a(z(a))+q_a(0)=1. For a fixed label the second expression is linear in z on the radical of B(a). Compute a covector giving that linear functional there. The replacement by a covector is justified only together with the polar condition.

For degree r equal to one or two, parameterize z by its values at outer assignments of weight at most r. Boolean interpolation recovers its coefficients from these anchors. At each anchor the admissible shifts form an affine space, which usually has few free parameters here. The solver intersects binary linear equations on those parameters. For the polar condition, weight at most r+1 suffices since each component of B(a)z(a) has degree at most r+1. Once the polar identity holds everywhere, the actual sign derivative has degree at most 2r+1, and testing its values through weight 2r+1 suffices. The label-dependent covector itself need not have bounded degree. Completeness follows by applying interpolation to the original derivative after the polar identity is established. An inconsistent system excludes every translation formula of that degree on the specified chart and group.

Thus an affine rule uses at most 1+h masks for h fast bits and can be sought with at most the sum of binomial(h,i) for i=0 through 3 label probes. Degree two uses at most 1+h+binomial(h,2) masks and probes through weight five. The linear algebra and these probe counts are polynomial for fixed r on an explicitly represented cubic phase and chart. This is a certificate of a vanishing group. It does not evaluate general nonzero sums, construct a suitable chart for every circuit, or bound the number of groups.

### Target circuit and controls

Seed 280914 had 64 groups of 256 whose members all had zero signed sum. Round 30 had excluded any pair of fixed translations with arbitrary selection in each such group. This round's affine test certified **0/64**. The subsequent quadratic test certified **32/64**, with 14–24 nonzero mask coefficients per returned formula. All 8,192 certified member shifts passed direct polar and sign checks. Scanning all 256 groups, including groups with nonzero members, took about 0.98 s for affine discovery and 2.36 s for degree two, excluding chart setup and exhaustive verification. A successful degree-two search at h=8 used 219 coefficient probes for 256 members. No end-to-end speed advantage is claimed. On comparison circuits the affine method certified 241 of 263 all-zero groups on 1613 and 5 of 5 on 912; all returned translations were checked. The full signed gaps were independently compared to the statevector-derived references.

The following diagnostic subdivides exactly the same 16,384 known-zero restrictions on 280914. Each larger group contains two consecutive groups from the previous row. Target selection uses fresh elimination only to label the diagnostic cases. Each search still sees only the input coefficients. Times are single-run totals over the indicated groups; direct verification is separate.

| Members per group | Groups tested | Affine certified | Degree two certified | Affine discovery (s) | Degree two discovery (s) |
|---:|---:|---:|---:|---:|---:|
| 16 | 1024 | 852 | 1024 | 2.411 | 3.579 |
| 32 | 512 | 362 | 480 | 1.749 | 3.190 |
| 64 | 256 | 154 | 224 | 1.075 | 2.769 |
| 128 | 128 | 26 | 96 | 0.603 | 2.061 |
| 256 | 64 | 0 | 32 | 0.298 | 1.334 |

### Planted scaling check

Use inner bits u, v_i, w_i and the cubic phase u + sum_i w_i(v_i + a_i u). The polar equations force the w-shifts to zero and the v-shifts to a_i times the u-shift. Sign reversal forces the u-shift to one. Thus every label requires its own distinct translation, while a single affine formula describes all of them. We tested h=4,5,6,7,8,9,10,12,16,20. At h=20, 21 masks of 41 bits (861 dense coefficient bits) describe 1,048,576 distinct flips. Compiling the chart from the planted polynomial and discovering the rule took a median 16.4 ms over three cold-layout runs, using 1,351 label probes. The complete returned coefficients were compared with the unique symbolic solution. The million labels were never enumerated. This demonstrates scaling on the engineered family only.

The original-phase truth-table tests exhaustively compared existence on 252 small affine cases and 90 small degree-two cases. A planted chain requiring a product of bits passed the quadratic check and correctly failed the affine check despite all its individual sums vanishing. The split between the 32 successes and 32 failures on the circuit offers a control for a mechanistic follow-up: identify what changes in the admissible shifts between those groups, before increasing the formula degree.

```sh
python cancellation_geometry_v38.py --tests
python cancellation_geometry_v38.py
python cancellation_geometry_v38.py --degree 2 --seeds 280914
python cancellation_geometry_v38.py --target-scale
python cancellation_geometry_v38.py --scaling
```

[Exact rule search](cancellation_geometry_v38.py) · [Affine results and masks](cancellation_geometry_v38_circuits.jsonl) · [Quadratic results and masks](cancellation_geometry_v38_quadratic.jsonl) · [Circuit subdivisions](cancellation_geometry_v38_target_scale.jsonl) · [Planted scaling series](cancellation_geometry_v38_scaling.jsonl) · [Small tests](cancellation_geometry_v38_tests.log)

## Round 39 — The even split on seed 280914

Number the eight slow group-label bits from zero in the compiled chart. Rebuilding all 256 labels from the circuit and checking their members by direct quadratic elimination gives 64 groups with every signed sum zero. They are exactly the labels with bits 2 and 3 different and bits 4 and 5 equal. The two conditions are independent. Within that set, the existence of a degree-at-most-two translation formula is exactly bit 7. All 32 labels with bit 7 set succeed. All 32 with bit 7 clear fail. Flipping bit 7 gives 32 matched pairs. This is a property of the chosen circuit and chart; it makes no distributional or randomness claim.

To isolate the source of the split, swap the polar matrix between partners while keeping each one's inner linear term and fast label. The matrix encodes all inner quadratic monomials; changing the outer constant cannot affect the translation derivative. All 32 hybrids with the successful side’s linear term and the unsuccessful side’s matrix still admitted a quadratic formula. None of the 32 with the opposite swap did. Every member of every positive hybrid was independently checked for sign reversal. This localizes the switch to the linear portion under these matched swaps; it does not identify the minimal responsible coefficient.

On each of the 32 hard groups, first try each fast coordinate as a selector between two quadratic formulas. None permits a working formula on both branches. Then allow arbitrary masks for every square-free monomial of degree up to three on the eight fast bits. Round 38’s bounded-degree linear-system method works with anchors through weight three, polar checks through weight four and sign checks through weight seven. All 32 unrestricted systems were inconsistent. Thus the successful half has minimum translation degree two (affine was excluded in Round 38), and the other half requires at least four in this representation. Degree four was not tested. The restriction is about translating inner bits by a function of the outer label, not all ways a signed sum can vanish.

As a positive control, a cubic phase was constructed with a unique translation whose coordinates include a product of three disjoint parity functions. The degree-two search failed, the degree-three search succeeded, and direct truth tables checked its unique admissible shift for all 128 outer assignments.

```sh
python cancellation_geometry_v39.py > cancellation_geometry_v39_labels.json
python cancellation_geometry_v39_conditional.py
python cancellation_geometry_v39_control.py
```

[Label sets and matched swaps](cancellation_geometry_v39_labels.json) · [Label diagnostic](cancellation_geometry_v39.py) · [Higher-degree searches](cancellation_geometry_v39_conditional.py) · [Results](cancellation_geometry_v39_conditional.jsonl) · [Positive control](cancellation_geometry_v39_control.py)

## Round 40 — Dissecting the bit-7 switch

![Matched group pairs and independent two-edit interventions](cancellation_geometry_v40_switch.svg)

We decomposed the change in the inner linear term when slow group-label bit 7 switches on. In this section x denotes an inner bit, a a fast outer bit, and s a slow group bit. Indices start at zero in the compiled chart. The added linear phase over the binary field is

```
x5 + x6 + x18 + x31 + x41 + x48
+ a4*x2 + a6*(x18+x31+x32+x35) + a7*x49
+ s0*(x32+x35) + s2*x14 + s3*x37
```

All 16 elementary additions were tested one at a time against the hard linear term. Each was also deleted individually from the full change. Only s2*x14 and s3*x37 succeeded individually, on complementary sets of 16 groups. Removing either from the full change lost those same 16 groups. Each of the other 14 could individually be omitted with all 32 successes preserved. Adding only the two gated terms to the hard baseline gave 32 successes, and adding the other 14 collectively gave zero. This establishes sufficiency of the two-term intervention and single-deletion necessity within the natural change. Unexplored subsets of other terms may have different effects.

Round 39 found s2 XOR s3 = 1 on all target labels. The circuit therefore selects exactly one of the two edits. To test both bits independently, we deliberately removed those gates and edited the constant-in-the-outer-label coefficient of x14, x37, or both in the hard baseline. The outcome is identical with the bit-0 and bit-1 versions of the bit-7 polar matrix (all other slow bits matched):

| Direct edits to inner linear coefficients | Groups with degree-at-most-two translation | Groups with every signed sum zero |
|---|---:|---:|
| Neither | 0 / 32 | 32 / 32 |
| x14 only | 32 / 32 | 32 / 32 |
| x37 only | 32 / 32 | 32 / 32 |
| Both | 0 / 32 | 32 / 32 |

Each of these statements holds separately on each polar background. Positive formulas were checked at every one of the 256 fast assignments in the group. Failures were exact inconsistent systems under the Round 38 test; their individual sums were checked separately with quadratic elimination. Thus the two-edit pattern changes the availability of a short translation explanation while preserving exact cancellation throughout the tested cases. Perturbations are counterfactual edits in a single circuit chart.

### An algebraic check of the interaction

Compute the vector space of all quadratic flip formulas satisfying the polar conditions alone, before imposing the sign. The degree-three polar identity is enforced on all fast labels of Hamming weight up to three. On this space, each fast label's sign requirement is a linear equation with right-hand side one. An odd subset of equations whose left sides sum to zero certifies impossibility. The [intervention log](cancellation_geometry_v40_interventions.jsonl) includes these contradictions for the hard linear term on each polar background.

On hard group 68, fast label 1 supplies a particularly small explanation. Every polar-admissible quadratic candidate has zero native sign derivative there. The x14 and x37 contributions act as the same nonzero linear functional on these candidates at that label. Thus either term can change the sign there, but both together cancel modulo two, restoring the obstruction. The full tests establish that either alone works throughout that group. We found at least one such common local obstruction in 8/32 groups on the hard polar background and 28/32 on the other background. The example need not explain all groups in this way.

The two edits need not yield the same formula or act identically at all fast labels. On the hard polar background, the solver's chosen x14 formula also worked unchanged on the x37 edit in 21/32 groups (26/32 on the other background). There is no single fixed inner translation that reindexes the two edits into each other across the entire circuit chart under the constant-derivative-free polar-matrix shift test B(a)w=e14+e37. A natural follow-up is to predict such parity-sensitive coefficient pairs from the admissible-shift space before looking at which groups admit a certificate.

```sh
python cancellation_geometry_v40.py > cancellation_geometry_v40_screen.json
python cancellation_geometry_v40_intervene.py > cancellation_geometry_v40_interventions.jsonl
python cancellation_geometry_v40_witness.py > cancellation_geometry_v40_witness.jsonl
python cancellation_geometry_v40_equivalence.py > cancellation_geometry_v40_equivalence.jsonl
python cancellation_geometry_v40_plot.py
```

[Figure](cancellation_geometry_v40_switch.svg) · [Single-addition and deletion screen](cancellation_geometry_v40_screen.json) · [Matched interventions](cancellation_geometry_v40_interventions.jsonl) · [Local obstruction checks](cancellation_geometry_v40_witness.jsonl) · [Translation equivalence checks](cancellation_geometry_v40_equivalence.jsonl)

## Round 41 — From local cancellations to a promised decision

**Prior work and new question.** Round 39 supplied the product-chain gadget. Rounds 16 and 18 already used certified error bounds. Here we ask how hard it is to decide that every group cancels, and whether a decision algorithm needs to solve that intermediate problem. The counting algorithm used below is due to [Luca Trevisan](https://eccc.weizmann.ac.il/report/2002/069/revision/1/download/). The contribution within this project is the connection to the cancellation chart.

**Construction.** Take a formula with outer assignment a and c clauses, each a disjunction of at most three literals. Remove tautologies and repeated literals. For clause j, let b_i(a) indicate that its ith literal is false. Introduce an initial inner bit u, fresh value bits v_i, and fresh multipliers w_i, separately for each clause. Write v_0=u. Add the following terms modulo two, using v_0 for the final value when the clause is empty:

```
v_last + sum_i w_i (v_i + b_i(a) v_(i-1))
```

Each monomial has degree at most three. For a fixed assignment, summing over the multipliers enforces the recurrences and contributes a factor of two per step. The final value is u times the indicator that the whole clause is false. Summing over u therefore gives zero for a false clause and two for a true clause. If there are s literal occurrences, the signed inner sum for the whole formula is exactly 2^(s+c) for a satisfying assignment and zero otherwise. On a false clause, flipping u and propagating its shift down that clause's chain explicitly reverses all signs. On a surviving assignment, the nonzero signed sum precludes any sign-reversing permutation.

**Consequence for the strategy.** Whether every group cancels in this chart is precisely 3-CNF unsatisfiability. More generally, for explicitly given cubic charts with quadratic inner restrictions, the all-zero question is coNP-complete. The construction gives hardness, and a single outer assignment with nonzero quadratic sum is a polynomially checkable counterexample. This conclusion concerns exact coverage in a supplied chart. One surviving group can change the normalized total by as little as 2^(-n) for n outer variables.

**A decision with a worst-case bound on this family.** The normalized sum (divide by 2^(s+c+n)) is the satisfying fraction. A quantum verifier that applies Hadamards to n inputs, evaluates the formula reversibly, and measures its output has exactly that acceptance probability. With the clause description supplied, Trevisan's disjoint-clause recursion bounds it deterministically. Disjoint clauses on uniform input bits are independent. Multiply their individual satisfaction probabilities until the upper bound is at most epsilon. Otherwise the variables of a maximal disjoint collection meet every clause. Average recursively over assignments to those variables. Each surviving clause loses at least one literal. At width k, each disjoint clause multiplies the upper bound by at most 1-2^(-k), bounding the size of the collection before branching by a function of k and epsilon alone. Depth is at most k, and averaging intervals preserves the width guarantee. At width three and epsilon=1/7 the work is polynomial in formula length. The constants in this bound can be large.

**Checks.** Run `python cancellation_geometry_v41.py`. Across 68 formulas, all 1,350 assignment-level predictions matched the existing quadratic-sum engine; every aggregate matched the independent quantum reference simulator. On 3,000 inputs, 1,000 disjoint triples gave an upper bound below 0.135 in one recursion node. Clauses sharing two positive literals gave [0.75, 0.765625] in nine nodes. The large cases used the supplied clauses and were checked against analytic probabilities.

**Open step.** The check constructs the chart and the verifier from the same clause description. It does not recover that description from an arbitrary circuit. A next test is to discard the supplied clauses, compile a verifier through the ordinary circuit front end, and try to recover a bounded-width description with a checkable normalization and polynomial discovery cost. Success on this verifier family would address discovery for the family only.

## Round 42 — Recovering the predicate from gates

**Question carried over from Round 41.** Can the solver recover the structure that the R41 density algorithm needs when it receives only a gate list and an output wire? For every verifier produced by the R41 builder, yes. Run `python cancellation_geometry_v42.py`. The decision routine calls the existing circuit normalizer, backward cone and R41 rational interval routine. It never calls the verifier builder, phase-chart compiler, or statevector simulator. Those appear only in comparisons.

**What is recovered.** The all-zero initial state is fixed. A first Hadamard on a fresh wire supplies a uniform bit. Reversible classical gates permute basis states, so the output probability equals the fraction of assignments for which the output wire is true. The extractor represents the output as a Boolean graph with two-input AND nodes and negations on edges. It tracks complete truth tables on subexpressions with at most three input wires. Starting at the output, it splits positive conjunctions and converts each small table to clauses by excluding its false rows. This yields a checkable equality of predicates in the extracted coordinates, including the normalization by the number of input assignments. Unused inputs integrate to one. Each R41 clause depends on at most three inputs, each gate building a product writes to a zero target, and the outer accumulator is a positive conjunction. These properties guarantee extraction for the whole R41 family regardless of clause count. The method can also accept other constructions, including a conjunction of two XOR predicates.

**Changing coordinates.** On an unsuccessful first extraction, the solver checks for an initial layer of Hadamards on distinct wires followed by a prefix of reversible gates acting exclusively on that register. Such a permutation preserves the uniform superposition. Omitting it is exact for the decision. The certificate records the omitted gates and uses the wire values after the permutation as its input coordinates. The five-input mixed example requires this second pass, includes a Toffoli, and has independently checked probability 25/32.

**Worst-case cost.** Each live gate creates at most a constant number of graph nodes. Each local table has at most eight rows and every reachable signed edge is processed at most once during extraction. There are at most two passes. Thus the representation, work and certificate size are polynomial in the bit length of the supplied circuit (ordinary dictionary operations suffice). Numerical wire IDs serve as names, without allocating an array indexed by the largest wire. The total decision cost also includes R41's polynomial bound for width three and the fixed interval tolerance of 1/7. A promise decision uses the interval to exclude the opposite promised region. Both endpoints are exact rational numbers in the program.

| 3,000-input circuit | Gates | Graph nodes | Recovered clauses | Certified interval, rounded outward | Promise decision |
| --- | ---: | ---: | ---: | --- | --- |
| Disjoint triples | 15,001 | 6,000 | 1,000 | [0, 0.135] | NO |
| Shared pair | 38,977 | 8,997 | 2,998 | [0.75, 0.765625] | YES |

**Independent checks and boundaries.** On 84 formulas in two layouts, every one of 3,396 truth assignments matched the original predicate after wire renaming, and all 168 circuit probabilities matched the independent statevector reference. The modified layouts rename wires, shuffle Hadamards, exchange Toffoli controls, and introduce clean CNOT copies. Extra controls cover a non-template XOR construction, the reversible input permutation, repeated live Hadamards, and a negated four-input conjunction. The latter two examples return unsupported. The 3,000-input circuits were checked against analytic probabilities. This experiment addresses recovery for this structured verifier family. Later Hadamards that combine amplitudes from different computational paths remain a barrier to using this argument for general BQP circuits.

## Round 43 — Recombination with partial path information

**What changed.** Round 16 used derivative correlations as bounds on cubic phase sums. Round 42 recovered a width-three predicate from reversible verifier gates acting on uniform basis inputs. Here the output depends on relative phase after Hadamard recombination, and a retained workspace can prevent some input pairs from interfering. We recover both the phase predicate and the condition for interference from gates. The Boolean phase/autocorrelation identity is standard ([background](https://arxiv.org/abs/1808.04448)). The restricted gate recognizer and connection to the earlier density algorithm are the additions in this project.

**Recognized family.** The initial state is zero. Distinct Hadamards prepare uniform data. A reversible classical circuit U computes a wire predicate F, an H-X-H on that wire applies Z, and the exact reversed gate sequence uncomputes U. We require the Round 42 direct extractor to express F as width-three CNF in the original data coordinates. Following uncomputation, optional X, CNOT and Toffoli gates can each write a distinct zero workspace bit controlled only by data. These bits persist as a record R(x). Single Hadamards on a subset of the data recombine paths. An affine readout must pull back to a parity exclusively on those recombined wires, optionally complemented. The solver infers that parity mask s. No formula, record, or shift is supplied. A syntactically different inverse can be declined even when it implements the same unitary.

**Derivation.** Immediately before the last Hadamards the state is the equal superposition of data labels x with amplitude sign (-1)^F(x) and workspace R(x). Pulling the output Z parity back through these Hadamards gives the shift X^s. The workspace inner product is the indicator E(x) that R(x) = R(x XOR s). Therefore the output Z expectation, before any final complement, is

```
mean_x E(x) * (-1)^(F(x) XOR F(x XOR s)).
```

Write D for uniform satisfying fraction, F_s(x) = F(x XOR s), and p for the uncomplemented probability of one. Since E is invariant under the shift, D(E AND F) = D(E AND F_s). Expanding the sign gives

```
p = (1 - D(E))/2 + 2 * (D(E AND F) - D(E AND F AND F_s)).
```

The shift negates selected literals in F. Each record bit uses at most two controls, so its equality with its shifted value can be encoded by excluding at most four false assignments with clauses of width at most two. Intersecting those conditions gives E. Each of the three densities uses clauses of width at most three. R41 supplies intervals of width at most 1/32. Rational interval arithmetic gives width at most (1/2 + 2 + 2)/32 = 9/64, sufficient to distinguish the promised alternatives. The gate checks, extraction, and shifted-clause construction take polynomial time, including trying possible H-X-H markers. At fixed width and tolerance all three density calls have polynomial worst-case cost. This proves a decision bound on the recognized family.

**Controls.** Run `python cancellation_geometry_v43.py` from this directory. Across 96 small circuits, exact statevectors agreed with independent enumeration of input pairs and always landed in the certified interval. The controls vary the readout mask, complement, phase, clauses and retained records. The following exact two-input tests all start with uniform data (t,c), use the same readout on t, and differ only in the phase mark or retained record.

| Phase predicate | Retained record | Probability of one |
| --- | --- | ---: |
| Always zero | None | 0 |
| t | None | 1 |
| t | t AND c | 3/4 |
| t | t | 1/2 |

The conditional record distinguishes partners only when c=1. The recognizer also declined a circuit with a missing inverse gate.

**Size check.** Two 3,000-input circuits used 77,945 gates each. The active phase was the conjunction of the first input t with all clauses (a OR b OR x_i) for the other 2,997 tail inputs. The inferred shift flips only t. The interval [0.75, 0.75390625] certified YES and contained the analytic value 3/4 + 2^(-2999). Marking an unused zero wire instead, with the rest of the circuit identical, gave [0, 0] and NO. The large cases use analytic checks. The independent statevector checks are on the small circuits.

**Open question.** This proof reduces one recombination measurement to a single shift of the input labels. Two phase layers separated by Hadamards can bring multiple shifts into the same observable. A next test is to derive the surviving shifts and their signed weights for such a family and account for the cost of combining them.

## Round 44 — Two phase layers with exponentially many formal shifts

**Question carried forward.** R43 used one input pairing inferred from a final parity measurement. Inserting a second phase after a full Hadamard layer can give exponentially many shifts when the observable is expanded backwards. R41 already implemented Trevisan's approximate counting recursion and R42 already recovered a bounded-width predicate from gates. Here we preserve the accepting regions of that recursion to construct a sparse approximation to the quantum state. The approximation is made before evaluating the second phase. The [bounded-width recursion](https://eccc.weizmann.ac.il/report/2002/069/index.html) and elementary Fourier identities are prior tools.

**Input family and claim.** The solver receives gates and an output wire. Distinct Hadamards prepare n uniform data bits. Two reversible classical compute-phase-uncompute blocks, separated by Hadamards on all data bits, implement signs (-1)^F and (-1)^G. Each block uses an H-X-H mark and an exactly reversed classical gate list. Another full Hadamard layer and an affine readout measure a parity of data bits, optionally complemented. The R42 direct extractor must recover F as a CNF of width at most three. G may be any Boolean predicate computed by the supplied reversible classical circuit; its formula width and Fourier spectrum are unrestricted. This family omits R43's optional retained records. For these inputs, the promised decision is deterministic polynomial time, including recognition, discovery, and numerical work.

**Constructive bound.** For a fixed disagreement tolerance delta=1/1024, build a decision tree for an approximation F' to F. If disjoint clauses certify satisfying density at most delta on a restricted subcube, replace the remaining predicate there by false. Otherwise a maximal disjoint collection gives a cover touching all remaining clauses. Branch on its variables and recurse. Each surviving clause loses a literal. At width w the number of disjoint clauses before pruning is bounded by a function of w and log(1/delta), since each contributes a factor at most 1-2^(-w). For fixed width the total number D of queried bits on any path is O(log(1/delta)), with width-dependent constants. The weighted sum of conditional errors on disjoint leaves is at most delta. The tree has at most 2^D leaves. Each true leaf fixing d bits is a subcube indicator with exactly 2^d Walsh coefficients, explicitly given by the products of its d signed one-bit factors. Expanding 1 minus twice the sum of true leaf indicators therefore takes at most O(4^D) coefficient contributions plus the constant. The constants can be very large. The code accumulates and cancels equal labels with exact dyadic arithmetic.

After the middle Hadamards the coefficients are precisely the amplitudes for the approximating phase. F and F' disagree on at most delta of uniform inputs, giving Euclidean state distance at most 2 sqrt(delta). Later unitary gates preserve that distance. The difference in any measurement probability for normalized pure states is bounded by their trace distance, itself at most their Euclidean distance. Thus a radius of 1/16 around the computed probability is sufficient (zero if no pruning occurred). The sparse signed amplitudes b(y) after G come from running G only on represented labels. For output parity mask s the expectation is sum_y b(y)b(y XOR s); output probability is (1 minus that expectation)/2 before any final complement. This avoids expanding the second oracle in shifts. Gate scans are polynomial; every represented label and oracle evaluation is included. For fixed width and tolerance the sparse representation has a size bound independent of n.

**Dense control.** Use n=2+2m and read out the first wire. F is (x0 AND x1) OR (all remaining bits are one), expressed by the two width-two clauses per tail variable in the script. All data inputs affect F. Use G(y) = y0 times (y1 plus the sum of the m disjoint tail products y2*y3, y4*y5, ...) over GF(2). Optionally add y0 to complement the decision. Flipping y0 gives a derivative sign whose Walsh expansion has exactly 4^m nonzero terms: each tail pair contributes four coefficients of magnitude 1/2; the linear term translates the spectrum. In the backwards observable these terms give distinct shifts across the middle Hadamards. With F replaced by x0 AND x1, only four intermediate amplitudes remain. On those four labels G cancels the relative minus sign, yielding a deterministic zero, or one with the optional linear term. The actual F differs from that ideal on fraction 3/2^n of inputs. By projecting the state error onto the ideal circuit's wrong output, its wrong-outcome probability is at most 12/2^n. This is an independent analytic check for the large cases.

| Inputs | Formal shifts | Retained intermediate amplitudes | NO interval | YES interval |
| ---: | ---: | ---: | --- | --- |
| 6 | 2^4 | 64 (exact) | [5/64, 5/64] | [59/64, 59/64] |
| 14 | 2^12 | 4 | [0, 1/16] | [15/16, 1] |
| 34 | 2^32 | 4 | [0, 1/16] | [15/16, 1] |
| 130 | 2^128 | 4 | [0, 1/16] | [15/16, 1] |
| 1,026 | 2^1024 | 4 | [0, 1/16] | [15/16, 1] |

**Verification.** Run `python cancellation_geometry_v44.py`. On 80 small random gate lists the interval was exact and matched the existing statevector reference. On the 14-input control where pruning does occur, a separate full Walsh transform gives probabilities 95/262144 and 262049/262144. The largest circuits have 43,024 and 43,026 gates. The four-amplitude result is specific to this constructed family. Its rare exception becomes less important with size.

**Obstacle to generalization.** A first phase given by the parity of m disjoint products has all 4^m intermediate amplitudes of equal magnitude. Any K labels carry only K/4^m of its probability mass. Even the best normalized state on those labels has squared overlap at most K/4^m. This rules out retaining a few individual amplitudes as a general state approximation. It does not make the output decision hard: a quadratic phase has other compact descriptions. The script checks the flat spectra for one through six pairs and confirms that the first-phase recognizer declines the six-input gate control. A further experiment would need to preserve a compact signed description through a second phase even on broad, nonuniform spectra.

## Round 45 — Exact interference across a dense, nonuniform spectrum

**Question from R44.** Can the solver keep a rule for many intermediate amplitudes when their spread prevents sparse state approximation? This experiment uses the same two marked, uncomputed phase blocks and parity readout as R44. It changes the hypothesis. The first phase can now be cubic and the second phase must have a quadratic derivative along the actual output shift. The implementation tracks degree at most four at each classical wire inside each oracle. Every cubic second phase passes the derivative test if its gate representation meets that tracking limit. This is a separate sufficient family. R44 also covered arbitrary second predicates with a different restriction on the first phase.

**Prior tools.** The polynomial coordinate-cover search and quadratic signed-sum evaluator come from R28 and R17. A quadratic phase on an affine subspace describes a stabilizer state, and sums of such states and their pairwise overlaps are established simulation tools ([Bravyi et al.](https://arxiv.org/abs/1808.00128)). This round identifies a sufficient condition from the raw gates for this particular two-phase readout and constructs a broad-spectrum test where the retained quadratic components interfere.

**Algorithm.** Pull the affine readout back to a mask s and an optional final bit flip. Write the two recovered phase predicates as F and G. For the uncompensated readout, the Z expectation is
```
2^(-2n) sum_{x,z,y} (-1)^[F(x)+F(z)+y.(x+z)+s.z+G(y)+G(y+s)].
```
This follows by expanding the middle Walsh amplitudes at y and y+s. If fixing k data bits makes F quadratic, the state before the middle Hadamards is specified by 2^k conditional quadratic phases. After Hadamards, each component still has a compact quadratic description. To evaluate the measurement, independently fix the k coordinates of x and z. The joint phase in each of the 4^k resulting sums is quadratic whenever the Boolean derivative of G along s has degree at most two. R17's exact integer Gauss sum evaluates the contributions, including interference between different components. Combine the results with the indicated power-of-two normalization; the final probability is (1 minus the expectation)/2, before any readout complement.

**Discovery and time bound.** The parser shares the layout checks with R44. Classical reversible gates propagate exact Boolean algebraic normal forms, rejecting a live calculation here if a computed wire exceeds degree four. Multiplying two stored ANFs costs polynomial time in the gate list dimension at this fixed degree; even transient products have bounded degree. The R28 greedy cover (zero search-node budget) hits all cubic monomials of F. We take the smaller of that cover and the union of a maximal disjoint collection of cubic terms. The latter is a feasible cover and uses at most three times the minimum number of coordinates. The end-to-end cost is 4^k times a polynomial in the gate description length L, where k is the size actually selected. A minimum coordinate cover of size O(log L) therefore suffices for polynomial time. With disjoint cubic terms this algorithm uses 4, 16, 64, 256 sums for one through four terms; the exponent is a limitation of this procedure.

**Control with unequal weights on every label.** Write n=2m+1 and divide the input into a selector t and two m-bit registers x and y. Over GF(2), the first phase is
```
Q0(x,y) = sum_i x_i y_i
Q1(x,y) = sum_(i<m) (x_i+x_m)(y_i+y_m)
F(t,x,y) = Q0 + t*(Q0+Q1).
```
The normalized Walsh transform u of the first branch has magnitude 2^(-m) everywhere. The transform v of the second has magnitude 2^(1-m) when the two dual register parities are even, and vanishes elsewhere. To see this, change coordinates to x_i+x_m and y_i+y_m for i<m. The last two coordinates become free and summing over them imposes the two parity conditions. For each dual selector T and dual label pair, the combined amplitude is (u+(-1)^T v)/2. Thus every one of the 2^n amplitudes is nonzero. One eighth of labels have nine times the probability of each of the remaining labels. The heaviest K labels carry at most 9K/(2*2^n) of the total mass.

**Output control and analytic check.** Read out the selector following the final Hadamards. Let E be the condition that both dual register parities are even. With G=T*E, pairing T=0 with T=1 gives Z expectation equal to one half the sum of (u^2-v^2) times (-1)^E over dual register labels. The distribution u^2 is uniform; v^2 is uniform on the quarter satisfying E. This gives expectation 3/4. Omitting G gives expectation zero. Adding T to G changes the sign. Hence the probabilities 1/2, 1/8 and 7/8 are independently known at every tested size.

| Data qubits | Nonzero intermediate amplitudes | Recovered selector bits | Exact quadratic sums per circuit | Output probabilities (off / on / flipped) |
| ---: | ---: | ---: | ---: | --- |
| 5 | 32 | 1 | 4 | 1/2, 1/8, 7/8 |
| 9 | 512 | 1 | 4 | 1/2, 1/8, 7/8 |
| 33 | 2^33 | 1 | 4 | 1/2, 1/8, 7/8 |
| 129 | 2^129 | 1 | 4 | 1/2, 1/8, 7/8 |
| 257 | 2^257 | 1 | 4 | 1/2, 1/8, 7/8 |

**Reproduction and boundaries.** Run `python cancellation_geometry_v45.py`. The independent statevector matched 75 random gate lists and the six structured circuits at 5 and 9 data qubits. Independent full Walsh transforms verified the two amplitude magnitudes and their multiplicities at those two sizes. The larger cases use the analytic check. Tests include a wire renaming, disjoint cubic controls, and a quartic second phase that passes or fails depending on the output shift. The R44 regression suite also passed after separating the shared circuit layout reader from its first-phase extractor.

**Open step.** Basis-dependent coordinate covers can overstate the number of conditional quadratic components. Prior rounds already searched for hidden quadratic subspaces. A next experiment would hide this control's selector by a reversible linear change of data coordinates, compare direct coordinate discovery against those prior subspace methods, and count the cost of finding and using the transformed coordinates in this two-phase decision.

## Round 46 — Recovering a selector hidden across many wires

**Question from R45.** Can we find a single parity that reduces a cubic first phase to two quadratic branches, using only the gates of a scrambled two-phase circuit? R17 already recovered some hidden quadratic subspaces from contraction ranks. R22 already proposed parity cuts from rank-two contractions and implemented exact affine restrictions. R45 already evaluated a parity readout when branches were identified in physical coordinates. This round compares those methods and adds a complete single-parity test, then uses the discovered cut in the full readout calculation.

**Why seven checks suffice.** Use the square-free algebraic normal form of a genuinely cubic Boolean phase F, and pick any monomial abc with coefficient one. Let L be a nonzero linear parity for which both restrictions L=0,1 of F have degree at most two. In coordinates with L as one axis we can write F=Q0+L(Q0+Q1), with Q0 and Q1 quadratic or lower. In the Boolean polynomial ring L squared equals L. Thus L*F=L*Q1 has degree at most three, also after undoing the linear coordinate change. Its quartic coefficient on {a,b,c,j} must vanish. For each outside variable j this forces, in GF(2),

```
L_j = L_a F_bcj + L_b F_acj + L_c F_abj .
```

The three coefficients on the anchor determine every other coefficient of L. All three zero would give the zero mask. For each of the seven other seeds, construct the mask and check both restrictions with R22's hyperplane substitution. The necessary condition generates every possible solution and explicit substitution rejects spurious candidates. Checking just the cubic terms is sufficient because affine substitution never raises a lower-degree term to cubic. The algorithm returns every valid nonzero mask or certifies that none exists. A purely quadratic input bypasses the search and needs one sum. The seven-check bound is specific to a single parity in a cubic.

**Decision and cost.** The search reads F alone. The final probability uses both phase oracles and the actual readout. Substitute L(x)=0 or 1 and independently L(z)=0 or 1 directly into the R45 joint phase, including the Fourier cross terms and the readout shift. Each of the four restricted sums is quadratic under the R45 readout-derivative condition. Correct for the eliminated coordinates and use the original normalization. Input extraction uses the same verified two-phase layout and bounded-degree gate propagation as R45. Anchor completion takes O(n) coefficient lookups per seed. Substituting a dense parity into a list of O(n^3) cubic monomials costs at most O(n^4) monomial updates per branch. Matrix construction, exact Gaussian elimination and integer arithmetic also have polynomial bit cost. This proves a deterministic polynomial bound for the recognized single-parity family, counting discovery. It makes no assumption that an arbitrary BQP circuit admits this description.

**Blind control.** For each of 15 fixed random invertible binary matrices A, compile F(Ax) and G(A^(-T)y) into shuffled monomial gate lists. No change-of-basis gates, seed or matrix are passed to the solver. The dense dual transformation ensures physical equivalence: the first transform at y has the original amplitude at A^(-T)y. The parity recovering the original measurement after the final Hadamards is A^T s. In R45's matched controls that readout parity happens to equal the planted selector. To rule out that shortcut, the selector function receives the first phase alone, and six extra circuits replace the readout by a different single-wire mask. The solver finds the same selector and its revised probability matches the statevector.

![Coordinate-cover lower bounds, selected wire counts and recovered parity counts](cancellation_geometry_v46_selectors.svg)

Three dots per size in each series represent three independently scrambled versions. Lines connect medians. The coordinate lower bound counts disjoint cubic terms, each of which requires a different wire in a coordinate cover. R45's greedy method gives a feasible cover, which can be larger. These counts describe the expense of that specific branching method, not an intrinsic lower bound for the decision problem.

| Data bits | Wires in recovered parity | Lower bound on coordinate cover | R45 selected wires | Verified parity cuts needed |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 2–4 | 1 | 2 | 1 |
| 9 | 3–6 | 1–2 | 3–4 | 1 |
| 17 | 9–12 | 4–5 | 7–9 | 1 |
| 25 | 10–16 | 7–8 | 10–13 | 1 |
| 33 | 16–19 | 9–11 | 16–21 | 1 |

**Results.** All 30 matched promised decisions returned exactly 1/8 or 7/8 in four quadratic sums. On the 33-bit case with a 19-wire hidden parity, any coordinate cover needs at least 11 wires; independently enumerating both copies of even a minimum-size cover would take at least 4^11 = 4,194,304 sums. That comparison follows from the certified packing lower bound and the R45 enumeration rule; the large coordinate enumeration was not run. The single-parity solver did run. On this case the two decisions together took about 1.3 seconds in one local run, from raw gate lists through the answers, excluding fixture generation and separate comparisons. The flipped circuit contained 27,691 gates. Timing is machine-dependent.

**Comparison and checks.** On all 15 matched first phases, R17 recovered the correct hyperplane and R22 ranked the exact selector first. No claim of a new empirical success over those approaches on these fixtures. Completeness is the difference: for a single cubic monomial on six variables, the R17 rank procedure did not verify a hyperplane; the seven-seed method recovered all seven working parities. A control with two disjoint cubic monomials has no single-parity solution and was declined. All selector sets on 100 other small cubic inputs matched exhaustive search over every nonzero mask. Statevectors independently checked the 12 promised decisions at 5 and 9 bits and all six changed readouts. The larger decisions were checked against the invariant R45 analytic probabilities. Run `python cancellation_geometry_v46.py` for all controls and local timings.

**Open step.** When no single parity suffices, a pair of parities may jointly reduce the phase to quadratic. R22 and R26 already explored multiple cuts and R17 searched for low-codimension spaces. A separate question is whether there is a complete, efficient discovery test for such pairs without enumerating exponentially many masks, followed by an end-to-end two-phase decision bound.

## Round 47 — Finding parities that only work together

**Question.** Given a Boolean cubic F, find up to two independent linear parities such that fixing both makes F quadratic on every resulting coset, or determine that none exist. R17 used rank separation to recover hidden spaces; R22 already enumerated small contraction row spaces and scored pairs among its top ten proposals. R46 provided a complete test for one parity. R47 selects a bounded set of probes for which the combined R22/R46 primitives give a complete two-parity existence test. It returns a working basis, not a list of every basis. This is a result within this project, with no literature-priority claim.

**The key linear-algebra argument.** Let T be the alternating third derivative of F on the binary vector space V. A common direction space W works on all its affine cosets exactly when T vanishes on triples from W. For nonzero T, take the three axes of a nonzero cubic coefficient. On their span U the trilinear form is a volume form. Every nonzero a in U therefore gives a nonzero alternating bilinear form B=T(a,.,.). If a codimension-two W exists, dimension counting forces some nonzero a in U intersect W. For this a, B vanishes on W times W, so its rank is at most four (in coordinates extending a basis for W its W-by-W block is zero).

There is a usable parity in the row space of B. Otherwise that row space would intersect the annihilator of W only at zero. As the row space is the annihilator of the radical of B, this would give W + radical(B) = V. Bilinearity and B restricted to W times W equal to zero would then imply B=0, contradicting the choice of probe. Thus some nonzero row-space covector annihilates W. Its kernel contains W, leaving a cut of codimension at most one inside that kernel. R46 finds the second parity if one is needed. The cubic coefficients on parallel affine cosets are identical, so this choice works on both values of the first parity. We lift the second covector using the nonpivot coordinates. Searching lower budgets first returns the minimum number of cuts within the stated budget.

There are seven nonzero probes and at most fifteen nonzero covectors from each rank-at-most-four row space. Up to 105 first choices suffice. Against each we run the seven-seed R46 test. All operations for fixed budget are polynomial in the phase description. Rejection after the complete search excludes every pair in this representation.

**More than two.** The implementation accepts a budget k. Select k+1 independent directions modulo the radical of T when possible, using elimination on their contraction matrices. Every nonzero probe in their span has nonzero contraction, and the span must meet any codimension-at-most-k W. A good contraction has rank at most 2k and yields a first cut by the same argument. If the contraction map has rank r at most k, the whole cubic tensor already factors through r essential coordinates. A nonzero row of a contraction vanishes on its radical. Cutting by that row reduces the essential dimension by at least one. The recursion is therefore complete, including this degenerate case. Its branching at level k is at most (2^(k+1)-1)(2^(2k)-1), giving a total time bound 2^O(k²) times a polynomial in the input length. The bound concerns parities that make an explicit cubic quadratic. It gives polynomial time for fixed k, and also for k=O(sqrt(log L)) with input length L. No claim bounds k this way for all circuits. Controls with one through four disjoint cubic monomials succeeded at budgets one through four and rejected each next-smaller budget.

**Decision entry points.** The R45 two-phase solver uses 4^k quadratic sums, covering independent parity choices on its two copies of the input. It retains the R45 gate and readout-derivative conditions. A separate entry point uses the project's ordinary decision-polynomial compiler directly on H/X/CNOT/Toffoli circuits. It sums over 2^k cosets of the compiled phase and applies the compiler's exact Hadamard normalization. An exhausted budget signals that the compiled phase needs more selectors. It assigns no circuit probability in that case.

**Scrambled controls.** Build two R45 broad-spectrum blocks in independent variables, scramble their concatenated data by a dense invertible binary map, and compile shuffled phase monomials without supplying the map to the solver. The measured parity flips both dual selector bits T1 and T2. Write Ai for the first dual register's parity and Ei for the condition that both dual register parities are even in block i. The original second phase is T1 E1 + T2 E2. An added cross-block term T1 A1 A2 couples the blocks. For each individual block, the signed overlap weighted by (-1)^Ei sums to 3/4, with weight 1/4 on Ai=1 (as in R45's uniform versus parity-restricted Fourier distributions). The uncoupled Z expectation is (3/4)^2. The cross term changes it by minus twice (1/4)^2, giving 7/16. Adding T1 complements the output. These provide the independent predictions below.

| Second phase | Exact probability of one | Promised decision |
| --- | ---: | --- |
| Separate block phases | 7/32 | NO |
| Add cross-block term | 9/32 | NO |
| Add cross-block term and linear complement | 23/32 | YES |

Two scrambles each at 6, 10, 18 and 26 qubits gave eight first phases. Every first phase failed the complete one-parity test and passed at two. All 24 circuit probabilities were exact with 16 quadratic sums per circuit. The small 6- and 10-qubit cases (12 decisions) also matched statevectors. Between 15 and 51 distinct first candidates were generated on these examples. The R22 top-ten joint search also found a working pair on all eight. The R17 rank procedure did not verify a space on any. A further nine-qubit control required three selectors and its 64-sum probability of 1/2 matched the statevector.

**Independent and archival checks.** On 50 small cubic phases an independent oracle enumerated dual planes and checked triples in their annihilators. It agreed on all 35 positive and 15 negative instances. On 64 small random general-compiler circuits, 20 needed zero parities, 17 needed one, 11 needed exactly two, and 16 exceeded two. All 48 returned probabilities matched independent statevectors. These are reproducibility controls, not a representative sample of BQP.

The five archived R28 recipes (912, 914, 1612, 1613, 1402) all exceeded two on the raw decision polynomial. They also exceeded two on the earlier preprocessed residual phases of dimensions 42, 54, 64, 64 and 16, respectively. This excludes an exact two-parity quadratic decomposition for those specific phases, not efficient decisions via other representations or approximation.

Run `python cancellation_geometry_v47.py` for controls, comparison counts and archive results. A next question tied to the general decision goal is whether an *approximate* conditional quadratic description can be certified on these hard residuals. For this application a certificate must bound error after the circuit's normalization, rather than simply count unmatched polynomial coefficients.

## Round 48 — Can the signed remainder be small enough?

**Question.** R47 proved that no pair of parities makes any of the five archived residual phases exactly quadratic. R16/R18 had already certified decisions on several of these circuits, and R34 computed all five residual gaps exactly. This round tests whether two parities can support a decision certificate with genuinely unresolved contributions. It compares the same remainder bound with and without the pair and the same pair with and without the quadratic approximation.

**Selection and normalization.** Reconstruct the five R28 residuals with their circuit normalization D, including the powers of two and signed factor from earlier reductions. For a residual F the acceptance probability is (1-G(F)/D)/2, with G the signed sum. R22's contraction proposals and R16's high-incidence axes supply up to 16 masks. Among their distinct pairs, minimize the number of remaining cubic monomials, breaking ties by total parity weight and mask order. The four affine restrictions share their cubic terms. No reference result is used to select the pair or construct certificates. Each cell's surrogate Q retains all terms of degree at most two.

**Signed correction identity.** Order the remaining cubic monomials within a cell by their integer mask. Starting at Q, insert each monomial m into the current prefix P. Only the assignments with all three bits of m equal to one change sign. Exactly,
```
G(P + m) - G(P) = -2 G(P restricted to those three bits equal to one).
```
The gap on the right sums over the remaining free bits. Thus the cell gap is its exact quadratic Gauss sum plus a sum of signed correction intervals. Add all four cell gaps before mapping back to probability. This accounts for signed contributions rather than assigning an unsigned error per cubic coefficient.

**Certificate.** Each correction starts with R21 exact elimination of quadratic directions and exact quadratic or zero checks. A baseline uses the R16 two-direction bound on the remainder, with optional R34 exact tables. The stronger option performs signed table contractions while all touched variables fit in the chosen cap. When a contraction must split, take absolute values of the surviving factors. For nonnegative groups depending on the eliminated bit x, the sum over x of their product is bounded by summing one group and multiplying by the separate maxima of the remaining groups. This gives a rigorous magnitude bound on the unfinished signed sum, intersected with R16's bound. A width of eight limits an individual product table to 256 entries; width is not a count of all work. This bounding step uses the established [mini-bucket approach of Dechter and Rish](https://ics.uci.edu/~dechter/publications/r62.pdf). The probability intervals use exact integers and fractions throughout.

| Archived seed | Quadratic proxy | Pair plus corrections, width 8 | Unresolved signed corrections | Independent reference p |
| ---: | ---: | ---: | ---: | ---: |
| 912 | 3/8 | [0, 1] | 19 | 41/256 |
| 914 | 27/64 | [0, 1] | 37 | 119/512 |
| 1612 | 0 | [45/512, 131/512] | 2 | 31/256 |
| 1613 | 7/16 | [0, 1] | 20 | 1053/8192 |
| 1402 | 1/4 | [1/4, 1/4] | 0 | 1/4 |

**What mattered on 1612.** With no pair the width-eight correction enclosure was [0,1]. Applying the same pair and width-eight bounds directly to the four full phases gave [15/256,97/256]. That already certifies NO under the promise. Introducing the quadratic surrogate and signed corrections tightened the interval to [45/512,131/512], entirely below 1/3. Two of 116 correction gaps remained unresolved. The R16 magnitude bound plus affordable width-eight exact correction tables had also left two gaps unresolved, but gave [0,1]. The surrogate by itself predicts zero. Its observed error is below 1/6, while the width-eight certificate establishes a decision without certifying that particular absolute error tolerance. This seed was constructed with an independent pair of fair control bits, giving an elementary circuit-specific upper bound of 1/4, and earlier rounds had already certified it by other methods. The new evidence concerns what information the preprocessed residual retains.

**Cost and selection controls.** At width 12 the paired calculation closed 914 and 1612 exactly. The unpaired width-12 calculation closed 912 exactly, whereas the paired certificate on 912 was [0,395/512]. On 1613 both alternatives still gave [0,1]. On 1402 the no-pair and paired versions both closed exactly without the table bound. Larger exact contractions can recover the archived answers; that does not establish a cheap approximation. A post hoc comparison using the reference solely for scoring found candidate proxies within strictly 1/6 on 5/91 pairs for 912, 2/105 for 914, 53/91 for 1612, 5/45 for 1613, and 55/55 for 1402. These counts concern the generated shortlist. They certify neither accuracy of an individual proxy nor impossibility for other pairs.

**Reproduction.** Run `python cancellation_geometry_v48.py > cancellation_geometry_v48_results.jsonl` in the research directory. The [full results](cancellation_geometry_v48_results.jsonl) include baseline widths, unresolved counts, direct bounds, and exact-refinement counters. All archive intervals were checked against independent statevectors after selection and certification. The code also checked the enclosures on 60 random small phases against exhaustive signed sums.

**Limit.** This supplies a non-exact certificate on one archived case and an exact control on another at width eight. It does not bound the table width required on arbitrary inputs. For the three inconclusive cases the independent magnitude bounds permit large errors of either sign. A distinct next test is to combine related unresolved corrections before taking their magnitudes, checking whether cancellation between corrections survives normalization.

## Round 49 — Do the twenty unresolved corrections cancel?

**Question from R48.** Seed 1613 had 20 unresolved signed corrections at table width eight. Their separate bounds allowed every output probability. This test retains the same residual, normalization, pair of parities, order of cubic insertions, and cap of 256 entries per product table. The comparisons distinguish grouping contributions from spending additional work to tighten the contributions separately.

**Grouping test.** The four parity cells have identical cubic coefficients, so their corrections line up by inserted monomial. An unresolved correction appears at 11 insertion positions; nine positions have two unresolved cells. For each position we bound pairs of cell gaps jointly by summing over an extra bit t in the phase H0 + t(H0+H1). A second selector gives the analogous four-cell identity, with the mixed coefficient equal to the XOR of the four phases. The common origin of the cell polynomials keeps these interpolants cubic on this input. Each joint table is capped at the same eight bits, including selectors. We intersect the ordinary interval with all three two-pair partitions and the four-cell interval. R20 had previously reused or cancelled equivalent residual states. Here the selector sum can combine distinct phases without claiming they are equivalent.

The grouping tightened the bounds at insertion positions 24 and 28 (zero-based). Before intersecting with [0,1], the overall interval width shrank by 6.09%. Both the separate and grouped physically admissible intervals were [0,1]. This rules out a decision by this particular grouping and bound; it does not exhaust all partitions of the twenty corrections.

**Diagnostic, separate from certification.** Widening the tables for an exact after-the-fact check gave a total absolute contribution of 137/8192 (1.6724 percentage points) and a signed total of +9/8192 (0.1099 percentage points). Roughly 93.4% of the absolute mass cancels when all twenty are added. Combining just matching insertion positions leaves absolute mass 89/8192. Even if their signs had all agreed, 137/8192 would have been easily small enough relative to the already fixed probability contribution 261/2048. The narrow true mass was not supplied to the width-eight certificate.

**Separate-correction control.** For each open correction, exactly eliminate quadratic directions as in R21/R48. Fix the live bit appearing in the most cubic monomials to zero and one, recursively bound the resulting gaps, then intersect their summed interval with the parent interval. This is a reuse of earlier branch refinement inside an R48 correction. The decision does not require the cross-cell grouping. Extra splits purchase more work while keeping each bounded-elimination table at 256 entries or fewer.

| Maximum additional split depth | Correction-tree nodes visited | Original terms still open | Certified probability interval (rounded outward) |
| ---: | ---: | ---: | --- |
| 0 | 20 | 20 | [0, 1] |
| 1 | 60 | 17 | [0, 1] |
| 2 | 128 | 14 | [0, 0.7842] |
| 3 | 222 | 12 | [0, 0.3809] |
| 4 | 298 | 5 | [0, 0.2690] |
| 5 | 344 | 3 | [0.0563, 0.2010] |
| 6 | 394 | 2 | [0.0971, 0.1606] |

Counts cover the twenty correction subtrees for the named depth, excluding shared setup, the separate grouping experiment and post hoc verification. They do not imply equal total computation at different depths. At depth three the upper endpoint 195/512 excludes the promised YES regime. At depth four the upper endpoint 2203/8192 is below 1/3, and at depth five it is below the construction's simple 1/4 upper bound. The exact depth-six bounds are 199/2048 and 1315/8192. Independent statevector probability: 1053/8192. This is a comparison of residual certificates for an already solved circuit. It supplies no general depth or runtime bound.

![Seed 1613 certified intervals](cancellation_geometry_v49_intervals.svg)

**Reproduction.** Run `python cancellation_geometry_v49.py > cancellation_geometry_v49_results.json`. The [result file](cancellation_geometry_v49_results.json) gives pre-clipping intervals, work counts, the twenty independent exact diagnostic values and the reference check. Forty small random truth-table controls checked the joint-phase identities and interval containment. The depth-limited estimates on 1613 were computed before exact correction values were obtained.

## Round 50 — A work bound before opening refinement branches

**Question from R49.** Can circuit structure guarantee how much work will suffice before starting the refinement? R49's adaptive tree on 1613 was measured afterwards. R50 changes the refinement schedule to one with a checkable upper bound. R34 already evaluated exact integer tables; R37 already supplied min-fill orders. The conditioning principle is established [w-cutset conditioning (Bidyuk and Dechter)](https://www.ics.uci.edu/~dechter/publications/r113.pdf). This round applies it to signed corrections, independently verifies each schedule, and combines the schedules with the decision's promise gap to bound how much of the forest must be evaluated.

**Certificate for each open correction.** Use the same R48 setup at width eight. For an open correction, perform its exact R21 preprocessing, recording the scale, then build the graph of which variables occur together in a factor. When the elimination order needs too many variables in one product table, select a bit that appears across oversized scopes and will be fixed before contraction. Recompute the order and repeat until the cap holds. The planner is greedy and claims no minimal cutset. It uses polynomial work in the explicit phase size: at most n re-plans on shrinking graphs, using R37's min-fill heuristic. It never evaluates a cut assignment in order to select the bits.

For a cut C, erase its coordinates from **every factor scope**, even factors that will actually vanish or cancel on some assignments. This supergraph covers all 2^|C| assignments. If the resulting elimination scopes are B_i, at most 2^|C| terminal contractions and 2^|C| times the sum of 2^|B_i| product-table entries suffice for the entire correction. A separate verifier recomputes the scopes by explicitly merging factor sets, independent of the planner's graph-fill implementation. Integers, including arithmetic promoted beyond 64 bits, use the exact R34 routine. The entry metric counts the size of one product table per elimination step as instrumented in R34; the number of factor multiplications, bit-operation costs, and elapsed time are different metrics. Free-variable steps and sign cancellations can reduce the recorded entries.

**Decision-specific bound.** After the initial root enclosures, order the open corrections by the width of their current interval divided by their forecast product entries. Close a prefix exactly. The remaining uncertainty in acceptance probability is at most the sum of the remaining gap-interval widths divided by the absolute circuit normalization. That width is already known before solving the prefix. Once it is strictly below 1/3 the interval cannot meet both promised regions [0,1/3] and [2/3,1], regardless of the exact values found. The cost of that prefix therefore bounds the refinement work needed for a promised decision. If the initial enclosure already decides the promise, the additional cost is zero. Execution may stop earlier when the actual values exclude one promised region. These bounds start **after** R48 candidate selection, preprocessing, initial intervals and symbolic planning; those steps still cost work. The 1613 forecast does not purport to predict the old R49 tree's 394 visited nodes.

| Seed | Open corrections | Decision leaf limit | Actual leaves | Product-entry limit | Actual product entries |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 912 | 19 | 92 | 78 | 177,976 | 142,896 |
| 914 | 37 | 122 | 104 | 158,604 | 118,264 |
| 1612 | 2 | 0 | 0 | 0 | 0 |
| 1613 | 20 | 588 | 588 | 972,320 | 856,832 |
| 1402 | 0 | 0 | 0 | 0 | 0 |

For 1613 the prefix comprises 16 of 20 open corrections. The predicted remaining interval width is 33/128. Execution gave [0,1053/4096], certifying NO even without invoking the promise. Fully resolving the correction forest would use 614 leaves, with 1,024,152 entries allowed and 897,460 observed. A second plan applied directly to the whole preprocessed residual gave a smaller certified ceiling of 256 leaves and 730,624 entries for the **exact** probability. It actually used 256 leaves and 702,510 entries. This comparison counts the planned contractions only. It gives an instance where planning itself reveals a reason to skip the correction decomposition. On 914 the direction reverses: the direct exact ceiling is 390,400 entries compared with 158,604 for the correction decision.

**Scope and controls.** A separate entry point starts from the ordinary circuit-to-cubic compiler and certifies the whole phase directly, independent of the correction pipeline. With n live variables, cut size k and verified scope width w, its contractions cost at most n times 2^(k+w) product entries, with additional polynomial factors for factor processing, exact integer arithmetic and discovery. For polynomial-size compiled phases, k+w=O(log L) suffices for polynomial time in compact circuit length L. There is no universal guarantee on that sum. At width eight, consecutive local cubic triples on a path need no cut. A quadratic containing all variable pairs gives a clique and needs n-8 fixed coordinates in *this table method* for n at least eight. At 32 variables that schedule has 16,777,216 leaves. The project's quadratic Gauss sum handles the same clique in polynomial time by a different representation. These are planning controls, not lower bounds for the quantum decision problem.

**Reproduction.** Run `python cancellation_geometry_v50.py > cancellation_geometry_v50_results.jsonl`. The [results](cancellation_geometry_v50_results.jsonl) include the actual cuts, orders, normalization and starting intervals for the open corrections. All five archive decisions contained the independent statevector answer; finishing the forest and running the direct plan both reproduced it exactly. Ninety small Boolean phases matched exhaustive truth tables, and an intentionally corrupted work budget failed verification. A separate 32 small gate lists and 12 deeper ones all matched their statevectors. The deeper controls required two or four leaves. None of these comparisons used an exact reference probability to select a plan or set a bound.

## Round 51 — Discovering hidden blocks before pricing a contraction

**Question from R50.** A certificate can price a known representation. Can we discover a better representation from the gates when the visible graph is too dense? R25–R27 already searched for hidden constraint coordinates, with heuristics for parts of discovery. Here we recover direct-sum components of the cubic tensor by an established linear-algebra method, then apply the R50 cost verifier to the *entire* rewritten phase. The center algebra and its correspondence with direct-sum decompositions are prior work ([Huang et al., Centers of multilinear forms and applications](https://arxiv.org/abs/2110.07915)). This is an application and test, without a claim of priority for the decomposition method.

**What the solver sees.** The positive controls supply a gate list and output wire. The circuit prepares uniform data, computes a Boolean sign with a clean reversible oracle, applies the mark and uncomputes, performs a full Hadamard layer, and tests for an all-zero measurement (optionally complemented). The recognizer checks this specific layout, including the zero-test suffix and gate reversal. R45 extracts the predicate from the gates; no coordinate map or block list is passed to the solver. For a cubic F on n bits, the all-zero probability is (G(F)/2^n)^2. The separate archive tests start from the previous signed residual and its circuit normalization.

**Discovery cost and certificate.** For the alternating third derivative T of F, check nondegeneracy by independence of the n contraction matrices. Solve for all matrices A such that T(Ax,y,z)=T(x,Ay,z)=T(x,y,Az). In each alternating slice M this gives A-transpose M = M A. There are n² unknown binary entries and n times binomial(n,2) scalar equations. Because the center is commutative for a nondegenerate trilinear form, A -> A²+A is linear over GF(2). Its kernel is exactly the set of central idempotents. Split the space into image and kernel for each projector in a basis of this kernel. Every central idempotent is a linear combination of those basis matrices, so the joint eigenspaces give all indecomposable direct summands. A nonsplit block here is an obstruction only to direct-sum decomposition of the cubic tensor over GF(2).

The implementation independently checks that the columns form a basis and that all rewritten cubic monomials lie inside blocks. It recovers every lower-degree term by Boolean interpolation on basis assignments of weight at most three. In particular, any surviving quadratic cross-block interactions are included. On the planted class of independent triple products the center has one scalar choice per triple: mixed components of a central matrix vanish by testing arguments in different triples, and a matrix central for a three-dimensional volume form sends every vector into its own span. Thus all blocks are discoverable in polynomial time, including after an arbitrary invertible binary change of coordinates. For blocks of at most d bits linked by quadratic terms in a forest, eliminate whole leaf blocks first. Each product table touches at most two blocks and has at most 2^(2d) entries. The code verifies the concrete order and falls back to ordinary cutset planning if the forest test or width cap fails. Thus discovery and evaluation are polynomial for the stated fixed-d family. The center solve itself is polynomial but can dominate the small final contractions.

**Positive controls.** The unscrambled phase is a sum of disjoint triples a_i b_i c_i plus links c_i a_(i+1) between consecutive triples. Each of two fixed random linear scrambles per size is compiled as visible monomial gates; no inverse scramble is provided. A separate analytic check follows by retaining the previous c-bit: the one-block signed transfer matrix has rows (4,2) and (0,2). With initial c=0 the gap after m blocks is 2*4^m - 2^m. All twelve circuit probabilities matched this formula, and the four circuits at 6 and 9 data bits also matched the independent quantum statevector.

| Data bits | Original width-eight plan, terminal contractions | Recovered plan, terminal contractions | Largest table in either recovered run |
| ---: | ---: | ---: | ---: |
| 6 | 1 | 1 | 32 entries |
| 9 | 2 | 1 | 32 entries |
| 12 | 16 | 1 | 64 entries |
| 18 | 1,024 | 1 | 32 entries |
| 24 | 65,536 | 1 | 64 entries |
| 30 | 4,194,304 | 1 | 64 entries |

For every tested size from 9 upwards the visible primal graph was a clique in both trials. At the 256-entry cap, any coordinate cutset for such a clique must fix at least n-8 bits. The large raw counts are certified schedules, not runs of millions of contractions. The 30-bit transformed runs actually used 250 and 414 product-table entries in total, exclusive of discovery; local times from circuit decoding through answer were approximately one second each. Discovery used 900 unknown bits and 13,050 linear equations at that size. The uncomplemented all-zero probability was exactly 4190209/1099511627776. A control with the same six cubic blocks and all 15 inter-block quadratic couplings needed 16 terminal contractions with the chosen recovered plan at width eight, versus one for the six-block path. This directly checks the effect of the lower-degree terms.

**Archived controls.** The five R28 residuals initially still had cubic radical directions. Apply the existing R21 reduction to stability for both alternatives, retaining the normalization, before comparing plans. These common starting points differ from R50's direct residual plans. For nontrivial cubic cases, transform back and verify the complete original polynomial; run the plan with the lower certified entry bound and check the probability against the independent circuit simulator.

| Seed | Core bits | Finest cubic summand sizes | Raw / recovered terminal contractions |
| ---: | ---: | --- | --- |
| 912 | 40 | 40 | 16 / 16 |
| 914 | 48 | 45 + 3 | 256 / 256 |
| 1612 | 40 | 37 + 3 | 32 / 32 |
| 1613 | 54 | 51 + 3 | 1,024 / 1,024 |
| 1402 | 2 | Quadratic after common preprocessing | 1 direct |

Seed 914's product-entry ceiling improved from 624,128 to 601,600; the others showed no recovered-plan improvement. In particular, the verified 51-bit indecomposable summand on 1613 excludes an explanation using only small, independent cubic blocks after a linear basis change. It leaves open small separators between overlapping structures, nonlinear changes, and different circuit representations.

**Reproduction.** Run `python cancellation_geometry_v51.py > cancellation_geometry_v51_results.jsonl`. The [results](cancellation_geometry_v51_results.jsonl) include discovered basis columns, block sizes, actual or forecast contraction work, and local timings where measured. Additional controls checked 33 accepted random small phases versus exhaustive signed sums; seven random inputs with a cubic radical were declined by the nondegenerate extractor. Intentional quartic, degenerate, and damaged-readout controls were also declined.

## Round 52 — A small interface inside the 51-bit block

Seed 1613 has a 54-bit residual after common preprocessing. Its cubic terms decompose into a 51-bit summand and a 3-bit summand. We compared two ways to simplify the full phase in the coordinates recovered in Round 51.

**One separator for every assignment.** Put at least 17 of the 51 target bits on each side and keep the three outside bits together on the first side. An integer program minimizes the number of target bits to fix so that no retained term touches both sides. The program checks each proposed partition and compares its size with the solver's dual bound. Small controls check feasible examples against exhaustive enumeration.

| Terms used for the partition | Minimum bits to fix | Target bits left on the two sides | Quadratic links crossing the returned partition |
| --- | ---: | --- | --- |
| Cubic | 5 | 28 and 18 | 24, with binary matrix rank 11 |
| All | 15 | 19 and 17 | 0 |

The omitted quadratic links still contribute signs at the five-bit separator. The fifteen-bit optimum applies to this balance and coordinate system. Other bases and value-dependent eliminations are outside this optimization.

**Allow the two values to simplify differently.** We scored all 51 single coordinates and three additional parities supplied by the earlier proposal routine. For each value, we compared the direct plan, exact quadratic-direction elimination, and a further change of basis from Round 51. We selected by the sum of the two certified product-entry ceilings before evaluating the winning contraction. At width eight, 29 of the 54 choices improved this ceiling over the Round 51 plan. Coordinate 42 (zero-based, in the recovered basis) gave the smallest ceiling.

| Case | Bits after reduction | Cubic summands after reduction | Terminal contractions | Product-entry ceiling |
| --- | ---: | --- | ---: | ---: |
| Original | 54 | 51 + 3 | 1,024 | 2,684,928 |
| Bit 42 set to 0 | 47 | 44 + 3 | 256 | 769,536 |
| Bit 42 set to 1 | 45 | 27 + 15 + 3 | 64 | 143,232 |
| Both branches combined | | | 320 | 912,768 |

For comparison, branching on bit 42 and directly contracting both sides without further simplification gives a ceiling of 2,334,720. The new cubic summands can still share quadratic links. Those terms are included in every contraction. The signed sum from the winning pair equals the unsplit signed sum, and the probability 1053/8192 agrees with the independent circuit simulation.

Actual product entries fell from 2,565,654 to 804,190. In the recorded local run the unsplit contraction took 1.171 seconds and the chosen contractions took 0.340 seconds. Searching for the choice took 13.371 seconds including proposal generation, plan scoring and logging. The independent separator comparison took another 3.598 seconds. These timings start from the shared, preprocessed phase and exclude the independent circuit check. Search therefore cost more time than it saved on this instance. The next discriminating test is whether an inexpensive rule based on the input phase can pick a productive restriction on held-out residuals, counting discovery in the total. The experiment gives no general scaling bound.

**Reproduction.** From this directory run `OPENBLAS_NUM_THREADS=1 python cancellation_geometry_v52.py > cancellation_geometry_v52_results.jsonl` with NumPy and SciPy installed. The [records](cancellation_geometry_v52_results.jsonl) store the two partitions as bit masks, every candidate's branch scores, the independently checked probability and local timings.

## Round 53 — Can the phase pick a bit cheaply?

The frozen protocol (source revision `fa566cfefc`) predates the evaluation. We reused the five archived circuit recipes with three new seed offsets (530000, 531000, 532000). Seed 1613 is excluded. All 15 outputs agreed with independent exact circuit simulation. One circuit (532914) resolved in common preprocessing. All 14 remaining circuits completed every route within the preset budget.

**Rule.** Work in the first largest recovered cubic block. Prefer the bit whose removal frees the most other coordinates from all cubic monomials. Break ties by the number of quadratic monomials canceled in the one-branch, then the bit's cubic degree, then its lowest index. Compute the counts in one pass over the monomials. Forty-eight small controls checked this score against explicit cubic-term removal. Round 21 already sought bits exposing quadratic directions by a kernel calculation. The new test measures how well local incidence counts, including a value-dependent quadratic tie-breaker, predict contraction savings on fresh circuits.

**Comparison.** All routes start from the same residual, recovered coordinates and existing parent plan at width eight. The fixed-bit route always chooses the first bit of the same block. Both split routes perform the same exact elimination on each child and plan the remaining contractions directly, without another costly basis search. The unsplit route executes the existing parent plan. We rotated route order across three repetitions; each reported time is a per-case median. All selection, child reductions, branch planning and contraction are timed. Common preprocessing and independent reference verification are excluded from the route times.

| Route | Actual product-table entries over 14 circuits | Sum of per-circuit median times |
| --- | ---: | ---: |
| Unsplit parent | 4,397,706 | 2.149 s |
| Fixed first bit | 8,370,426 | 4.311 s |
| Locally selected bit | 5,748,864 | 3.414 s |

The local rule used fewer entries than the unsplit route on 12 of 14 and finished sooner on 7 of 14. Compared with the fixed bit it used fewer entries on 10, tied on 3 and used more on 1. Median bit-selection time across circuits was 0.30 ms. The common circuit-generation, preprocessing and parent-plan time was 6.555 s across the 14 eligible circuits. Adding that same cost to each route gives approximate totals of 8.70 s (unsplit), 10.87 s (fixed) and 9.97 s (local). These are local timings. Product-entry counts exclude algebraic simplification and are reproducible separately.

![Per-circuit ratio of selected to unsplit product entries](cancellation_geometry_v53_work.svg)

**What happened in the tails.** At 38 bits (533402), the rule reduced 27,888 entries to 864. Both regressions were 66-bit residuals. Seed 531914 rose from 1,466,298 to 2,665,144 entries; seed 532402 rose from 794,082 to 1,383,496. Their increases outweighed the reductions on all other cases. Residual size alone cannot explain the outcome: the 68-bit instance used fewer entries after splitting. A next test is to score one proposed split against the already available parent-plan ceiling and allow abstention. That test needs fresh circuits and must charge the time spent rejecting splits. The present results establish neither a general runtime advantage nor a polynomial bound.

**Reproduction.** Run `OPENBLAS_NUM_THREADS=1 python -u cancellation_geometry_v53.py > cancellation_geometry_v53_results.jsonl`. The [records](cancellation_geometry_v53_results.jsonl) include each circuit's probability, block sizes for eligible cases, selected-bit scores, both baselines, entry counts and timings.

## Round 54 — When to decline a split

We froze the protocol (source revision `01211f878a`) before inspecting the new outcomes. Round 53 supplied the same inexpensive bit selector, phase preprocessing, circuit recipes and width-eight contractor. The new decision evaluates exactly one proposal. Reduce each child, plan its contraction, and add the two certified product-table entry ceilings. Accept the split only if the sum is strictly smaller than the existing unsplit plan's ceiling. On a tie, keep the parent. No timings or reference answers enter the decision.

The chosen ceiling is always the minimum of the two candidate ceilings. That algebraic guarantee leaves open how their *actual* work compares: a loose parent ceiling can overstate its cost. The guard also spends time analyzing proposals that it rejects.

**Fresh cases.** We applied four new seed offsets (540000, 541000, 542000, 543000) to the five recipes. Two of 20 circuits resolved in shared preprocessing; the other 18 completed all routes within the existing 20-million-entry ceiling per route. Every computed probability agreed with independent exact circuit simulation. The 18 decisions accepted 14 proposals and declined four. In all 14 accepted cases the split used fewer actual entries; in all four declined cases the split would have used more. We verified this comparison by separately executing both alternatives on every eligible circuit. As a retrospective check only, the rule also rejects both 66-bit regressions in the existing Round 53 records.

| Strategy | Actual product-table entries | Sum of median route times | Including shared preprocessing on the 18 eligible cases |
| --- | ---: | ---: | ---: |
| Always keep the parent | 16,547,118 | 8.404 s | 16.541 s |
| Always take the proposed split | 6,407,326 | 3.099 s | 11.236 s |
| Compare ceilings, then decide | 5,026,324 | 2.376 s | 10.512 s |

The route times include selection, child simplification, child planning and the chosen contraction whenever applicable. Each route ran three times with rotated order on the same prepared input. Common work (8.136 s total) includes circuit generation and parent planning; independent reference verification is outside the timings. Proposal evaluation took 0.191 s within the guarded route, including 0.079 s spent on declined splits. Times are local measurements.

![Actual cost of all proposed splits, colored by the decision made before contraction](cancellation_geometry_v54_work.svg)

**Where the savings came from.** The 74-bit residual (541613) dropped from 7,330,714 to 2,037,050 entries, and the 72-bit residual (542914) dropped from 7,701,550 to 1,694,264. On the 78-bit residual (542613), the guard kept the 801,664-entry parent; splitting would have taken 1,913,062 entries. Overall, the guarded route finished sooner on nine of 18 cases. Removing the two largest unsplit workloads from the aggregate leaves 1,514,854 entries unsplit versus 1,295,010 guarded; the corresponding route times were 0.544 s and 0.560 s. Thus elapsed-time savings on this panel depend heavily on the two expensive wins.

**Scope and next test.** This tests one decision at one level on four new panels from the existing generator. A productive next experiment would measure how the contraction cost changes across increasing circuit sizes when the same rule can be applied at successive levels, recording the work of all terminal branches and all planning. One-level savings do not establish a polynomial scaling bound.

**Reproduction.** Run `OPENBLAS_NUM_THREADS=1 python -u cancellation_geometry_v54.py > cancellation_geometry_v54_results.jsonl`. The [records](cancellation_geometry_v54_results.jsonl) give seeds, exact probabilities and, for eligible cases, both certified ceilings, the decision, actual table entries and local timings for all three routes.

## Round 55 — Do guarded splits compound?

The frozen protocol (source revision `d49f4256af`) used five fresh seeds at each of 8, 10, 12 and 14 data wires. Each circuit has an initial Hadamard on each data wire, eleven random gates per data wire, and the same four-gate extended readout. Each circuit ran under four depth caps (0 through 3). At the root we reused Round 54's width-eight parent plan, bit selector and strict ceiling comparison. In each surviving child we chose from all its active coordinates, without an additional cubic change of basis. A declined proposal terminates exploration of that branch. Accepted branches carry their exact signs and multiplicities. Terminal costs sum over the whole tree.

All 20 circuits completed all four routes under the per-route, per-circuit ceiling of 20 million entries. Every computed probability agreed with an independent exact statevector evaluation. Each route ran three times from the same prepared phase. The times below sum per-circuit medians and include all attempted splits, branch simplification, proposal planning and terminal contractions. Shared preparation took another 12.130 seconds for all circuits; reference verification is outside the timings.

| Data wires (5 circuits each) | Unsplit entries | Depth 1 | Depth 2 | Depth 3 |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 361,174 | 343,924 | 329,864 | 327,718 |
| 10 | 15,230 | 14,024 | 12,320 | 11,260 |
| 12 | 24,049,850 | 24,072,940 | 23,973,882 | 23,950,486 |
| 14 | 141,392 | 96,790 | 28,948 | 14,322 |
| Total entries | 24,567,646 | 24,527,678 | 24,345,014 | 24,303,786 |
| Route seconds | 13.044 | 13.201 | 13.014 | 13.670 |
| Planning seconds included above | 0.0001 | 0.218 | 0.262 | 0.282 |

![Table work and runtime by input size and maximum split depth](cancellation_geometry_v55_work.svg)

Compared with depth one, depth three reduced actual entries on 11 circuits and tied on nine. The aggregate reduction was 0.91%. With a cap of three, accepted/attempted proposals by level were 13/20, 18/22 and 23/26. Two 12-wire circuits accounted for 96.6% of the unsplit table work and declined their first proposal. Their 9,276,446 and 14,455,406 actual entries therefore persisted at every depth. On a third 12-wire circuit (551201) the first split lowered the certified ceiling from 278,400 to 254,016 but raised actual entries from 201,184 to 224,288. Depths two and three brought that to 125,230 and 101,834. This provides a counterexample to interpreting Round 54's perfect agreement between the ceiling comparison and realized work as a general property. The per-case sum of ceilings is monotone by construction under further accepted splits. The measured times and actual entries have no such guarantee.

**Readout audit and implications for the decision goal.** The two fresh controls in this extended readout are independent fair bits. The output is one exactly when both controls and data wire zero are one. Thus the measured acceptance probability is one quarter of the unwrapped data-wire probability. Every circuit in this particular family is automatically on the no side of the usual one-third/two-thirds promise. A separate post-run check evaluated the unwrapped data-wire output using the reference simulator and verified that factor of four on all 20 seeds. Without the readout, one circuit was on the yes side (551404, probability 3/4), one on the no side (551002, probability 1/8), and 18 were between the thresholds. The cost comparisons describe exact probability evaluation. To measure progress on the original decision goal, a next comparison should include both promised outcomes with a readout that preserves them, and count the work to certify a side of the gap. Five random instances per size over four sizes cannot establish a scaling law.

**Reproduction.** Run `OPENBLAS_NUM_THREADS=1 python -u cancellation_geometry_v55.py > cancellation_geometry_v55_results.jsonl`. The [script](cancellation_geometry_v55.py) and [raw records](cancellation_geometry_v55_results.jsonl) contain seeds, the circuit recipe, exact probabilities, per-level attempts and acceptances, terminal contraction counts, ceilings, actual entries and timings.

## Round 56 — Certifying both promised outcomes

We removed the four-gate readout from Round 55. Each input has an initial Hadamard on every data wire, followed by eleven random gates per wire, and measures data wire zero directly. There is no output flip to balance the labels. For the initial protocol (source revision `2ead9c09b1`), the independent exact statevector simulator screened a fixed seed stream for the first three cases of each promised label at each size (8, 10 and 12 wires), with a 400-candidate limit per size. We retained 17 of 894 screened circuits. At 12 wires only two yes cases appeared within the limit. The solver receives only gates. The label balance is by design and does not measure the prevalence of difficult instances.

The Round 50 correction method gave 17 correct decisions. Eight cases resolved in shared algebraic preprocessing. On the nine cubic residuals the setup phase determined every correction exactly, before the first verdict check. None of the 17 stopped with a nonpoint probability interval. For the nine cubic cases, the timed correction route took 22.2 ms after preprocessing versus 7.8 ms for direct exact contraction.

**Experiment prompted by that finding.** We froze a four-cell variant and validation stream (source revision `f3b92536f3`) before running the variant. On a remaining cubic phase, split on the two coordinates with the most cubic occurrences. This gives four disjoint assignments. Initialize a rigorous absolute signed-sum bound for each using the existing degree bound. Replace one bound at a time, in fixed order, with the corresponding exact signed contribution and check the overall probability interval. Under the supplied promise, an upper bound below 2/3 certifies NO, and a lower bound above 1/3 certifies YES. The solver continues after the first certificate for the exact-work comparison. An independent direct exact contraction supplies a second cost baseline. For the new validation set we took the first two of each label at each size under the same cap, selecting 12 of 405 screened circuits.

| Panel | YES / NO | Exact in shared preprocessing | Certified with a nonpoint interval | First certified at exact value after preprocessing |
| --- | ---: | ---: | ---: | ---: |
| Initial, revisited with four cells | 8 / 9 | 8 | 5 | 4 |
| Fresh validation | 6 / 6 | 6 | 2 | 4 |
| Total | 14 / 15 | 14 | 7 | 8 |

Every reported interval contained the independent reference and every label agreed. The initial panel's five early decisions included two YES and three NO. Both early decisions in validation were NO. For seed 568080 the lower endpoint of 3/8 excluded the promised NO region and certified YES after three cells (reference 23/32). For validation seed 670091 the upper endpoint of 9/16 excluded YES and certified NO after three cells (reference 1/4). These statements use the promise; the intervals may extend into the middle third.

![Intervals at the first early certificate and the independently evaluated probabilities](cancellation_geometry_v56_intervals.svg)

| Across all 15 cubic residuals | Cells completed | Product-table entries | Local seconds after shared preprocessing |
| --- | ---: | ---: | ---: |
| Four cells, stop at a certified decision | 51 | 7,428 | 0.02246 |
| Same method continued to the exact value | 60 | 7,442 | 0.02276 |
| Direct exact contraction of the residual | — | 17,002 | 0.01480 |

The stopping test saved 14 product entries in total; most skipped cells required algebraic operations but no product tables. Splitting into cells explains almost all of the entry reduction relative to direct contraction. Entries omit input preparation, algebra and planning; route times include the relevant post-preprocessing work. Shared preprocessing across all 29 was about 3.54 seconds. Screening and reference checks are excluded. The timings are single-run observations and too small to support fine-grained speed comparisons. The 29 selected circuits and seven early certificates give no worst-case complexity bound.

**Reproduction.** Run `OPENBLAS_NUM_THREADS=1 python -u cancellation_geometry_v56.py > cancellation_geometry_v56_results.jsonl`, then `OPENBLAS_NUM_THREADS=1 python -u cancellation_geometry_v56_cells.py > cancellation_geometry_v56_cells_results.jsonl`. The [initial results](cancellation_geometry_v56_results.jsonl) and [four-cell results](cancellation_geometry_v56_cells_results.jsonl) record seeds, probabilities, intervals, timing, work counts and screening totals.

## Round 57 — Can cell order avoid an expensive contraction?

We froze the ranking rule and fresh seed stream (source revision `bc5c67f397`) before evaluating them. The decomposition, initial degree bounds and promise test match Round 56. Rank the four cells by current unsigned bound divided by one plus the forecast table-entry count, in decreasing order. Finishing a cell removes twice its bound from the raw signed-sum interval width. Ties keep the fixed index order. Ranking pays for reducing and planning all four cells and reuses the plans when evaluating a cell. The fixed order prepares only the cells it visits.

We replayed all 29 earlier circuits and drew 18 fresh circuits (three YES and three NO at each of 8, 10 and 12 data wires; 582 candidates screened). The solver receives the gates and the promise. All 47 verdicts agreed with independent exact simulation. Of the fresh circuits, eight resolved exactly during common preprocessing. The remaining ten ran the paired ordering comparison, as did 15 replay cases. Every measured route finished within budget.

| Cases reaching the four-cell stage | All four cells, exact entries | Stop in fixed order | Stop in ranked order | Minimum over all 24 orders |
| --- | ---: | ---: | ---: | ---: |
| Replay (15) | 7,442 | 7,428 | 7,428 | 7,428 |
| Fresh (10) | 25,490 | 25,490 | 25,490 | 25,490 |

The ranking changed five orders in each panel. Neither the ranking nor the hindsight minimum saved a single additional entry on any individual circuit. The hindsight calculation replays each permutation with the exact cell contributions and their measured costs; these values were unavailable to the ranking rule. The fixed and ranked runs each used 51 cells on replay and 34 on fresh circuits. Seven replay and two fresh cases produced verdicts with a nonpoint interval. Finishing all fresh cells would take 40 cells: the six skipped cells required no product tables. Product entries exclude algebra and planning.

Route timings are the sums of per-circuit medians from six alternating runs per method. Fixed/ranked times were 16.13/15.62 ms on replay and 28.41/26.94 ms on fresh cases, including ranking, child preparation and execution. Common preprocessing took 3.445 s and 2.198 s respectively across each full panel. The small timing differences do not demonstrate savings from skipping expensive cells.

**Retrospective bound diagnostic.** For each cell with positive product-table cost, hold all three other contributions at their exact values. Test the existing degree bound, then hypothetically replace it with the true absolute magnitude of the remaining contribution. This uses hindsight to locate the obstruction. Each omission is tested separately; their costs cannot be summed as simultaneously attainable savings. Of 18 positive-cost replay cells, one could be skipped with its current bound, 16 additional cells could be skipped with the hypothetical magnitude bound, and one still had two physically valid, oppositely promised probabilities under the two signs. On the fresh panel none of the 18 positive-cost cells could be skipped with its current bound, while all 18 could be skipped if their exact magnitudes were available.

On fresh seed 770047, cell 3 required 8,038 of the circuit's 22,462 table entries. Even with the other three cells known, the current bound gave the full probability interval [0,1]. Substituting the omitted cell's exact magnitude gave [107/512,91/256], entirely below the YES threshold. Even a certified upper bound five times the actual magnitude would give an upper probability of 83/128, below 2/3. The observed exact probability was 107/512. An inexpensive deterministic upper bound in that range would avoid this contraction; its discovery and verification must be charged to the decision route. This experiment did not construct such a bound or establish a scaling improvement.

![Effect of the omitted cell bound on the probability interval](cancellation_geometry_v57_interval.svg)

**Reproduction.** After Round 56 run `OPENBLAS_NUM_THREADS=1 python -u cancellation_geometry_v57.py > cancellation_geometry_v57_results.jsonl`, then `OPENBLAS_NUM_THREADS=1 python -u cancellation_geometry_v57_magnitude.py > cancellation_geometry_v57_magnitude_results.jsonl`. The [order records](cancellation_geometry_v57_results.jsonl) and [magnitude diagnostic](cancellation_geometry_v57_magnitude_results.jsonl) include seeds, entry counts and interval evidence.

## Round 58 — Bounding the unfinished last cell

Round 57 identified a target on seed 770047: with cells 0 through 2 known, the existing bound for cell 3 allowed every probability from zero to one. Its exact width-eight plan evaluated 8,038 product entries. An upper bound on the cell magnitude five times its actual magnitude would have sufficed to decide NO. A preliminary target-only width sweep using the Round 48 relaxation left the upper probability at 177/256 at width nine, still above 2/3; at width ten that routine returned the exact cell sum.

**Partial contraction certificate.** The [main experiment](cancellation_geometry_v58.py) reduces the cell algebraically and eliminates its variables in deterministic minimum-fill order, preserving signed integer factors. With at most twelve variables left it bounds the unfinished sum after each step. Write the remaining expression as a scalar times a sum of products of factors. For each factor use its maximum absolute entry, except on a collection of factors with disjoint variable sets, for which the sums of their absolute entries can be used instead. Multiply by two per live bit outside the chosen sets. This follows by taking absolute values, bounding the unchosen factors pointwise, and summing each chosen factor on its own variables. A greedy pass chooses disjoint factors with the smallest ratio of mean absolute entry to maximum. Norms are cached; unit-magnitude sign factors need no scan. The decision uses the resulting interval and the supplied promise, without seeing the omitted exact contribution. The experiment checks every intermediate bound it visits on 96 small random phases against exhaustive signed sums.

**Target.** The first three signed contributions sum to 7,307,264 and the normalization is 16,777,216. With 12, 11 and 10 cell variables remaining, the certified probability intervals were respectively [0,1], [0,721/1024] and [0,633/1024]. The last excludes YES because 633/1024 is below 2/3. Its cell magnitude bound was 11,272,192 versus the post-run exact magnitude of 2,457,600, a factor of 344/75 (4.59). The exact circuit probability was 107/512.

| Target cell only | Product entries | Entries inspected for certificate norms | Repeated local time |
| --- | ---: | ---: | ---: |
| Existing width-eight exact plan | 8,038 | 0 | 5.12 ms |
| Same elimination order as the certificate, run to exact completion | 8,990 | 0 | 2.98 ms |
| Stop on the magnitude certificate | 6,944 | 2,184 | 3.01 ms |

Timings include reducing the target cell, discovering the order or plan, and executing it. They exclude work shared by all three routes to reach the last cell. Reported target times are medians across five blocks, each itself a median over nine rotated runs. The new order reaches width eleven on the target; its changed table layout and implementation matter when comparing it with the old exact plan. The bound saves 2,046 products relative to the matched control. Distinct table entries scanned for norms are counted once even though producing absolute values, maxima and sums entails multiple operations. Product-entry counts and norm scans measure different operations; the matched timings give no consistent speed advantage.

![Three probability intervals during contraction of the target cell](cancellation_geometry_v58_interval.svg)

**Scope and transfer.** The replay includes all ten earlier cases where the fixed route needed a positive-cost fourth cell. All ten stopped at a nonpoint interval and agreed with their reference. Across those ten cells the certificate used 9,728 product entries plus 3,380 norm scans versus 12,904 product entries for the matched exact order. Sums of within-case median times were 10.49 and 10.30 ms respectively. A [separately frozen validation stream](cancellation_geometry_v58_validation.py) selected twelve new promised circuits, two cases of each label per size (8, 10 and 12 data wires). Eight resolved in preprocessing; two did not require a positive-cost fourth contraction. The remaining two both certified early and matched the independent reference, one NO and one YES. The certificate was faster in one of these two paired timings. This is a test of the last cell with the others known. It supplies neither an end-to-end speedup claim nor a worst-case complexity bound.

**Reproduction.** With the Round 57 result file present, run `OPENBLAS_NUM_THREADS=1 python -u cancellation_geometry_v58.py > cancellation_geometry_v58_results.jsonl` and `OPENBLAS_NUM_THREADS=1 python -u cancellation_geometry_v58_validation.py > cancellation_geometry_v58_validation_results.jsonl`. The [replay](cancellation_geometry_v58_results.jsonl) and [validation records](cancellation_geometry_v58_validation_results.jsonl) include bounds, product and scan counts, timings and exact checks.
