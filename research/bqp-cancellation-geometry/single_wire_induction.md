# Where the single-wire induction stops

Research handoff · December 11, 2026 · [Starting audit at b58c61a](induction_measure_proof.md)

The goal is a deterministic polynomial-time classical decision algorithm for promised quantum circuits. All circuits below start at zero and use H, X, CX and CCX. Acceptance means a computational-basis one on the designated output. NO has probability at most 1/3 and YES at least 2/3.

**Main result.** Any promised circuit can be converted with linear overhead to one with the same decision and no exact reduction to an earlier single physical bit, even allowing complements. This holds for every earlier cut on the new gate list, regardless of the power of the search procedure. A separate, useful positive result is that the existing code already contains enough information to unlock both archived collective swaps.

## 1. An affordable move on the archived inputs

Use the signed Pauli stabilizer subgroup computed by the project's `prefix_symmetries`. A stabilizer is an operator known to fix the state. The subgroup can be incomplete. For a question about wire w at cut t, test every active wire q for a certified sign

    Z_w Z_q |ψ_t⟩ = (−1)^d |ψ_t⟩.

Here d is 0 or 1. The equation means every populated label satisfies w XOR q = d. Let j be the most recent gate at or before t targeting q, or 0 if none. Gates using q solely as a control commute with its Z measurement. Thus, if j < t, the probability requested at (t,w,c) equals the probability at (j,q,c XOR d), where c denotes a complement. Reject unknown signs, zero expectations and nondecreasing cuts. A proof of support agreement suffices even for a coherent state.

In the archived swap decomposition CX(a,b), CCX(f,b,a), CX(a,b), the first CX writes the parity into b. The forward pass proves b is one at the three relevant Toffolis. The existing tracker therefore propagates each as CX(f,a). The new use of its output is to turn a final two-wire sign into a question about an earlier prefix. The scan receives only the gates and measured wire. It never receives the pair identities or the source wire.

| Gates | Measured wire | Discovered earlier key | Existing reduction | Exact answer |
|---|---:|---|---|---:|
| 200 | 39 | (163,30,0) | (132,0,0) | 21/64, NO |
| 201 | 39 | (164,30,0) | (132,0,1) | 43/64, YES |

Wire numbers start at zero. Both earlier cones reduce to the same 94 gates on six wires. Integer statevector simulation gives 21/64 there. The complement gives 43/64. In both cases the original reachable-readout transitions at the root were empty. This replay uses the gate constructor, stabilizer and transition routines, and small simulator. It does not run the full dispatcher or simulate 40 wires.

**Work bound.** Compact the active wires first. With n wires and L gates, a table of histories and last targets takes polynomial space. Stabilizer propagation stores at most n independent rows per cut. Each row has two n-bit masks and a sign. Even rebuilding the basis by binary elimination at every gate costs O((L+1)n³) bit operations for these masks. Each sign query costs at most O(n²) bit operations, including rejections. The n candidates per key cost O(n³). Over at most 2n(L+1) distinct keys this gives O((L+1)n⁴) mask work plus polynomial indexing costs. Memoize failed keys too. With the prior fixed-cap transitions and a fixed six-wire simulator, the combined work stays polynomial. No search over arbitrary Pauli products enters this bound.

## 2. A gate construction that defeats every exact earlier-wire equality

**Lemma.** Given a circuit with output probability p, there is a circuit with output probability exactly p such that at every proper prefix every physical wire has probability 0, 1/2 or 1 of reading one. The last gate is H. The construction uses 2n+2 wires and at most 2n+12L+15 gates.

Encode a bit x on wires a,b as

    |x_L⟩ = (|x,0⟩ + |x XOR 1,1⟩)/√2.

Prepare each logical zero by H(a), CX(a,b). At a completed logical gate the physical labels have the form (x XOR b,b), with uniform independent mask bits b for each logical string x. This follows directly by expanding an arbitrary superposition of encoded basis states. Each individual bit is fair. On this code the logical operators are X_L = X_a and Z_L = Z_a Z_b. All code states are fixed by X_a X_b.

**Classical gates.** Flip a for logical X. For CX, flip the target's first share controlled by each of the two control shares in turn. For CCX, use all four choices of one share from each control as Toffoli controls. The four products XOR to the product of the two logical parities. Even in the middle of the sequence the target's own mask is independent of the controls, and the gates are permutations. The target stays fair. Other labels stay unchanged.

**Hadamard.** Reserve a reusable zero r and a reusable minus state prepared by X then H. Write D for CZ(a,b). The following five native gates implement D and return r to zero, in execution order.

    CX(a,r), H(r), CX(b,r), H(r), CX(a,r)

After copying a, the middle three gates multiply by (−1)^(ab), and the final CX erases the copy. The scratch bit is fair after the copy, fair during the phase operation in the X basis, fair after returning to the copied bit, then zero. For the middle cuts one may condition on a,b since those labels remain orthogonal. The two data probabilities do not change.

For a logical H execute D, H(a), D, then CX(b,minus). The last gate applies Z_b by phase kickback. The whole operator is

    Z_b D H_a D = Z_b (X_a Z_b + Z_a)/√2
                = (X_a + Z_a Z_b)/√2 = H_L  on the code.

The only delicate cut is just after H(a). Pulling Z_a back through H(a) and the first D gives X_a Z_b, which anticommutes with X_a X_b. Its expectation on the incoming code is zero. This proves fairness at that cut, even with entanglement between logical wires. The second D therefore also starts with a fair a. The minus wire remains unchanged. The logical H takes twelve native gates.

**Readout.** Apply one extra logical H to the logical output and finish with H(a). The physical Z_a measurement after that last gate reads X_a just before it. Since X_a is logical X, the extra logical H converts that measurement into the original logical Z. Every proper cut has the stated property. Counting initialization, logical gates and readout gives the claimed size.

For example, two fair controls and a Toffoli into zero have p = 1/4. Flipping the output gives 3/4. The construction gives 49 and 50 gates respectively. Neither probability nor its complement occurs at any earlier wire. A joint observable can still carry the answer. In particular, the final H exposes an X measurement. The lemma concerns only computational-basis single-bit probabilities.

## 3. Why this covers the full decision problem

The lemma alone permits p = 0 or 1, where an earlier constant would match. Remove that exception before encoding. Run three independent copies and compute their majority using the XOR of the three pairwise products into a fresh bit. Its probability is M(p) = 3p² − 2p³. With probability 3/4 use the majority and otherwise use an independent fair bit. This selection is coherent. Keep the random labels, compute a selector s as the AND of two fresh fair bits and write m XOR s(m XOR u) to a fresh target, where m is the majority and u the fair bit. Orthogonal labels give

    q = (3/4) M(p) + 1/8.

M is increasing on [0,1]. Consequently

- NO gives 1/8 ≤ q ≤ 23/72 < 1/3.
- YES gives 2/3 < 49/72 ≤ q ≤ 7/8.

Now encode that entire circuit by the lemma. The decision is unchanged, and neither q nor 1−q belongs to {0,1/2,1}. Thus **even an exhaustive search with unlimited time cannot find an exact earlier single-wire key** on any member of this transformed family. A polynomial direct solver for all these roots would already decide general promised circuit acceptance by the transformation.

## 4. Scope and next question

The original work measure remains valid for the moves it counts. The obstruction applies to exact equality or complement on the unchanged gate timeline. It leaves open direct decisions, bounds, changes of observable, circuit rewriting, and joint or conditioned questions. It does not establish a separation of complexity classes, nor does it show the whole portfolio abstains on the encoded family.

The next proof question is how to represent a joint observable compactly across a non-Clifford gate while controlling the number of distinct representations across all branches. Start by checking whether the representation recognizes Z_a Z_b and X_a as the two logical readouts from the gates alone. Decoding this particular construction only recovers the original computation. A universal argument still needs a bound on the total remaining work for that computation.

## Reproduction and context

Run `python readout_checks.py` for standalone integer-amplitude checks using the [verification script](readout_checks.py). The two examples and 100 seeded three-wire circuits give 102 output comparisons and 9,768 proper cuts including initial states. The all-size claim follows from the algebra above. To reproduce the archive test, run `python readout_checks.py --archive` from this directory with the project dependencies installed. The local replay isolated the relevant functions from unrelated dispatcher imports.

Related work includes [Yu and Palsberg on subspace analysis](https://web.cs.ucla.edu/~palsberg/paper/pldi21-quantum.pdf) and [Amy and Lunderville on circuit relations](https://arxiv.org/abs/2410.23493). The construction hides one measurement basis only. The [quantum masking problem](https://arxiv.org/abs/1608.01695) asks for identical full marginal states, a stronger condition. No priority claim is made.
