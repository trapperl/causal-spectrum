# Computing the probability of a whole parity class at a circuit cut

Given a gate list, a basis input and any list of final parity equations, the new evaluator returns a certified interval for their **joint** probability. The number of equations can grow with the number of wires. The two budgets limit the size of the exact forward state and the number of backward splits. All discovery, unsuccessful branches and arithmetic take deterministic polynomial time for polynomial budgets.

This advances the [individual-outcome result](outcome_overlap_proof.md) in two ways. The six-wire test now yields its exact probability at the same 32-entry prefix cap. A new 29-wire test returns a decisive interval where the preceding combined entry point returned $[0,1]$ on both labels. On the simpler parity-AND family, the previous individual-string rule fails asymptotically, although the previous portfolio already solved the 17-wire example by another route.

## The calculation at the cut

Keep the output cone of the union of wires in the independent parity checks. Gaussian elimination detects repeated, contradictory or vacuous constraints. The prefix calculation propagates exact integer amplitudes to the last cut before the first gate that would exceed the specified support size $K$. Overall normalization is recovered from the squared norm. At this cut let $a_b$ denote the stored amplitude on label $b$, and let $N=\sum_b a_b^2$.

A final equation $m\cdot z=e$ is the $+1$ eigenspace of the signed word $(-1)^e Z^m$. Their common eigenspace is a single projector, regardless of the number of final strings it contains. In backwards propagation one such projector is represented by commuting independent Hermitian Pauli generators $g=sX^xZ^z$ in the project's real convention. Different branches may use different sets of generators.

**Overlap lemma.** Put the signed generators in echelon form with the X columns first in pivot priority. Let $D$ be the diagonal rows, and let $d$ be the number of independent X pivots. Drop each input label $b$ that violates a diagonal row. For every surviving $b$, eliminate its X pivot bits using the shift rows in descending order. At each step, multiplying by $sX^xZ^z$ on the current label $b'$ contributes the sign $s(-1)^{z\cdot b'}$ and changes that label to $b'+x$. Let $r(b)$ be the final representative and $\sigma_b$ the product of these signs. The projector's mass is exactly

$$
\frac{1}{N 2^d}\sum_r\left(\sum_{b:r(b)=r}\sigma_b a_b\right)^2 .
$$

Indeed the diagonal rows first select the allowed basis labels. Commutation makes their allowed set invariant under all the shifts. In each allowed orbit of size $2^d$, the shift equations determine every amplitude of an invariant vector from its value at the representative. The resulting normalized vector has entries $\sigma_b 2^{-d/2}$, and these vectors have disjoint support across orbits. Summing their squared overlaps proves the formula. Only orbits touched by the stored prefix contribute. For example, 96 independent pair-parity checks on 192 plus states have joint mass $2^{-96}$; the test computes it with one stored prefix entry and no splits. Its target class contains $2^{96}$ strings.

The calculation uses the project's signed elimination, Pauli multiplication, Clifford transport and sparse forward step. Efficient Clifford simulation via stabilizers is established. The contribution here is the disjoint Toffoli split, its budgeted evaluation against the sparse prefix, and its integration with the existing recovery of equivalent prefixes. [Aaronson and Gottesman, *Improved Simulation of Stabilizer Circuits*](https://arxiv.org/abs/quant-ph/0406196) · [Earlier joint Pauli readout](joint_pauli_readout_proof.md)

## Crossing a Toffoli without expanding the parity class

The gate is a sign flip on the joint minus eigenspace of $T_1=Z_a,T_2=Z_b,T_3=X_t$. Its action is identity on the other joint eigenspaces. If every projector generator commutes with all three words, its preimage is the same projector.

Otherwise form each axis's binary vector of anticommutations against the current generators. Search the seven nonzero masks $h$ for a product $T^h$ whose anticommutation vector is zero. Prefer a product whose value is already fixed on the projector. Define $G=(-1)^{|h|}T^h$, so the marked Toffoli sector requires $G=+1$. Because $G$ commutes with both the gate and the current projector, splitting the projector by $G$ is exact and the two branches are orthogonal. If the value is already fixed, follow only that branch.

On $G=-1$ the gate acts as identity. On $G=+1$ omit one original axis whose coefficient in $h$ is one, and call the remaining two original axes $u,v$. Setting both to minus forces the omitted one to minus as well. Within this branch the gate is therefore a Clifford phase flip on the joint minus sector of $u,v$. For a generator $P$, let $a,b$ be its anticommutation bits with $u,v$. Conjugation gives $(-1)^{ab}P v^a u^b$. To see the sign, in binary eigenvalue coordinates $i,j$ the phase difference is $ij+(i+a)(j+b)=aj+bi+ab$. This proves the implemented update, including generator signs. No common Pauli basis across different branches is required.

A three-dimensional anticommutation span has no such product guard. That leaf remains unfinished. If the split budget is exhausted on an unfixed guard, continue the inactive branch and omit the active one. Unitary pullback preserves orthogonality between descendants of different leaves. Their completed masses give a rigorous lower bound. If every leaf finishes, this is already the exact mass. Otherwise also evaluate the complementary event, partitioned disjointly by the **first violated equation**. Its completed mass supplies the upper bound by subtraction from one. No independence of the original equations is assumed as a probability model.

With $n$ active wires and $L$ gates, each projector has at most $n$ generators and each word has two $n$-bit masks and a sign. Each lookup of a guard uses at most seven candidates and polynomial-size elimination. For $R$ roots and a budget of $B$ kept splits, at most $R+B$ paths need a full pass of up to $L$ gates; omitted sides cause no recursion. There is one event root and at most $n$ complement roots, with separate budgets. Each completed overlap groups at most $K$ prefix entries. The prefix attempts at most $2K$ entries on a Hadamard. Integer amplitude lengths are $O(L+1)$ bits and leaf denominators divide $N2^n$, polynomial in bit length. Thus the entire interval computation is polynomial in the encoded input length, $K$ and $B$. Exactness and promise decision are separate conditions: unfinished leaves can still leave enough certified mass to decide. The combined entry also tries this rule on polynomially many questions discovered by the [reachable-readout search](reachable_readout_proof.md), followed if needed by the previous combined solver.

## Results and independent checks

**Diffuse parity-AND.** Start with $n$ independent fair quantum bits, compute the XOR of the first $n-1$ into wire 0, and write its AND with the last fair bit to a fresh zero output. The $2^n$ populated final strings are equally likely. In reverse, split the last Toffoli by its first Z control. In the inactive branch the required target value one contradicts its zero input. In the active branch success requires the parity and last fair bit both to be one. This has mass $1/4$. All earlier gates are Clifford. A single prefix entry and a single split suffice for every $n\ge 2$. The complemented circuit has probability $3/4$. This was checked through $n=128$. An additional independent parity constraint on two of the remaining data coordinates for $n\ge 4$ gives joint mass $1/8$.

**Saved six-wire source.** On the [counterexample](combined_lift_witness.json), the evaluator reaches the same gate-45 cut as the earlier selected-string calculation. With at most 32 prefix entries, 11 backward splits give 12 complete projectors. Their masses sum to $21/64$. There is no residual probability estimate. The previous certificate gave $[41/256,199/512]$. On the 145- and 163-gate transformations the direct parity sweep still leaves unfinished leaves. Prefix recovery exposes the original source, and the combined entry returns exactly $21/64$ on both. The complemented source and its two transformations give $43/64$.

**A joint test that the preceding combined solver misses.** Start with that same six-wire source. Independently prepare six fair bits and compute their AND into a flag using five fresh AND targets. Prepare $m\ge1$ more fair bits, compute their parity into the first of them, and toggle the measured source bit exactly when both flag and parity are one. All $m$ bits occur in the output cone. Conditional on flag one the output is fair; otherwise it keeps the source value. Hence
$$
p'=\frac{63}{64}\frac{21}{64}+\frac{1}{64}\frac12
=\frac{1355}{4096}<\frac13 .
$$
Flipping the source output gives $2741/4096>2/3$. The $m$ data labels remain uniformly distributed under their reversible parity update. No complete final string has mass above $2^{-m}$. The test independently simulates the complete 19-wire instance with $m=2$ as well as checking this formula.

| Test | Preceding combined solver | Parity solver with defaults | Parity solver with 143 splits |
|---|---|---|---|
| 29 wires, 129 gates ($m=12$) | $[0,1]$ | $[9/32,445/1024]$, NO | $1355/4096$ |
| 29 wires, 130 gates, flipped | $[0,1]$ | $[579/1024,23/32]$, YES | $2741/4096$ |
| 145 wires, 361 gates ($m=128$) | no comparison run | same NO interval | $1355/4096$ |
| 145 wires, 362 gates, flipped | no comparison run | same YES interval | $2741/4096$ |

The resource bound is uniform in $m$. The gate-45 prefix cut occurs within the unchanged six-wire source. Pulling back the last Toffoli splits on the computed flag. Before undoing the parity computation the only data-register factor in any generator is identity or Z on the parity wire. After undoing the parity CNOTs and the Hadamards, these become identity or the product of X on all $m$ data wires. All remaining gates are disjoint from those wires. Replacing one such X by the product preserves linear dependence, kernel signs and every commutator with the remaining gate axes. It also preserves overlaps on the earlier zero data input, since a nonempty X product takes that input to an orthogonal basis state. The deterministic branch choices, split counts and masses from here on are identical for every $m$. The gate-by-gate replay verifies the 143 splits and 144 completed leaves on the finite base case and sizes through 128 parity bits. At the default budget of 32 splits the rigorous intervals already distinguish both promises.

## What remains open

There is a local obstruction even allowing every product guard. Pull the projector onto $|++0\rangle$ backward across a Toffoli with the first two qubits as controls. Its generators $X_a,X_b,Z_t$ have three independent gate-axis anticommutation vectors. The preimage is a rank-one projector onto the equal superposition of $(a,b,ab)$, whose four labels form a nonaffine set. A stabilizer vector has affine computational support, as follows from the orbit proof above for a rank-one projector. A rank-one subspace also cannot split into two nonzero orthogonal subspaces. This preimage thus cannot be written as an exact disjoint union of stabilizer projectors. The example isolates a limitation of this backward representation. A different cut or a different solver may still decide the circuit. Universal coverage remains open.

## Reproduction

Run in the research directory:

    OPENBLAS_NUM_THREADS=1 python parity_class_overlap_checks.py
    OPENBLAS_NUM_THREADS=1 python outcome_overlap_checks.py

The first suite checks 300 three-wire projector cases, comparing every matrix column on 285 supported Toffoli preimages. Thirty two-child cases require a product guard; 15 cases stop at rank three. It also checks the orbit formula against dense signed vectors, 240 random multi-equation events, completed and incomplete branches, large-rank parity systems, the archived transformations, and the scaled joint test. [Solver and joint-event API](parity_class_overlap.py) · [Checks and circuit generators](parity_class_overlap_checks.py)
