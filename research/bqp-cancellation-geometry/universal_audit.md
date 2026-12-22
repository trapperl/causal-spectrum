# What information has to survive a quantum circuit?

**Universal proof audit · 11 December 2026**  
Research snapshot at dc9b618 (source revision `dc9b6189f7`, [snapshot](README.md)) and the subsequent working note on decisive Pauli measurements. The physics project is separate.

## What changes

The strongest viable part of the lifting idea is to **keep the equations that say which states the gates can produce**. Expanding the space and then throwing those equations away can make even the best possible list of individual correlations exponentially inadequate. The same computation can cross the enlarged space with its answer completely unchanged.

Three deductions apply across the research program.

1. **For any fixed list of expectation values and a convex set of allowed states, a single weighted sum is as powerful for the promised decision as arbitrary processing of those values.** This holds with bounded measurement errors. The cost of discovering and evaluating the weighted sum is separate.
2. **For any circuit at any chosen cut, an efficient reversible encoding can make every small list of Pauli expectations insufficient as the sole record of the state at that boundary.** Even if the list is chosen with full knowledge of the gates, an alternative pure state can agree exactly with the actual list and give the opposite promised result. The alternative can be exponentially close to a valid encoded state, though it need not be in the code. An algorithm keeping the encoding equations or cancelling the encoding avoids this limitation.
3. **A generic relevance test can contain the whole decision.** Whenever an arbitrary quantum output can select between two reliably distinguishable values of a proposed diagnostic, a universally decisive test of that diagnostic already solves the original problem. This is one reduction principle covering several earlier hardness arguments.

These results narrow the proof strategy. They give neither a universal efficient classical simulation nor a lower bound on all classical algorithms. No claim of priority is intended.

## 1. Audit of the accumulated arguments

The input has zero initialization, gates H, X, CX and CCX, and one measured bit o. Write p for the probability of one. YES means p ≥ 2/3 and NO means p ≤ 1/3. For a prefix A and suffix B, put

$$
\rho=A|0\rangle\langle0|A^\dagger,\qquad F=B^\dagger Z_o B,\qquad
\mu=\operatorname{Tr}(F\rho)=1-2p .
$$

Every cut gives the same scalar. A fresh-zero compression replaces F by its matrix element on the fresh zeros. A projected F can be a contraction instead of a reflection. In either case NO has μ ≥ 1/3 and YES has μ ≤ −1/3.

I grouped the historical README and inventory, the 65 Markdown entries in the research branch comparison, and the later Pauli note by their proof assumptions. This is a structural review of arguments. I did not independently re-prove every archived lemma or rerun every historical solver. Links below identify the decisive arguments.

| Line of work | What transfers to arbitrary inputs | Where the universal inference fails |
|---|---|---|
| [Cubic path compilation](cancellation_geometry_v67_proof.md), [signed histories](diagonal_history_proof.md) | The scaled signed sum equals μ. Grouping equal contributions is exact with the correct weights. | With v free bits and h Hadamards the uniform bias is multiplied by $2^{v-h/2}$. Constant error in the bias need not control μ. Bounding terms separately can remove the cancellations. |
| [Fair inputs](fair_seed_interface_proof.md), [rank bounds](correlated_rank_proof.md), [guard methods](multiple_zero_guards_proof.md) | The classical randomized circuit acceptance problem already lies inside the model. Some large ranks give useful cancellation under proved distributional hypotheses. | Unrestricted fair inputs already require general deterministic approximate averaging in the sense of section 4. Dependence and interference can invalidate the distributional hypotheses. |
| [Conserved quantities](transported_charge_proof.md), [reachable support](reachable_readout_proof.md), [squared deviations](parity_moment_proof.md) | Any verified constraint can restrict the states tested or certify a one-sided error. The promise permits stopping when one promised side is excluded. | A search complete inside a chosen weight, degree or component bound leaves open whether that bound suffices. An unsuccessful search can miss a true constraint. |
| [Switching](switching_proof.md), [joint widths](dual_width_barrier_proof.md), [backward relations](backward_relations.md) | Exact coordinate changes preserve the calculation. A proved union of efficiently convertible representations can cover more than any one. | There is no general guarantee in those proofs of a cheap representation at every required cut. A lower bound for one union need not survive a rewrite or a different representation. |
| [Prefix interface](prefix_interface_proof.md), [single-wire induction](single_wire_induction.md), later Pauli work | What the suffix needs and what the prefix can supply are distinct. The full prefix can prove facts unavailable to a fixed list of queries. | Uniform validity on every state can be much stronger than validity on the states the prefix produces. Sections 2 and 3 quantify this loss. |
| [Induction](induction_measure_proof.md), [coverage](universal_coverage_proof.md), [coherent reductions](coherent_reduction_barrier_proof.md) | A global count of distinct questions charges repeated work once when their meanings coincide. Some frozen solvers have abstentions carrying the entire original problem. | The count bounds termination with abstention. It gives no proof of progress on every input. Removing an encoding can recover an arbitrary source problem unchanged. |

The same issue arises when combining successful routines. Two closed probability intervals that each contain both promise endpoints still do after intersection. Combining information can help earlier, when one calculation constrains **which states or histories another calculation must consider**.

## 2. A general theorem for deciding from relationships

Let K be a nonempty compact convex set of possible density matrices. It can include support restrictions or linear inequalities certified from the prefix. Choose any fixed Hermitian operators $A_1,\ldots,A_q$. They need not commute. Let

$$
T(\rho)_i=\operatorname{Tr}(A_i\rho),\quad
N=T(\{\rho\in K:\operatorname{Tr}(F\rho)\ge1/3\}),\quad
Y=T(\{\rho\in K:\operatorname{Tr}(F\rho)\le-1/3\}).
$$

Suppose each reported coordinate can differ from the true value by at most η, independently in the worst case. If one set is empty the other label suffices under the promise. Otherwise the following are equivalent.

* A decision rule of any kind always works from the reported list.
* The minimum infinity-norm distance between N and Y is strictly greater than $2\eta$.
* There is a vector w with $\|w\|_1=1$ such that

$$
\min_{x\in N}w\cdot x-\max_{y\in Y}w\cdot y>2\eta .
$$

**Proof.** Enlarge each image by the closed box $[-\eta,\eta]^q$. Any common point forces opposite decisions from identical data. The boxes overlap for a pair exactly when that pair is at distance at most $2\eta$. Compactness includes the equality case. If disjoint, the two enlarged images are compact and convex. Take closest points u and v in Euclidean distance, with u on the NO side. Differentiating the squared distance along any segment starting at u on its side shows $(u-v)\cdot(x-u)\ge0$ there. The other side gives $(u-v)\cdot(y-v)\le0$. Thus $u-v$ strictly separates the enlarged images. Normalize it in the one-norm. Each box contributes exactly η in the adverse direction. This proves the displayed inequality. A midpoint threshold on the weighted sum decides both sides. ∎

The separator uses the expectation of **one observable** $\sum_i w_i A_i$ and a threshold. It may itself have many terms. This removes any need for a symmetry of F in the general decision criterion. It does not assert that approximating F in operator norm is necessary in the asymmetric case, or that the optimal weights can be computed cheaply.

**Actual information matters.** To test one observed list, check whether both promised sets are compatible with its error box. The global theorem asks for one rule that works on every admissible list. A particular list can settle a decision even if other lists fail. For adaptive queries the check applies to the questions on a fixed transcript. No single common list for all transcripts follows. A pure-state-only domain need not be convex. Section 3 handles purity directly.

## 3. A limit that survives perfect selection and exact arithmetic

### Statement

Take **any** n-wire circuit and choose **any** cut. Count all its wires, including idle ones. Use the full unitary suffix. For any power of two $m\ge\max(2n,8)$, insert an encoder on the n wires with zero padding to $12m$ wires, followed immediately by its inverse. The suffix acts on the original n wires. The added gates have size $O(m^3)$ and can be generated deterministically in polynomial time. The output probability is unchanged.

At the middle of this insertion, take **any** list of distinct nonidentity Hermitian Pauli strings, with phases fixed, of size

$$
q\le 2^{m/2}/16 .
$$

For the actual pure state, there is a second **real pure state on the same wires** with exactly the same q expectation values that gives the opposite promised answer whenever the original input is promised. This holds for arbitrarily nonlocal strings, even if selected after inspecting the whole circuit and the true means. If $q=0$, simply choose the encoded opposite state below.

With m proportional to the input description length, this exceeds every polynomial bound in the enlarged description length eventually. The argument also covers lists of sparse linear combinations whose **union** of Pauli supports fits the bound, Clifford changes of frame, and adaptive transcripts if the final evidence is only the listed means and purity. It applies to a gate-by-gate proof that permits replacing the state by any pure state consistent with the transmitted means at this cut. One can follow the actual trajectory up to the cut and the alternative trajectory after it.

**Scope is essential.** The second state is a possible state under the discarded-information model. It need not be generated by the supplied prefix, lie exactly in the image of the encoder, or have a short exact gate preparation. A solver retaining those extra conditions, reading the list's choice as extra advice, skipping this boundary, or cancelling the inverse pair is outside the claim. Giving a solver the gates to *choose* a list does not require it to *rely solely* on that list. Only the latter restriction creates the barrier.

### 3.1 An explicit encoding for the project's gates

The property used is known as [Pauli manipulation detection](https://arxiv.org/abs/2304.06269). Here is a self-contained construction with loose constants, to fix the real gate alphabet and exact amplitudes. For an isometry W we want $\|W^\dagger P W\|_{op}\le\epsilon$ for every nonidentity Pauli P.

For a power of two d, use three d-bit registers x, y, z as elements of the field of size $2^d$. Take any nonzero binary linear functional ℓ on the field. Put

$$
f(x,y,z)=\ell(xyz),\qquad D_f|x,y,z\rangle=(-1)^{f(x,y,z)}|x,y,z\rangle .
$$

The trilinear form has at most $d^3$ binary monomials, each on three distinct registers. Each CCZ is H, CCX, H on the target. The field construction can use a tower starting at the binary field with trace-one element $c=1$. Adjoin t with $t^2+t=c$. This polynomial has no root since $s^2+s$ has absolute trace zero. The relative trace of t is one as its conjugate is $t+1$, so $ct$ has absolute trace one in the next field. Repeat. Each doubling uses a constant number of half-size multiplications and linear operations, hence polynomial work. This is standard [Artin–Schreier tower arithmetic](https://cs.uwaterloo.ca/~eschost/publications/artin.pdf).

For a nonzero displacement $a=(u,v,w)$, the derivative $f(s+a)+f(s)$ is quadratic with quadratic part

$$
\ell(uyz+vxz+wxy).
$$

If $u\ne0$, restriction to y and z has binary polar rank $2d$ because the pairing $\ell(uyz)$ is nondegenerate. The other nonzero coordinates work by permutation. Thus every normalized Walsh coefficient has magnitude at most $2^{-d}$. Indeed, squaring the normalized sign sum and averaging over translations kills every direction outside the radical of the polar form. The remaining fraction is at most $2^{-2d}$. A linear sign changes no rank.

Define a stage by padding k input wires to $3d$ with zeros, applying H to all, then applying $D_f$. For a Pauli with nonzero X mask, every matrix entry of its compression to the k input wires is a Walsh coefficient of that derivative up to phase. This follows by writing each Hadamard column as a uniform signed vector. The operator norm is at most $2^{k-d}$ by the dimension times the maximum entry. For a nontrivial Z-only word the diagonal phase cancels. The H layer turns it into an X word, whose compression is zero if it flips any padded bit and a nonidentity X word otherwise.

Compose the stages $(k,d)=(n,m)$ and $(3m,4m)$. A word with nonzero X mask after encoding is bounded by $2^{-m}$ at the outer stage, and compression cannot increase it. A nontrivial Z word either vanishes there or becomes a nontrivial X word for the inner stage, bounded by $2^{n-m}$. Therefore every encoded state has all its nonidentity Pauli means at most

$$
\epsilon=2^{-m/2}
$$

in magnitude. This bound alone would concern small differences. The following step gives **exact equality** of the selected data.

### 3.2 Exact matching with a pure state

Write a for the actual encoded unit vector. Choose a real logical unit vector whose suffix gives the opposite answer with certainty. Such a vector always exists by applying the inverse of the original suffix to a computational basis vector with the desired output bit. Let b be its encoding. The decoder and suffix give that bit with certainty on b.

Let $P_i$ be the queried strings, $A_i=\langle a|P_i|a\rangle$ and $B_i=\langle b|P_i|b\rangle$. Strings with an odd number of Y factors have mean zero on every real state, so omit them. The others are real symmetric. Use the remaining q in the estimates. Define

$$
D_i=P_i b,\quad G=D^T D,\quad d=Dt,\quad h_i(d)=d^T P_i d .
$$

Here D has columns $D_i$. The diagonal of G is one. Every off-diagonal entry is bounded by ε in magnitude, since the product of distinct Paulis is a nonidentity Pauli up to phase. Let $r=q\epsilon\le1/16$. Then the maximum absolute row sum of $G-I$ is at most r and $\|D\|_{op}^2\le1+r$.

We seek $b'=(b+d)/\|b+d\|_2$ matching A. Expanding the numerator and the common denominator shows that the equations are exactly the fixed-point equation $t=\mathcal T(t)$, where

$$
\mathcal T(t)=\tfrac12(A-B)-(G-I)t+
\tfrac12 A(2 B^T t+\|Dt\|_2^2)-\tfrac12 h(Dt).
$$

On $\|t\|_\infty\le 2\epsilon$, we have $\|Dt\|_2\le2\epsilon\sqrt{q(1+r)}$. For t and s in this box, the difference of either quadratic form $\|Dt\|_2^2$ or $h_i(Dt)$ is bounded by

$$
(\|Dt\|_2+\|Ds\|_2)\|D(t-s)\|_2
\le4r(1+r)\|t-s\|_\infty .
$$

Consequently the infinity-norm Lipschitz constant is bounded by

$$
r+r\epsilon+2r(1+r)(1+\epsilon)\le425/2048<1/4 .
$$

As $\|\mathcal T(0)\|_\infty\le\epsilon$, the box maps into itself. Iteration from zero has geometrically decreasing increments, so it converges to a fixed point. The perturbation has norm less than one, making normalization legitimate. The resulting real pure state matches every queried mean **exactly**.

Finally, $\|b'-b\|_2\le2\|d\|_2$ by the reverse triangle inequality. Thus

$$
\|b'-b\|_2^2\le16 r\epsilon(1+r)\le17/256<1/3.
$$

The projector for the unwanted outcome after decoding and running the suffix annihilates b. Its probability on $b'$ is therefore at most this squared distance. The opposite answer remains promised. In fact, the distance to the encoded subspace is at most $\sqrt{17\epsilon/16}$ by the same estimate. Thus even an inverse-polynomial tolerance for proximity to that subspace, combined with these exact averages, cannot rescue this kind of certificate for large m. ∎

This interpolation proof needs only the two states' small Pauli means and the sharp opposite answer on b. It does not require the two original states to have identical means, or require knowledge of the actual answer to build the encoder. Choosing b is an existence argument in the proof.

**What the lift preserves.** In contrast, if the input is known to be encoded, the single observable obtained by conjugating the original suffix readout by the encoding unitary is exact on the code. Its circuit description is short. Evaluating its expectation on the actual preparation brings back the original problem. This distinguishes the number of named observables from the cost of using them.

## 4. Which proposed shortcuts already contain the whole decision?

### The selection principle

Suppose a diagnostic is required to distinguish two categories. Suppose there is a fixed way to use a selector bit to combine two permitted computations so that the resulting instance is in the first category when the selector probability is within a fixed positive tolerance of zero, and the second near one. Require that the construction be uniform, of polynomial cost, work for selectors computed by arbitrary source circuits, and preserve every other promise of the diagnostic. Then a deterministic polynomial-time classifier for those instances decides every promised source circuit.

**Proof.** Run independent copies of the source and compute a reversible majority. Three copies transform p to $3p^2-2p^3$, taking the two promise ranges to at most $7/27$ and at least $20/27$. Repeating a constant number of rounds reaches any fixed positive tolerance because the map strictly decreases p on $(0,1/2)$ and respects complementation. Use the amplified bit as selector. Keep the selector and work registers orthogonal when a classical mixture is required. The two guarantees give the desired decision. ∎

For a scalar diagnostic affine under such mixing, any two fixed endpoint values strictly on opposite sides of a threshold provide a tolerance by continuity. A proposed application must justify the actual gate construction and the response of the diagnostic to mixing. A statistic of circuit syntax need not respect a mixture. The principle does not force a solver to evaluate every proposed diagnostic.

| Earlier task | How the original decision reappears |
|---|---|
| [Testing one gate deletion](prefix_discard_proof.md) | The probability change is p/4. It is at most 1/12 or at least 1/6. |
| [Pricing one disagreement sector](paired_disagreement_proof.md) | Keeping or dephasing one path bit yields the same p/4 difference. |
| [Recognizing dependence on one free wire](prefix_interface_proof.md) | The acceptance effect is $p\lvert1\rangle\langle1\rvert$. Its eigenvalue spread is p. |
| Selecting one of two global parities in the later Pauli note | The two coefficients are the majority probability and its complement. The larger alone determines the promised side on arbitrary boundary states. Identifying which is larger decides the source. |

This establishes a reduction from the original problem. It leaves open whether that problem is tractable. A sound partial test with an alternative on the unresolved inputs is still possible. A proof has to justify that alternative in the same total work budget.

### The promise buys an error tolerance, with a converse

The [fair-seed argument](fair_seed_interface_proof.md) for approximating a probability from a general promised decider also works **unchanged for quantum source circuits**. Here are the details, since this affects the meaning of a decision-only strategy.

Suppose a deterministic decider is time bounded on all inputs and correct on the two promised regions. For a circuit of arbitrary probability p and a desired error $0<\delta<1$, choose a dyadic grid spacing $\delta/4<h\le\delta/2$. At each grid threshold t in [0,1], make a trial which selects, equally, the source output or a dyadic coin of probability $1-t$. The mean is $(p+1-t)/2$. Independent fresh copies, keeping the selector and work, give a product distribution on the trial output bits. Reversible logic computes majority on an odd $K\ge 3/h^2$ trials, with K chosen minimally. For $|p-t|\ge h$, the wrong majority probability is at most $1/(Kh^2)\le1/3$ by the variance bound. Inside that band the decider may answer arbitrarily.

Return the largest threshold receiving YES, defaulting to zero. It lies between $p-2h$ and $p+h$, including at the endpoints by clipping. This costs polynomial time in circuit length and $1/\delta$. A known polynomial timeout also suffices for a machine only guaranteed to halt within that bound on promised inputs. Conversely, a general additive estimator with error strictly below 1/6 decides the original promise.

So a universal promised decider would also estimate arbitrary acceptance probabilities to inverse-polynomial accuracy by calling it on larger inputs. This conclusion requires no exact amplitudes. It does **not** allow a recursive solver to call itself for free on larger inputs, or to assume the original promise for arbitrary conditioned children.

## 5. What survives for a universal algorithm

The exact trace identity, the separator theorem and global work accounting can be used together. For example, take any sequence of Hermitian estimates $B_t$ with $B_L=Z_o$. Let $U_t$ be gate t and $\rho_t$ the actual state after t gates. Define

$$
R_t=U_t^\dagger B_t U_t-B_{t-1}.
$$

Then for every input,

$$
\mu=\operatorname{Tr}(B_0\rho_0)+
\sum_{t=1}^L\operatorname{Tr}(R_t\rho_{t-1}).
$$

This follows by telescoping. A bound on the **signed total** is sufficient. One may use prefix constraints, group cancellations across gates or skip a whole segment. Unitarity makes transport exact, but it does not bound the cost of certifying the residuals. Taking the whole suffix for every $B_t$ makes every residual zero and leaves the original problem in the initial expectation. Taking zero until the last gate leaves the original problem in the last residual. Counting either description as a solution would be circular.

**Research decision.** Retire the premise that a sufficiently clever search must always find a short list of individual Pauli averages adequate at every boundary with no other preparation information. Retire universal relevance classification as a cheaper prerequisite wherever the selection principle applies. Keep the global work measure only for questions whose *full meaning* is shared, including conditions, signs, normalization and required accuracy. Charge rejected searches, arithmetic precision and all distinct residuals. The original $2n(L+1)$ bound is justified for single-wire equality keys alone.

The remaining evidence supports preserving constraints and cancellations jointly. It provides no general polynomial bound for doing so. A new family solved, an identity removed, a smaller list of named quantities, or a larger benchmark score alone does not change that conclusion. Any claimed advance toward universal coverage should specify the previous assumption it eliminates, a class of proofs it excludes, or a worst-case cost bound it improves for arbitrary inputs.

## Checks and context

The accompanying verification script uses NumPy. Run `OPENBLAS_NUM_THREADS=1 python verify_audit.py`. It checks the contraction constants by rational arithmetic, all 4,165 nonzero shifts for field dimensions 1, 2 and 4 combined, a small two-stage inversion and every shifted Pauli mean for that 12-wire toy, and an independent pure-state interpolation on 15 wires. The 12-wire toy tests the stage algebra below the theorem's large-scale parameter range. The numerical interpolation residual was below $2\cdot10^{-16}$. Exact equality and asymptotic claims follow from the proofs, not numerical tolerances.

Background includes [Aharonov on the gate alphabet](https://arxiv.org/abs/quant-ph/0301040), [Montanaro on cubic path polynomials](https://arxiv.org/abs/1607.08473) and [Bergamaschi on Pauli manipulation detection, Appendix B](https://arxiv.org/pdf/2304.06269). The exact matching and decision arguments above are supplied here separately from those references.
