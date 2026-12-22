# What unrestricted rational cancellation would have to do

[Parity cost of impossibility certificates](parity_cost.md) · [Proof](parity_cost_proof.md) · [Compiler](parity_cost.py) · [Checks](parity_cost_checks.py)

[Previous precision bound](affine_precision.md) · [The original fit](rank_bridge.md) · [Conversions](rational_transfer.py) · [Finite checks](rational_transfer_checks.py)

**Research draft.** For the promised problem that mattered in the last reduction, the two certificate-size questions below are equivalent without any restriction on rational denominators. The existence of either polynomial bound remains open. For a stronger demand covering *every satisfiable input*, a separate reduction gives a conditional exponential obstruction, even for arbitrary coefficients. The distinction matters because the latter demand can be dropped from a P = NP strategy.

## 1. The two questions

Let the failure bits $g_i$ be products of two affine bits, including constants and ordinary affine bits. The input explicitly lists $n$ bits and $m$ checks. Work with the old trial functions

$$
R(x)=1-\sum_{j=1}^s a_j g_{i_j}(x)\mathbf1_{A_j}(x)(-1)^{Q_j(x)},\qquad
V(x)=\sum_i g_i(x).
$$

Each $A_j$ is any binary affine subspace or translate and $Q_j$ is binary quadratic. All sums outside the bits are ordinary sums. Supports may overlap without limit. Set

$$
U(R)=\sum_x R(x)^2,\qquad L(R)=\sum_x(1-V(x))R(x)^2.
$$

These are the scores of individual fits. The [previous algorithm](rank_bridge.py) minimizes the first and maximizes the second separately. Every solution has residual one. Thus $U<1$ proves impossibility and $L>0$ proves existence.

**Equivalence theorem.** The following assertions imply each other.

* **NO.** Every impossible input has a polynomial-size list attaining $U<1$.
* **Unique YES.** Every input with the zero word as its only solution has a polynomial-size list attaining $L>0$.

A fixed polynomial must bound all inputs in each assertion. The equivalence also holds for deterministic polynomial-time construction on the respective promises. No algorithm for deciding whether a promise holds is used.

There is no extra assumption about coefficient precision in this theorem. A flat needs at most $n$ independent equations. For a fixed list even a successful real fit implies a rational fit of polynomial bit length in $n,m,s$. The two normal equations are consistent by the vanishing of every feature at solutions. Their entries are integers bounded by $(m+1)2^n$. Solve on independent columns using a nonsingular principal Gram minor and set the other coefficients to zero. Determinant bounds give $O(s(n+\log(m+2)+\log(s+1)))$ bits for numerators and a common denominator. This allowance is much larger than the precision window in the [modular obstruction](affine_precision_proof.md).

### Unique YES implies NO

Use the [earlier selector](rank_bridge.md#3-a-universal-test-with-a-known-solution). Introduce $t$, replace each affine factor $\ell(x)+c$ by $\ell(x)+ct$, add $x_j(1+t)$ for every original bit, and duplicate each check. For impossible input the new system has only the zero solution. Every nonsolution fails at least twice. Thus any successful lower fit gives

$$
0<L(R)\le 1-\sum_x R(x,1)^2.
$$

Restrict to $t=1$, discard guards and map duplicates back to the original checks. This preserves the allowed features and gives $U<1$. The algorithm can refit after restriction.

### NO implies Unique YES

**Error reduction.** Given an impossible system on $j$ bits, add $q$ free bits and ask for the upper fit on the padded system. A fit of total squared error below one has some slice of error below $2^{-q}$. To find it, split on a padding bit, restrict the features and fit on each half. Their separate optima sum to at most the old optimum, since using the old coefficients on both halves is feasible. Keep the cheaper half, repeat and drop all padding. Intersection with a fixed-bit slice preserves affine support and quadratic degree. At no stage is a sum over $2^q$ slices needed. This works even for polynomially many padding bits.

**Assembly.** Suppose the only solution is zero. For $j=n-1,\ldots,0$, take the cell where higher bits are zero, bit $j$ is one, and the $j$ lower bits are free. These $n$ cells partition the nonzero words. Each restricted system is impossible. Choose $q$ with $2^q>nm$ and apply error reduction on each cell. Lift every feature to the original input by intersecting its support with the cell and restoring the original named check. The value on its cell is unchanged and the feature vanishes outside it.

The united list gives a residual equal to one at zero with $\sum_{x\ne0}R(x)^2<n2^{-q}$ for $n>0$. Consequently

$$
L(R)\ge 1-m\sum_{x\ne0}R(x)^2>0 .
$$

For $n=0$ the empty list works. Only $n$ calls and polynomial additional work are needed, including the bit costs of refitting. The conversion uses no search for a solution. The code takes the NO list constructor as a parameter. Its test oracle enumerates tiny systems and supplies no general constructor.

**Further consequence.** The same proof works for a known polynomial list of all solutions, by taking the first prefix absent from their prefix tree. There are at most $1+n$ times the number of solutions in such empty cells for a nonempty list. For a known affine solution set of any dimension, use the first failed defining equation and affine coordinates on its cell. Extend functions of the free coordinates by an affine left inverse of the cell parameterization. In the existence-only version no efficient recovery of the list or the affine description is assumed. In particular, the [earlier work on affine solution descriptions](hidden_support.md) is relevant for compressible solution sets.

**Complexity consequences.** Existence alone would imply NP = coNP, since a proposed NO list can be verified in deterministic polynomial time by the quadratic sums and rational fit. The [selector encoding of clauses](rank_bridge.md#3-a-universal-test-with-a-known-solution) gives the direct reduction from 3-SAT. A deterministic polynomial-time NO constructor would decide satisfiability by running it for its polynomial bound and verifying the output. Invalid output or timeout cannot happen on NO inputs, and no valid upper certificate can exist on YES inputs. Neither implication is asserted in reverse for this representation.

## 2. A stronger demand encounters the quantum example

The [earlier quantum obstruction](../dual_width_barrier_proof.md) already contains the right test state,

$$
G=\{(u,v,z):z=uv\},\qquad
|g\rangle=\tfrac12\sum_{(u,v,z)\in G}|u,v,z\rangle .
$$

The earlier count concerned sparsity in one Clifford basis and disjoint projectors. The present list allows different affine spaces and arbitrary coherent cancellation. Here is a transfer for that model.

**An explicit input.** In a three-bit block take all six unordered pairs among the four points outside $G$. Each pair is a line, specified by two affine equations. Its indicator is one product of affine bits. The six checks are distinct. A good word fails zero, a bad word fails exactly three. Use $k$ disjoint blocks. There are $3k$ bits, $6k$ checks and $4^k$ solutions. The input is easy to solve and count. It tests a proposed representation of a positive score over the whole cube. It is outside the unique-solution promise.

If $L(R)>0$, the total squared residual outside $G^k$ is less than $4^k/2$. Put $w=R/2^k$ as a vector of amplitudes and $\psi=g^{\otimes k}$. Then

$$
\langle\psi,w\rangle=1,\qquad \|w\|^2<3/2,\qquad
\frac{|\langle\psi,w\rangle|^2}{\|w\|^2}>2/3.
$$

Every nonzero feature is a quadratic sign on a flat, since multiplying by a named failure just intersects with two affine equations. After normalization this is a stabilizer state. To prepare it, create uniform independent bits with Hadamards, map to the flat by a reversible affine circuit with constant ancillas, then implement the binary quadratic sign with Z and controlled-Z gates. The constant term is also a stabilizer. Thus $w$ has stabilizer rank at most $s+1$, with no dependence on the size of the rational coefficients.

### An elementary bound on how much cancellation is necessary

For any normalized flat sign $\phi$, even with arbitrary phases of modulus one on its support,

$$
|\langle\psi,\phi\rangle|\le(3/4)^k .
$$

For one block the largest intersections of affine spaces of dimensions $0,1,2,3$ with $G$ are $1,2,3,4$. The four points are affinely independent, so no plane contains them all. Divide those counts by $2\sqrt{2^d}$ to get the bound. For the inductive step project an arbitrary flat to its first block. The nonempty fibers have the same dimension. Bound each intersection on the remaining blocks by induction and apply the one-block bound to the projection. This includes supports crossing arbitrarily many blocks.

Write $w=\Phi b$ with normalized columns, including the constant. It follows that $\|b\|_1\ge (4/3)^k$. For $d\le s+1$ columns, even the minimum Euclidean norm coefficient vector has norm at least $(4/3)^k/\sqrt d$. Thus the smallest positive eigenvalue of $\Phi^*\Phi$ must satisfy

$$
\lambda_{\min}^+\ <\ \tfrac32 d(9/16)^k .
$$

This argument is independent of external rank bounds. It rules out well-conditioned short lists. Exponential coefficient magnitudes and exponentially small eigenvalues can still have polynomial-length descriptions.

### A reduction that removes the coefficient bound

Write $|T\rangle=(|0\rangle+e^{i\pi/4}|1\rangle)/\sqrt2$. A positive fit as above gives a combination of at most $2(s+1)$ stabilizers with squared fidelity above $2/3$ to $|T\rangle^{\otimes(2k+1)}$. The reduction is elementary.

Start with one $T$ on bit $p$ and one $g$ on $u,v,z$. Use an invertible binary linear transformation from $p,u,v$ to $a,b,c$ with

$$
a=p\oplus u\oplus v,\quad b=a\oplus u,\quad c=a\oplus v .
$$

Then $p=a\oplus b\oplus c$ and $a\oplus z$ is the majority bit of $a,b,c$ when $z=uv$. As integers,

$$
a+b+c=p+2(a\oplus z).
$$

Apply the Clifford phase $i^{a\oplus z}$ by computing the parity, applying S and uncomputing. Measure $z$ in the X basis. Outcome $h$ contributes a sign $(-1)^{hz}$ on the ideal input. Correct by $(-1)^{h(a\oplus b)(a\oplus c)}$, a binary quadratic sign. The ideal output is three copies of $T$ in either branch, since the input labels were uniform and the integer identity gives exactly their phases. Feed one output into the next block. There are $2k+1$ final copies from one starting $T$ and $k$ copies of $g$.

For the actual input use $w/\|w\|$ in place of the ideal graph state. Appending one $T$ costs at most a factor of two in stabilizer rank by its computational-basis expansion. Within a fixed outcome branch, Clifford gates and Pauli projections map a stabilizer to a scalar multiple of a stabilizer or zero. In particular, for a Pauli measurement the commuting case is deterministic on a pure stabilizer, or one can replace an anticommuting generator by the observed signed Pauli after clearing the other anticommutations. Drop the measured product bit. This proves the branch rank bound.

There is no postselection penalty in the fidelity bound. Let the corrected branch maps be $K_h$, now indexed by full transcripts. For the ideal input $\xi$, write $K_h\xi=\alpha_h\theta$ with $\theta=T^{\otimes(2k+1)}$ a unit vector and $\sum_h|\alpha_h|^2=1$. For the actual unit input $\eta$,

$$
|\langle\xi,\eta\rangle|^2=
\left|\sum_h\overline{\alpha_h}\langle\theta,K_h\eta\rangle\right|^2
\le\sum_h|\langle\theta,K_h\eta\rangle|^2 .
$$

The right side is an average of the nonzero branches' squared fidelities weighted by their probabilities. At least one exceeds $2/3$.

### Conditional conclusion for all-input positive fits

The only external lower bound needed for the next inference is the squared-fidelity bound of [Lu and Ding, Theorem 1.1, version 1](https://hexagonmath.org/pdf/2612.01599v1). Their preprint assumes the planar spectral and correlation statements in its External Input 2.1 from [Arithmetic tensor geometry](https://github.com/openai/math/tree/0a7d702ba75db81ba09de7600adeefcd637588c1/preprints/Arithmetic-tensor-geometry-December-11-2026). The [version record](https://hexagonmath.org/2612.01599v1) identifies the manuscript as primarily AI-generated. We have not independently verified the full argument or the underlying preprint. We state the implication explicitly as conditional.

Assume a nonzero sum of $r$ stabilizers has squared fidelity at most $r2^{-cN}$ to $T^{\otimes N}$, where $c=561/162500$ as in that theorem. Applying it to the preceding branch gives

$$
\boxed{s+1>\tfrac13\,2^{c(2k+1)}.}
$$

Any positive constant $c$ in the same bound would suffice. Thus under that input even arbitrary rational cancellation cannot make this single global lower fit polynomial on every satisfiable system. Without the external bound, the reduction and the preceding conditioning estimate still hold. A solver can split these blocks or simply check a witness. No lower bound on those algorithms is implied.

## 3. What remains

The earlier [overlap argument](overlap.md) counts conflicts on specified graphs. The [weighted square proof](focus_proof.md) discovers separators for a particular matrix space when a suitable direction exists. The [phase certificate obstruction](../yes_phase_certificate_proof.md) has a total-weight restriction. None supplies the missing universal NO representation. The quantum graph above identifies a limitation of asking for positive fits on arbitrary many-solution inputs. A NO fit instead approximates a constant vector subject to the restriction that each term must be attached to a failure. The constant itself has stabilizer rank one, so the fidelity argument cannot simply be reused for NO.

The remaining precise question is whether the constant can always be approximated within total squared error below one by polynomially many such failure-supported terms on impossible systems. By padding, a positive answer would also give any inverse-exponential error $2^{-p(n,m)}$ for a fixed polynomial $p$, allowing polynomial size depending on $p$. This does not imply exactness, since the required list and its denominators can change with $p$.

From `research/bqp-cancellation-geometry` run `python -B -m sudoku.rational_transfer_checks`. The tests check the two selector layouts in 24 round trips, a strictly inexact padding example, all 51 nonempty affine flats in a block, the six line checks, 4,680 product assignments, and 74,896 corrected phase paths through five blocks. They verify finite identities. The generic NO constructor remains an explicit missing input.
