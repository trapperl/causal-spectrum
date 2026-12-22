# Can a wrong history be exposed efficiently?

[Previous normalization law](history_balance.md) · [Universal audit](universal_audit.md) · [Physical audit](history_defects.py) · [Search](history_separation.py) · [Checks](history_separation_checks.py) · [Run log](history_separation_checks.log)

[Next · How much can one invariant rule out?](invariant_spaces.md)

**The result in brief.** A wrong output forces a detectable amount of total error in every physical history with the right input. Whether the compiler can find that error depends on how the history is supplied. For a compiler that generates its own linear tests, one potential bounds the entire search if the tests can expose a sufficiently large violation. There is an exact obstruction at any cut, including when we ask only for the winner. Even infinitely precise tests can miss the decisive direction if their span is too small.

Use zero input, H, X, CX and CCX gates and output probability $p$ of one. NO means $p\le 1/3$ and YES means $p\ge 2/3$. Sections 1–2 concern density matrices. Sections 3–6 concern a different search over linear equations for amplitudes. A false history in the latter model need not describe a physical evolution of the original circuit.

## 1. One scalar for every physical history

Let $U_t$ be gate $t$, with $T\ge 1$ gates. Write $\rho_t$ for the true state and $\sigma_t$ for any proposed density matrices with $\sigma_0=\rho_0$. Define

$$
E_t=\sigma_t-U_t\sigma_{t-1}U_t^\dagger,\qquad
D=\sum_{t=1}^T\|E_t\|_F^2.
$$

**Theorem.** For every final measurement effect $0\preceq M\preceq I$,

$$
|\operatorname{tr} M(\rho_T-\sigma_T)|^2
\le \|\rho_T-\sigma_T\|_F^2 \le TD .
$$

To prove the second inequality, transport every snapshot to the final time with $V_t=U_T\cdots U_{t+1}$. The sequence $Y_t=V_t\sigma_t V_t^\dagger$ starts at $\rho_T$, ends at $\sigma_T$, and has increments $V_t E_t V_t^\dagger$. Subtract their mean. With $H=\sigma_T-\rho_T$, the exact identity is

$$
D=\frac{\|H\|_F^2}{T}+
\sum_{t=1}^T\left\|V_t E_t V_t^\dagger-\frac HT\right\|_F^2.
$$

For fixed endpoints the minimum is attained. Take $Y_t=\rho_T+(t/T)H$ and transport back. Convexity keeps every snapshot physical. This proves sharpness of the time factor for the endpoint distance, without assuming that the interpolated history is cheap to construct.

For the first inequality, $\rho_T$ is pure. On the orthogonal complement of its support, $\rho_T-\sigma_T$ is nonpositive, so it has at most one positive eigenvalue. The matrix is traceless. Its positive trace therefore bounds the absolute measurement error and is at most the Frobenius norm. Purity matters for this dimension-independent argument.

Opposite promises force $D\ge 1/(9T)$ and at least one $\|E_t\|_F\ge 1/(3T)$. Each summand needs only

$$
\operatorname{tr}\sigma_t^2+\operatorname{tr}\sigma_{t-1}^2
-2\operatorname{tr}(\sigma_t U_t\sigma_{t-1}U_t^\dagger).
$$

The physical audit evaluates these overlaps for explicit rational mixtures of normalized sums of real product vectors. Inner products factor over wires before summing over pairs of terms. A controlled flip is identity plus the control projectors times $X-I$ on its target, giving at most two terms per input term. The common Hadamard normalization cancels when normalizing each ket. Only one gate is applied to each supplied snapshot. Rational products and sums here have polynomial bit cost in the explicit input. A small $D$ certifies accuracy even without a promise. Producing a compact accurate history remains a separate problem.

## 2. Why locating the error can be hard even for two gates

Suppose a classical routine receives snapshots as arbitrary polynomial-size preparation circuits. It is promised the correct start and an opposite final answer. It must return **any** gate with $\|E_t\|_F\ge 1/(3T)$. Such a routine can decide every source circuit in our promise problem.

Use a target consisting of two X gates on a fresh flag. The target returns zero. Supply a final snapshot with flag one and workspace zero. To construct the middle snapshot, amplify the arbitrary source with five levels of majority of three independent copies. The error probability obeys $e\mapsto 3e^2-2e^3$, so from $e\le 1/3$ it falls below $0.000731$. There are 243 copies. Three CCX gates XOR the three pair products into a fresh bit to implement each majority.

Let $A$ denote this amplified preparation, $o$ its result bit, and $p_b$ its probability of bit $b$. Supply the middle ket

$$
|\psi\rangle=A^\dagger \operatorname{CX}_{o,f} A|0,0\rangle .
$$

Its amplitude on zero workspace and flag $b$ equals $p_b$, by inserting the projector onto output $b$ between $A^\dagger$ and $A$. Since the squared Frobenius distance of pure projectors is twice one minus their squared overlap, the two squared defects are

$$
2(1-p_1^2),\qquad 2(1-p_0^2).
$$

Exactly one exceeds $1/36$. The routine must return gate 2 for a YES source and gate 1 for a NO source. The target's own answer is fixed throughout.

This reduction is specific to **locating** a defect in externally supplied snapshots. The existence of a defect is already guaranteed. The argument neither rules out a cheap bound on the sum nor forces a compiler to inspect arbitrary preparations.

## 3. Generate the challenges inside the compiler

Use the [Clifford frame](influence_space.md) with masking disabled. For the circuit $U$ restricted to the output cone, the chronological product $G_L\cdots G_1=U^\top Z_o U$ has $L=2q+1$ steps for $q$ CCX gates. Absorb H, X and CX into a running Clifford. Conjugate each CCX by the Clifford prefix, insert the conjugated output Z, then replay the conjugated CCX gates in reverse. Each step is symmetric and orthogonal. The expansion

$$
\operatorname{CCX}_{ab,c}=I+(X_c-I)(I-Z_a)(I-Z_b)/4
$$

has at most eight Pauli words. Clifford conjugation preserves signed Pauli words. Each word takes a coordinate to one signed coordinate, so columns are cheap even when the full matrix is enormous.

Set $v=|0\rangle$, $x_0=v$, $x_t=G_t x_{t-1}$. Stack times 1 through $L$ in $x$. Put $v$ in the last block of $f$ and zero elsewhere. Then

$$
\|x\|^2=L,\qquad f^\top x=s=1-2p.
$$

For a unit probe $d$ at time $t$, the gate equation is $a_{t,d}^\top x=h_{t,d}$. The row has $d$ at time $t$ and $-G_t^\top d$ at time $t-1$. At time 1 omit the previous block and use right side $d^\top G_1 v$. All other right sides vanish. Row norms squared are at most two.

For **any** selected row matrix $A$ and weights $\lambda$, put

$$
r=f-A^\top\lambda,\qquad
\hat s=\lambda^\top h,\qquad
|s-\hat s|\le\sqrt L\,\|r\|.
$$

This follows by taking the inner product with $x$. All overlap and cancellation among equations survive in the residual. A radius strictly below $1/3$ suffices to decide a promised sign. An interval excluding one promise can decide earlier.

A difference of two unit histories with opposite promised signs, oriented positively, satisfies

$$
\|\Delta\|\le 2\sqrt L,\qquad f^\top\Delta\ge 2/3.
$$

Call any vector satisfying these inequalities a challenge. Enlarging the possible differences this way makes the proof sound and potentially expensive.

## 4. A global convergence proof

**Duality.** For any finite dictionary of rows $A$ and tolerance $\eta>0$,

$$
\max_{\|\Delta\|\le 2\sqrt L,\ \|A\Delta\|_\infty\le\eta} f^\top\Delta
=\min_\lambda\left(2\sqrt L\,\|f-A^\top\lambda\|+\eta\|\lambda\|_1\right).
$$

Indeed, the unit sublevel set of the right side as a function of $f$ is the convex hull of the Euclidean ball of radius $1/(2\sqrt L)$ and the signed rows divided by $\eta$. The two terms give the portions of the convex combination spent on the ball and on rows. Its polar is exactly the feasible set on the left. The separating hyperplane theorem makes the gauge of the hull equal to the support function of its polar. This identity accounts for every possible overlap at once. It does not give a fast algorithm for a large implicit dictionary.

**Search theorem.** Fit $f$ by orthogonal projection onto the rows chosen so far. Let $M=\|r\|^2$, initially one. While $M\ge 1/(9L)$, form

$$
\Delta=\frac{2r}{3M}.
$$

This is a challenge because $f^\top r=M$ and $\|\Delta\|=2/(3\sqrt M)$. All selected homogeneous equations annihilate it. Suppose the compiler can find a new row $a$ with $|a^\top\Delta|\ge\eta$ on each challenge it actually reaches. Orthogonalize $a$ against the old span to get $a_\perp$ and refit. Exactly

$$
M'=M-\frac{(a^\top r)^2}{\|a_\perp\|^2}
\le M-\frac{9\eta^2}{8}M^2 .
$$

If $M'>0$, the reciprocal increases by at least $9\eta^2/8$. Within $\lceil 8L/\eta^2\rceil$ additions the radius is strictly below $1/3$ or the residual is zero. One can stop earlier when the interval excludes one promise. This charges all corrections together, regardless of how many branches led to a relationship.

**When existence yields discovery.** Suppose there are weights with $\|f-A^\top\lambda\|\le 1/(6\sqrt L)$ and $B=\|\lambda\|_1$. Then on every challenge,

$$
2/3\le f^\top\Delta\le 1/3+B\|A\Delta\|_\infty.
$$

Thus a maximum violation search works with $\eta=1/(3B)$. If the probes at each time are from a fixed orthonormal basis and the proof uses $m$ rows, then $B\le (7/6)\sqrt{mL}$, as shown below. Consequently the greedy search needs $O(mL^2)$ additions without knowing the proof or its support. Computing a maximizing probe cheaply is a separate requirement.

**Cost of the implemented search.** The dictionary in [the code](history_separation.py) uses the coordinate basis in the Clifford frame. Each selected row has at most nine entries. After $j$ additions the residual has at most $1+9j$ entries. To score every coordinate row, scatter each entry through the next step and subtract from the corresponding residual block. Missing scores are zero. This includes the cost of finding and rejecting candidates. Exact rational Gram–Schmidt tracks the original row weights. Each refit solves a nonsingular Gram system with bounded entries and constant dyadic denominators. Clearing denominators and bounding minors gives polynomial bit lengths for projections, orthogonalized rows and weights. The sparse updates and intermediate sums also use polynomial bit cost in the circuit and row cap.

The default cap is 128. With a cap, the search can abstain and report the challenge and its maximum violation when the mass threshold holds. This witnesses the margin on that challenge only. The verifier rebuilds the selected rows independently of search. The displayed interval uses an outward rounded square root. Promise-only decisions use exact squared comparisons. The optional exact mode keeps going until zero residual or the cap.

## 5. What the uniform error bound requires

Let $w_t$ be the weighted sum of selected probes at time $t$ and $b_t=G_{t+1}^\top\cdots G_L^\top v$ the exact vector propagated backward from the terminal measurement in this representation. Then $r_L=v-w_L$ and $r_t=-w_t+G_{t+1}^\top w_{t+1}$ for $t<L$. Subtraction and telescoping give

$$
\|b_t-w_t\|\le\sum_{j=t}^L\|r_j\|\le\sqrt L\,\|r\|.
$$

A uniform radius of $1/3$ forces simultaneous approximation of every backward vector to within $1/3$. At radius $1/6$, each $\|w_t\|\le 7/6$. With orthonormal probes within each time, $\|\lambda\|_2^2=\sum_t\|w_t\|^2\le 49L/36$. Cauchy–Schwarz gives the promised bound on $B$.

## 6. Can deciding only the winner avoid the cost?

**A cut criterion for any circuit.** At any step $k$, let $P$ project onto the span of all probes selected at that step. Leave the true prefix through $k-1$ intact. Replace $x_k$ by a unit vector $z$ with $Pz=Px_k$, and run the true remaining steps on $z$. This satisfies all selected equations, even if every other step is enforced exactly. Its terminal sign is $b_k^\top z$.

Write $u=\|Px_k\|^2$, $w=\|Pb_k\|^2$. The smallest and largest possible signs under this substitution are

$$
\langle Pb_k,Px_k\rangle \ \pm\sqrt{(1-u)(1-w)} .
$$

The free component of $z$ has length $\sqrt{1-u}$ and can be chosen along or against the untested part of $b_k$. If the latter vanishes the two extremes agree. In particular, if $u,w\le 1/3$, the center has magnitude at most $1/3$ and the half-width is at least $2/3$. **Both promised answers survive.** Any proof using only the selected linear equations and normalization must therefore capture more than a third of at least one of these two squared projections at every cut. This is necessary. It need not suffice when several steps are relaxed together.

**An exponential obstruction for the implemented dictionary.** In each of $n$ independent blocks prepare two uniform bits $a,b$ with H and compute $ab$ into both $c$ and $d$ by two CCX gates. XOR all $c,d$ into a fresh output. The copies agree on every populated label, so the answer is immediately NO. The compiled reflection has $L=4n+1$. At $k=2n$, $b_k=x_k$ because they are unit vectors with inner product $s=1$. In the frame, $x_k$ is a product of the following blocks, with a zero output wire,

$$
(H\otimes H\otimes I\otimes I)\frac12\sum_{a,b}|a,b,ab,ab\rangle .
$$

The largest coordinate magnitude is $(3/4)^n$. Per block three inputs contribute at zero frequency to the zero-copy label, and every other nonzero coefficient has magnitude $1/4$. With $m$ coordinate rows at this cut, $u=w\le m(9/16)^n$. The explicit reflection $z=2Px_k-x_k$ gives sign $2u-1$. Hence even a promise-only decision from these constraints requires

$$
m>\tfrac13(16/9)^n .
$$

The uniform radius of section 5 requires $m\ge (8/9)(16/9)^n$ since squared approximation error is at least $1-u$.

**Changing the probes.** Across the controls versus copies partition, the largest squared Schmidt coefficient is $(3/4)^n$. The two copy labels per block have orthogonal control states of squared norms $3/4$ and $1/4$. The local H gates preserve these values. A span of $m$ probes of Schmidt rank at most $D$ lies in a left support of dimension at most $mD$ tensored with the right register. Projecting onto this larger space captures at most $mD(3/4)^n$. Thus even arbitrary adaptive product probes across this partition require $m>(4/3)^n/3$ for the promised decision. This argument allows nonorthogonal probes.

There is also a challenge with $\Delta_j=0$ for $j<k$ and $\Delta_j=2b_j/3$ thereafter. It obeys the norm and terminal conditions. Only step $k$ has a violation. Its maximum coordinate violation is $(2/3)(3/4)^n$. Even allowing every stabilizer vector as a probe gives at most $(2/3)(11/32)^{n/8}$ by the [fourth moment argument](backward_relations.md). Undo the two H gates, erase the duplicate with CX and apply H to the remaining product bit to obtain the cubic phase state per block. This last bound concerns the margin on this challenge. It gives no count of arbitrary nonorthogonal stabilizer probes and does not assert that greedy search reaches this particular challenge.

All these obstructions concern a proof restricted to selected amplitude equations and norms. The false history violates an untested part of the cut equation. The original circuit is easy precisely because one can use the equality of the two copies directly. No general classical lower bound follows.

## 7. Checks and next proof obligation

Run `python history_separation_checks.py` with assertions enabled in this directory. The [log](history_separation_checks.log) covers 17 interpolating histories, a 96-wire entangled path and its corruption, 16 dense mixed-state comparisons, the majority error endpoints, and direct propagation of the reflected histories for one through four blocks.

At 24 rows, all 1,650 reference probabilities lay inside the computed intervals and the independent verifier recovered every interval. There were 652 exact results, 63 further decisions on promised inputs, 15 conditional labels on inputs inside the excluded gap, and 920 open cases. The 15 conditional labels are not classifications of gap inputs. The finite checks exercise the implementation. The proofs above apply independently of the panel.

**Next proof obligation.** Retain a gate-derived restriction on what can occupy a cut. For instance, if an efficiently certified subspace contains the true prefix state and the remaining output observable has only one promised side on that subspace, its entire dimension can be handled together. The challenge is to derive, propagate and evaluate sufficiently strong restrictions in polynomial total work, including unsuccessful searches. The cut criterion explains exactly what goes wrong if the compiler keeps only selected amplitude equations and normalization. The general efficient decision problem remains open.
