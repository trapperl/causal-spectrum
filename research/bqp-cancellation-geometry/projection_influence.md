# Bounding all unresolved contributions together

[Earlier control grouping](surviving_controls.md) · [Gate analysis](projection_influence.py) · [Checks](projection_influence_checks.py) · [Executed results](projection_influence_checks.log)

**Question.** Can the gates bound the largest possible effect of everything still unknown, even when every conditional probability is different?

**Answer for a class of readouts.** Yes. A fresh independent fair bit can turn a conditional flip into a projection in the calculation of the output sign. The whole uncertainty can then be bounded by the geometry of a product of projections. The calculation does not simulate the data preparation, list the assignments of the fair bits, or compute the individual conditional probabilities.

For one accumulator, the following bounds hold before an optional final complement. A block is a consecutive set of tests proved to commute in a common frame.

| Number of commuting blocks | Worst-case upper bound on the probability of one |
| ---: | ---: |
| 1 | 1/2 |
| 2 | 9/16 |
| 3 | 5/8 |
| 4 | About 0.673284 |

The first three exclude YES under the promise. The fourth can admit YES. There is also a polynomial-time guarantee for **any number** of these tests with H, X and CX acting on the data between tests, including when the flips are stored on separate wires and combined by a final parity. An arbitrary earlier data preparation is allowed. The proofs and limits follow.

## 1. Which maximum?

The circuit has zero input, H, X, CX and CCX gates and a computational-basis output with probability $p$. The promise is $p\le1/3$ or $p\ge2/3$. We use $\mu=1-2p$ as in the [winding calculation](circuit_winding.md).

For a fixed circuit $p$ is a single number. At a boundary where the data state is unknown, ask how large $p$ could be over *all* such states. A certified interval also bounds the change between any two allowed preparations by its width. Bounding this range is sufficient for decision when the interval excludes a promised side. The formulas below give a worst case over permitted projection geometries. A particular circuit need not attain that worst case.

### Recognized gates

Pull the output backward through a trailing X and CX network, obtaining a parity and a constant. In the remaining circuit the parity wires must be accumulators. They start at zero, may be flipped by X, and otherwise appear only as targets of

$$
t \leftarrow t\oplus y_i b_i.
$$

The mask wire $y_i$ is prepared by H on zero and used only in this one CCX. The other control $b_i$ can be part of an arbitrarily entangled, evolving register. Each mask is private. Reusing one mask across gates invalidates the independent average. The implementation checks these conditions and absorbs unconditional X flips into the final complement. All other data gates remain.

### One accumulator

Expand the zero accumulator in the X eigenbasis. A flip leaves the plus component alone. In the minus component, fixing the mask to one applies $Z_{b_i}$ to the data. Fixing it to zero applies identity. The final Z measurement tests the real overlap of the two components. The private mask labels are orthogonal and traced out. Averaging each independently replaces its operation on the minus component by $(I+Z_{b_i})/2$.

Let $V_i$ be the product of data gates preceding test $i$, measured from the same initial boundary. In that frame write

$$
S_i=V_i^\dagger Z_{b_i}V_i,\qquad P_i=(I+S_i)/2.
$$

For an incoming unit vector $v$, pulling the common data evolution out of both components leaves

$$
\mu=\operatorname{Re}\langle v,P_m\cdots P_1 v\rangle.
$$

This remains true by linearity for mixtures and with spectator wires present. The projection product is a mathematical overlap, not a sequence of actual intermediate measurements. For fixed $T=P_m\cdots P_1$ the unrestricted maximum over incoming states is $(1-\lambda_{\min}((T+T^\dagger)/2))/2$. We avoid forming this matrix or computing its eigenvalues.

## 2. A bound from the angles

The product of commuting orthogonal projections is an orthogonal projection. Collapse each consecutive commuting block, leaving $k$ projections $B_1,\ldots,B_k$. If the running vector vanishes, the sign is zero. Otherwise start with $v_0=v$, normalize after each application, and let $\theta_j$ be the angle from $v_{j-1}$ to $v_j$ using the real part of the inner product. Orthogonality gives

$$
\|B_jv_{j-1}\|=\cos\theta_j.
$$

Only a negative overlap can give $p>1/2$. In that case let $\theta_{k+1}$ be the angle from $v_k$ to $-v_0$. All angles are at most $\pi/2$, they sum to at least $\pi$ by the spherical triangle inequality, and

$$
-\mu=\prod_{j=1}^{k+1}\cos\theta_j
\le \cos^{k+1}\!\left(\frac{\pi}{k+1}\right).
$$

The inequality follows from concavity of $\log\cos$ and monotonicity. Zero factors follow by continuity. Equal steps along a half-circle with projections onto successive lines attain the bound in unrestricted real geometry. The table uses $p=(1-\mu)/2$. The bound is uniform over the entire unresolved data state. The geometry is related to the numerical range result of [Jeong, Kong, Needell, Swartworth and Ward, Section 3](https://proceedings.neurips.cc/paper_files/paper/2023/file/d72ae75abaa70a3b19c5d4f436c680d1-Paper-Conference.pdf). We use the real-direction argument explicitly here.

### When the gates force loss of overlap

Suppose a sign stabilizing the preceding block's range anticommutes with the first test sign of the next block. Every vector in the preceding range has zero expectation of that next sign, by conjugation with the stabilizer. The first projection of the next block therefore retains exactly half the squared norm. The rest of that block cannot increase it. This forces a turn of at least $\pi/4$.

With $h$ such boundaries, $|\mu|\le 2^{-h/2}$. Four forced turns put the output inside $[3/8,5/8]$, outside both promises for one accumulator. For $k\ge4$ and $0\le h\le3$, a stronger one-sided bound is

$$
-\mu\le 2^{-h/2}
\cos^{k+1-h}\!\left(\frac{\pi-h\pi/4}{k+1-h}\right).
$$

To maximize the product, take the smallest total angle $\pi$ and equalize angles as far as their lower bounds permit. Since $\pi/(k+1)<\pi/4$, the constrained angles take their minimum and the remaining angles split the balance equally. This also follows by moving angle from a larger unconstrained value toward a smaller one and using concavity.

At $k=4$ even two forced turns give $-\mu\le 3\sqrt{3}/16<1/3$. The code rounds outwards using $3.14159<\pi$, $1/\sqrt{2}<0.707107$ and $\cos u\le1-u^2/2+u^4/24$ at the slightly smaller angle. It compares rational endpoints to the promise. Strict exclusion is required.

### Finding the blocks without expanding the tests

The code transports two binary spaces through data gates, starting each block afresh. They contain at most $2n$ independent rows each on $n$ wires.

* The outer space contains the Pauli labels in every transported sign of the current block. If no row has X displacement on the next control, every term commutes with that Z. This proves that the new test joins the block.
* The inner space records Pauli labels whose signed versions fix the transported block range. A row with X displacement on the next control certifies a forced turn. The unknown sign of the fixing operator does not affect anticommutation. If the outer test fails and no such row exists, start a new block without claiming a forced turn.

Insert the new Z into both spaces after the block decision. H exchanges X and Z coordinates, X changes only a sign and CX transports Pauli labels linearly. For CCX on $a,b;t$, only $x_a,x_b,z_t$ can cause a word to branch. For the outer space allow all changes in $z_a,z_b,x_t$ when branching is possible. This follows by writing CCX as H, CCZ, H on the target, since a diagonal gate can add only Z factors to a fixed displacement. For the inner space intersect with the three equations $x_a=x_b=z_t=0$. All remaining words commute with that CCX. These rules can lose useful information but preserve both containments.

All operations are linear elimination or scans on polynomial-size tables. With $L$ gates a loose bound is $O((L+1)(n+1)^3)$ bit operations for binary row work after wire compaction, plus polynomial-size rational arithmetic. No loop runs over the mask assignments.

**Unlimited Clifford case.** If the data gates between tests are H, X and CX, both spaces track exactly the span of the block's Pauli signs. Every new block forces a turn. For one through three blocks use the table. For four blocks use three forced turns. For five or more use the norm bound. In every case $\mu>-1/3$. Thus an uncomplemented promised input is NO. A complemented one is YES. A bound that excludes both means the input violates the promise.

## 3. Several accumulators require a different overlap

Combining the accumulators early can change the probability. For example apply H to the same data bit before each of three private-mask tests. Writing the flips to one accumulator gives $3/8$. Writing them to accumulators 1, 2, 1 and reading the final parity gives $5/16$. This discrepancy was caught by the direct simulation checks and is retained as a regression.

Expand all $d$ active accumulators in their X bases. Their measured Z parity pairs each pattern with its bitwise complement. For each pair, every mask-dependent sign appears on exactly one of the two sides. Independent averaging therefore projects on one side or the other. Write $T_R$ for the chronological projection product over tests whose accumulator belongs to a subset $R$. Then the sign before the constant flip is

$$
\mu=2^{-d}\sum_R \operatorname{Re}\langle T_R v, T_{\bar R} v\rangle.
$$

The solver never enumerates this sum. In a single term, the projections on one side run forward and those on the other side run backward in the combined product. Both subsequences keep the commuting portions of each chronological block. With $k$ original blocks and $m$ tests there are at most $\min(m,2k-1)$ blocks in this order. If both subsequences include the last block their adjacent parts merge at the turn. If one does not, it already has at most $k-1$ blocks. Use the corresponding uniform bound, padding with identity projections if necessary.

The two all-on-one-side patterns have total weight $2^{1-d}$ and use the original ordered bound. The remaining patterns can be bounded together. When all signs are Pauli in a common frame, the unlimited Clifford proof works in **every** order. The implementation takes the weakest of the one-, two-, three-, four- and longer-block Pauli guarantees as a common lower bound on the mixed signs. This establishes the promised decision for any number of accumulators in the Clifford case.

## 4. Exponentially many distinct conditional answers

Adapt the [previous first-zero construction](surviving_controls.md). Use an independent fair enable bit and a separate string of $m$ fair bits. Let $b_i$ indicate that the enable is on and the first zero of the string is at position $i$. Apply the private-mask flips $y_i b_i$ to the same accumulator. Conditional on the masks,

$$
p_y=\frac12\sum_{i=1}^m 2^{-i} y_i.
$$

Every one of the $2^m$ values is different. The earlier exact grouping needs all those distinctions. Here all tests commute, so the new calculation gives $p\le1/2$ in one block without calculating a single $p_y$. The promise rules out YES. The exact average $(1-2^{-m})/4$ independently verifies the result. Complementing gives YES. The tests reached 256 masks with signature rank 256 and no removable translations in the earlier implementation.

## 5. Why four unrestricted tests matter

Here is a circuit in the project's gate alphabet, with one accumulator, where the probability exceeds $2/3$. Start the three data bits in the uniform state $a$. Let $B$ project onto five of their eight labels and $A$ onto $a$. In the plane of $a$ and $b=Ba/\|Ba\|$, these are line projections with angle $\theta$ satisfying $\cos^2\theta=5/8$.

Use tests $B,A,B,A$. After each of the first three tests apply the reflection about its passing space. Each test is implemented by computing a rejection flag, using it with the private fair mask in CCX, and undoing the flag computation. A phase on rejection supplies the reflection. For $B$ reject exactly when the first bit and the OR of the other two are true. For $A$ use H on all three wires to change the basis and test for the all-zero label. Scratch is uncomputed.

In the common frame the four test axes are at $\theta,2\theta,3\theta,4\theta$ from $a$. Indeed each reflection about a line at angle $u$ maps direction $v$ to $2u-v$, and pulling the tests back through the preceding reflections gives these four angles successively. Hence

$$
\mu=\cos^4\theta\cos(4\theta)
=\frac{25}{64}\left(-\frac78\right)=-\frac{175}{512},
\qquad p=\frac{687}{1024}>\frac23.
$$

The solver abstains here. The exact simulation confirms this value. The first three stages taken on their own need not meet the promise.

**General decision reduction.** Use an arbitrary source output $S$ as an additional control on each rejection flag, computing the conjunction into a temporary wire before the masked flip, then uncomputing it. Leave the data reflections unconditional. When $S=0$ the accumulator stays zero. When $S=1$ it has the probability above. The two source labels remain orthogonal, so even for coherent sources with acceptance $q$ the answer is exactly $(687/1024)q$.

To preserve the original promise, first take five levels of independent three-copy majority of the original source. This uses 243 copies, a constant overhead. With $M(u)=3u^2-2u^3$ and $e=M^{\circ5}(1/3)$, direct rational substitution gives

$$
(687/1024)e<1/3,\qquad (687/1024)(1-e)>2/3.
$$

Monotonicity and complement symmetry prove the transfer. Thus a solver covering every promised circuit with even four unrestricted masked flips of this kind, allowing arbitrary data gates, already covers the original promised decision problem. This is an equivalence in difficulty for that coverage claim. It gives no impossibility result for polynomial-time classical computation.

## 6. Reproduction and scope

Run `python projection_influence_checks.py` in the research directory. Only the checks perform state simulation and explicit accumulator-pattern enumeration. The analysis uses the repository's [gate validator](bqp_experiment_v5.py). The comparison also imports [the earlier grouping code](surviving_controls.py).

* The native three-block example attains $5/8$. The four-test example and its controlled version were verified by exact simulation. The threshold calculation uses exact fractions.
* On 700 small random circuits generated to have this readout, the independently calculated overlaps matched direct output simulation and every interval contained the true probability. Of 226 promised cases the solver decided 222 and abstained on four. This includes all 108 promised cases with Clifford data gates and 114 of 118 with CCX allowed. Results on inputs outside the promise check interval validity only.
* The large first-zero examples compare rank, blocks and certified decisions. The formula proves the distinct conditional values for all sizes. The large tests never enumerate them.

The result bounds one-sided influence for a specific readout recognized from gates. Outside that readout the implementation abstains. The next useful target is to find gate-certified bounds on the angles between successive test subspaces when neither commutation nor anticommutation can be established. The four-test reduction explains why a guarantee for arbitrary such angles and preparations would be consequential.
