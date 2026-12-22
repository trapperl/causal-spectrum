# What the output promise can and cannot control

[Previous method](global_measurement.md) · [New pass](promise_width.py) · [Checks](promise_width_checks.py) · [Results](promise_width_checks.log) · [Frozen study](global_study/README.md)

[Next · Error correction after exhaustive cancellation](memory_test.md) · [Guide to the compiler tools](compiler_guide.md)

**Question.** When nonlinear gates fail the commuting test, does a decisive probability guarantee cheap evaluation of the full measurement?

**Answer for explicit tables.** No. For arbitrarily large $n$, a polynomial-size promised circuit forces at least $2^{2n-1}$ entries in one joint table, even after any invertible affine change of path bits and with any elimination order. The same examples require exactly $n+1$ independent parity restrictions to make the original phase quadratic.

**Answer for symbolic summation.** We can solve this entire family in polynomial time. More generally, for *every* cubic Boolean phase, exhausting all directions with affine differences gives a unique remaining problem up to affine coordinates, including its overall multiplier unless it cancels to zero. Thus there is no need to search orders for this part of the compiler. The complexity of the remaining problem is open.

The software found the exact probabilities on all 11 promised cases where V2 had abstained. This is an exploratory rerun of known misses. The [original score](global_study/README.md) stands.

## 1. A reduction with an order-independent result

Work over binary variables. For a phase $P$ of degree at most three write $Z(P)=\sum_x(-1)^{P(x)}$. The [gate compiler](bqp_experiment_v5.py) gives $s=1-2p=2^{-h/2}Z(P)$ from the real circuit $U^\top Z_o U$, with $h$ its compiled Hadamard count. The promise is $|s|\ge1/3$.

Let $D_uP(x)=P(x+u)+P(x)$. The third difference $T(u,v,w)=D_uD_vD_wP$ is an alternating trilinear form. Each square-free cubic monomial contributes the six permutations of its three distinct indices. Lower degrees vanish. Consequently $D_uP$ is affine precisely when $T(u,\cdot,\cdot)=0$. Such directions form the radical, a linear kernel. For every pair of indices put a row in a binary matrix, with a one in column $i$ if the triple obtained by adjoining $i$ occurs. Its kernel gives all these directions at once.

For a nonzero direction $u$ in that kernel, use the [affine cancellation rule](block_compiler.md). Only assignments on the affine set $A_u=\{x:D_uP(x)=0\}$ survive. Each pair there has equal phase. Replace the space by $A_u/\langle u\rangle$, keep the induced phase, and multiply the sum by two. The empty set gives zero immediately. One can implement the quotient by choosing a representative with a pivot bit zero and solving at most one more linear equation. This removes at least one dimension, keeps degree at most three, and involves no branching.

### Theorem. Every sequence of these steps has the same terminal result up to affine isomorphism

Continue until the empty-set cancellation occurs or the radical is zero, including in dimension zero. Keep the constant term of the phase. The terminal result consists of a cancellation marker or the accumulated multiplier and the residual phase on its affine space. A residual phase could still sum to zero by another identity.

**Proof.** Different sections of the same quotient give affinely equivalent phases. Consider distinct legal directions $u,v$ at one step. They are independent and $D_uD_vP$ is a constant $c$.

* If $c=0$, the two equations are invariant under both translations. After reducing by $u$, the nonzero class of $v$ still has affine difference on the quotient. Its equation is the restriction of the old one. Reducing in either order gives the same space $(A_u\cap A_v)/\langle u,v\rangle$, with the same phase and multiplier four. An empty intersection gives cancellation in either order, possibly at the first step.
* If $c=1$, translating by $u$ toggles the equation for $v$ and preserves the equation for $u$. Thus each surviving $u$ pair has exactly one representative in $A_u\cap A_v$. The same holds with the roles reversed. Either first step gives the phase on that very intersection, with multiplier two.

These comparisons commute with affine bijections. Induct on dimension. In the first case either first step can be continued to the common result, and induction makes all its continuations equivalent. In the second case the first results are already equivalent. This proves the claim.

**Cost and limit.** With $m$ original bits there are $O(m^3)$ possible monomials, $O(m^2)$ kernel rows, and at most $m$ successful reductions. A naive affine substitution produces at most $O(m^4)$ terms before collecting duplicates. Rebuilding and solving the binary systems after each step is polynomial, including the final unsuccessful search. The multiplier has at most $m+1$ bits. No choice of legal direction can rescue a large terminal dimension. Coordinate-only tests can stop too early. The theorem does not cover arbitrary rewrites, table orders or the number of later splits.

The implementation removes cheap coordinate directions first, then solves the full kernel. It uses the [shared parity search](joint_compiler.md) to find one parity that makes both slices quadratic when possible. Each quadratic sum uses [binary elimination](global_measurement.md). Only the optional fallback returns to V2 folds and tables.

## 2. A promised circuit with many noncommuting directions

Take $n=4,8,16,\ldots$ and a binary field $K$ of dimension $n$. Write $Q_i(x,y)$ for the coordinates of the field product $xy$. Each is a bilinear form on two $n$-bit registers. Any nonzero linear combination of them is nonsingular. Indeed with $x\ne0$, varying $y$ gives all field elements exactly once, so any nonzero output functional takes both values. The argument is symmetric in $x,y$.

For completeness, build the fields by doubling. Start over the two-element field with $c=1$ outside the image of $a\mapsto a^2+a$. Adjoin $t$ with $t^2+t+c=0$. This quadratic has no root and is irreducible. Use the old basis followed by its multiples by $t$. The next choice $tc$ is outside the new image because the coefficient of $t$ in $(a+bt)^2+(a+bt)$ is $b^2+b$. The last basis element thus always supplies the next $c$. The test generator implements this recurrence.

Prepare independent uniform data $x,y$ and a guard $g$ by Hadamards. Use $n$ zero scratch bits and a zero output. In order of $i$, compute each $Q_i$ into scratch bit $i$ using one CCX per monomial. Then for each $i$ use $g$ and scratch bit $i$ to control an output flip. Optionally flip the final bit by a fixed $e\in\{0,1\}$. There are $3n+2$ wires and at most $n^3+3n+2$ gates. All gates after preparation permute basis states, so this example has a simple independent probability check.

$$
p_0=\frac{1-2^{-n}}4,\qquad p_1=1-p_0.
$$

Indeed $x=0$ gives zero product. Otherwise the parity of the product bits is fair, independently of the guard. Both outputs are strictly promised. The unflipped example even has an immediate bound $p_0<1/4$.

In the [V2 frame](global_measurement.md) the first layer of CCXs records scratch $X_i$ and the second records scratch $Z_i$. Data, guard and output words commute with all recorded words. Each scratch pair anticommutes, independently of the others. Up to repeated and zero rows and columns the binary matrix of commutations is $n$ exchange blocks, of rank $2n$. V2's commuting route rejects.

## 3. What the original path sum actually contains

For scratch bit $i$ call the two phase bits on either side of the readout $u_i,v_i$ and its value during readout $r_i$. On the output use $a,z,b$, with $z$ at the middle measurement. Adjacent H gates between consecutive flips of the same target cancel. Each remaining H between path bits contributes their product. The two copies of each computed product therefore contribute $(u_i+v_i)Q_i$, scratch transitions contribute $(u_i+v_i)r_i$, and the output contributes the remaining terms below.

$$
P=\sum_i (u_i+v_i)(Q_i+r_i)
  +g(a+b)\sum_i r_i+z(1+a+b)+e(a+b).
$$

The path has $5n+4$ free bits. There are $4n+2$ Hadamards on the data and guard, $4n$ on scratch, and four on the output, so $h=8n+6$. The tests compare the full monomial set, variable mask and H count to the gate compiler.

**V2's initial fold cannot start in these coordinates.** For each quadratic pair, count the other terms touching each endpoint as $A,B$. The fold requires $AB\le A+B+1$. For $u_i r_i$ or $v_i r_i$ the counts are $d_i,3$ with $d_i\ge n$ by nonsingularity. For $za$ or $zb$ they are $2,n+e$. Every pair fails. There are no unused bits.

### Theorem. Every affine basis forces a large joint table

Here the table algorithm expands the transformed phase in square-free binary monomials, makes a sign factor per monomial, then combines all factors touching the next variable on their full joint scope. The new factor keeps the union of the other indices, as in V2. The theorem allows any initial invertible affine transformation and any ordering. It excludes additional symbolic simplification, including running new folds after changing coordinates.

Project the direction space onto $V=(x,y,w)$ with $w_i=u_i+v_i$, and separately onto $N=(g,a+b,\sum_i r_i)$. These projections are jointly surjective. The cubic form is the sum of the third differences of $w\cdot(xy)$ on $V$ and the product of three coordinates on $N$.

For every nonzero direction in $V$, contraction of the first form with that direction has binary matrix rank at least $2n$. If its $x$ part is nonzero, restrict the two remaining arguments to the $y,w$ registers. The off-diagonal blocks are multiplication by that nonzero element and its transpose, and the diagonal blocks vanish. The $y$ case is symmetric. For a nonzero $w$ part use the $x,y$ registers and nonsingularity of its output functional. The contraction of the second form has rank at most two, also after any pullback, since it is alternating on three coordinates.

In any new affine basis choose $3n$ coordinate directions whose $V$ projections are a basis. On their span the first projection is an isomorphism. For each chosen direction the contracted form on this span has rank at least $2n-2$ by the matrix rank inequality. Its nonzero rows correspond to other chosen variables sharing a cubic monomial with that variable. Hence each has at least $2n-2$ neighbors among the chosen variables.

The first of those variables eliminated still has all those neighbors. Eliminating other bits preserves edges among surviving variables in this table model. Its joint scope therefore has at least $2n-1$ bits. An exact zero scalar cannot end a promised calculation early. Thus an uncapped evaluation needs at least $2^{2n-1}$ entries in one step. The capped version may simply abstain. This is superpolynomial in gate count for this sequence.

### Corollary. Exactly $n+1$ parity restrictions are needed before symbolic summation

Fixing $x$ and $g$ suffices. For necessity let $S$ be the direction space of a nonempty affine slice on which the phase is quadratic. Its third difference vanishes. Let $W$ be the joint projection of $S$ into $V\oplus N$, and $A,B$ its projections to $V,N$. Projection cannot increase codimension. Suppose $S$ has codimension at most $n$. Then $\dim W\ge 2n+3$ and $\dim A\ge 2n$.

Write $t=3n-\dim A$. Pick a direction in $W$ with nonzero $V$ component. Restricting a bilinear form to $A$ loses at most $2t$ rank by deleting $t$ rows and columns in adapted coordinates. Pulling back from $A$ to $W$ preserves that rank by surjectivity. The first contraction on $W$ therefore has rank at least $2n-2t$.

* If $\dim B<3$, the second trilinear form vanishes there. This forces $t\ge n$, whence $\dim W\le 2n+2$, a contradiction.
* If $B=N$, the second contraction has rank at most two, forcing $t\ge n-1$. Thus $\dim A\le 2n+1$, and $W$ contains a nonzero vector supported only in $N$. Contract with that vector. The first term vanishes while the second is nonzero because $B=N$, another contradiction.

Consequently every nonempty branch ending in a quadratic restriction has codimension at least $n+1$. A pure partition into such slices needs at least $2^{n+1}$ leaves by counting assignments. This remains true for adaptive choices. The argument does not charge an algorithm that proves a whole slice cancels without evaluating it.

## 4. Why exact summation beats a partition

Sum $z$ first. Its two signs cancel unless $a+b=1$. Now each $r_i$ appears only with affine coefficient $u_i+v_i+g$. Summing all $r_i$ forces $v_i=u_i+g$. The remaining $a$ and the $u_i$ are free. These $n+1$ equations each discard the entire wrong side in one step. No nonempty slice has been assumed negligible.

The remaining phase is $e+g\sum_i Q_i$ on $2n+1$ bits. The accumulated factor is $2^{2n+2}$, so with the original normalization this is a uniform signed average. The radical is zero. A direction with nonzero guard component contracts to a nonsingular pairing on $x,y$. A nonzero data direction gives a nonzero pairing involving the guard. By the order theorem, every exhaustive affine summation reaches the same core up to affine equivalence.

One guard split now suffices. Its two quadratic ranks are zero and $2n$. Averaging gives

$$
s_e=(-1)^e\frac{1+2^{-n}}{2}.
$$

This recovers the independent probability formula. The algorithm sees only gates and an output wire. It never calls the field generator or uses the closed formula. The large rank in one branch is compatible with the promise on the whole circuit. The earlier rank-at-most-two theorem concerned a *single* normalized quadratic average.

## 5. Reproduction and evidence

Run **python promise_width_checks.py** from this directory with assertions enabled and Python 3.12. The checks use the standard library and existing project modules. The log records exact fractions and the proved scope lower bound. It never allocates a table of exponential size for the large examples.

| Field dimension | Wires | Gates without final X | Minimum entries guaranteed in one raw step | Core bits | Quadratic ranks |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 14 | 39 | $2^7$ | 9 | 0, 8 |
| 8 | 26 | 167 | $2^{15}$ | 17 | 0, 16 |
| 16 | 50 | 885 | $2^{31}$ | 33 | 0, 32 |
| 32 | 98 | 5,369 | $2^{63}$ | 65 | 0, 64 |
| 64 | 194 | 36,043 | $2^{127}$ | 129 | 0, 128 |
| 128 | 386 | 254,693 | $2^{255}$ | 257 | 0, 256 |

Both flip values were tested at each size. The old solver completed the two smallest circuits at $n=4$ and stopped on the other ten. The new pass finished all twelve without the table fallback. Independent state simulation was used at $n=4$ and the algebraic formula at every size. This construction uses a uniform preparation followed by reversible classical gates. Its size exercises the implementation, while the general order theorem covers phases beyond this construction.

For all 32,768 four-bit Boolean polynomials of degree at most three, the checks identify allowed directions using truth tables, explore every order with memoization, verify raw sums, and compare terminal phases by exhaustive affine bijections. They also check 50 random affine disguises of the small field example and 1,000 random native circuits against direct simulation.

### Exploratory rerun on the 47 V2 abstentions

The checks verify prediction file hashes, regenerate the gate lists and compare each input hash before evaluation. Only the new pass and its optional fallback are applied to the misses. The fallback **per attempt** retains the 16-bit scope and 2,000,000 assignment limits. This adds preprocessing and a new attempt after the earlier failure. It is not a rerun under the original combined resource budget or an independent holdout.

| Previous misses | Exact after affine summation alone | Exact with subsequent tables | Still unresolved |
| --- | ---: | ---: | ---: |
| Replay, all in gap | 3 | 13 | 5 |
| Fresh, all in gap | 4 | 9 | 2 |
| Stress, all promised | 3 | 8 | 0 |
| Total | 10 | 30 | 7 |

All 40 returned fractions matched the archived references. Eight of the 11 promised misses still needed the table route. The seven remaining abstentions were in the gap according to the references. An abstention does not certify a gap.

**Where this leaves the proof.** For the fixed gate-to-phase translation we can now speak of the residual affine equivalence class without guessing an elimination order. With residual dimension $m$, accumulated multiplier $2^j$, and $d=m+j-h/2$, the promise reads $|\mathbb E(-1)^{P_{\rm core}}|\ge 2^{-d}/3$. The exponent $d$ is invariant under the choice of exhaustive affine reduction. It need not be discarded when testing whether a residual phase has enough bias to force further structure. A general proof would need a polynomial-cost decision procedure on these reachable cores, including discovery of whatever additional structure it uses. Neither the raw width lower bound nor recovery of the archived misses settles that question or P versus BQP.
