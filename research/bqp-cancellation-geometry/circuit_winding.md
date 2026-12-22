# A winding number for the whole computation

[Previous gate inequalities](gate_inequalities.md) · [Negative-direction test](gap_sign.md) · [Evaluator](circuit_winding.py) · [Test log](circuit_winding_checks.log)

**Result.** One closed circuit construction has winding number one exactly when the geometry has a negative direction. Its determinant stays at least 1/3 away from zero along the whole loop for every promised input. It can be specified directly by the gates. All shorter closed-walk traces in the model below are blind to the computation. There is a global way to evaluate the winding using groups of paths and binary algebra. The number of groups is the outstanding cost.

The invariant makes a distinction between a whole computation and an interchangeable part. Even though the final answer is one bit, any exact summary that can replace a part in all larger computations has to distinguish the unitary actions up to global phase. This does not require writing down their matrices. Sections 5 and 6 give precise limits.

## 1. A loop made of gates

Let $U=G_L\cdots G_1$ act on n wires initially zero. Let P project onto the measured bit being one, $R=|0^n\rangle\langle0^n|$, and $p=\langle0^n|U^\dagger P U|0^n\rangle$. The project promises $p\le1/3$ or $p\ge2/3$. By the [earlier sign theorem](gap_sign.md), the second case is exactly when the filtered matrix $I-2EKE$ and the sparse quadratic form with proposal one each have one negative direction. In the first case both are positive definite.

Make a cyclic list of $m=2L+2$ steps, in execution order,

$$
G_1,\ldots,G_L,\quad (1-z)P,\quad
G_L^\dagger,\ldots,G_1^\dagger,\quad R.
$$

For each clock position j put step $B_j$ in block $(j+1\bmod m,j)$ of T(z). All other blocks are zero. This is a mathematical construction. The two special steps need not be physical gates. Every row and column has at most two nonzeros. The list, an elementary gate lookup and two bit tests specify the matrix without allocating its $m2^n$ rows. A cyclic sparse clock for circuit simulation has precedents in [Harrow, Hassidim and Lloyd](https://arxiv.org/abs/0811.3171) and [Janzing and Wocjan](https://theoryofcomputing.org/articles/v003a004/).

Define $D(z)=\det(I-T(z))$. Eliminate the clock positions other than position zero in forward order. The eliminated triangular block has unit diagonal. The only remaining block is identity minus the product for one full lap. Thus

$$
D(z)=\det(I-(1-z)R U^\dagger P U)
=1-(1-z)p.
$$

The last step uses the rank-one determinant formula. The formula derives the invariant. The gate specification of T uses no p.

As $z=e^{i\theta}$ travels counterclockwise, D traces a circle centered at $1-p$ with radius p. Its closest distance to the origin is $|1-2p|\ge1/3$. The point at angle zero is always 1. The winding number, the net number of turns about zero, is

$$
\nu=\frac1{2\pi i}\oint_{|z|=1}\frac{D'(z)}{D(z)}\,dz
=\begin{cases}0 & p<1/2,\\ 1 & p>1/2.\end{cases}
$$

For $p=0$ the loop is the point 1. For $p=1$ it is the unit circle. At $p=1/2$ the loop goes through zero and the winding is undefined. The linear polynomial is also just the probability-generating function of one output bit. See [counting statistics](https://arxiv.org/abs/1007.2687) for related generating functions. No claim of priority is made.

**What is invariant.** Moving the time cut, changing internal bases consistently, inserting a block and its inverse, and other transformations preserving the measured probability preserve the loop. Any continuous deformation of the loop that avoids zero preserves its winding. For example, a uniform error strictly below 1/3 in D on the unit circle suffices by straight-line interpolation. Conversely, the winding changes only if the loop meets zero during a continuous deformation. It is a property of the entire experiment, including initialization and readout, rather than a property of U in isolation.

### Conditioning

The global construction removes the tiny determinant magnitude of the previous filter. It also has a polynomial condition bound. A product of fewer than m consecutive steps has norm at most 2 on the circle. A full lap starting at any position is a rank-at-most-one matrix B with norm at most 2 and trace $(1-z)p$ by cyclicity. Therefore $B^2=(1-z)pB$ and

$$
(I-B)^{-1}=I+B/D(z),\qquad \|(I-B)^{-1}\|\le 7 .
$$

The blocks of $T^m$ are precisely these full laps. The identity $(I-T)^{-1}=(I+T+\cdots+T^{m-1})(I-T^m)^{-1}$ gives norm at most $14m$. Since $\|I-T\|\le3$, its spectral condition number is at most $42m$. This addresses sensitivity of the linear system. The dimension is still exponential. A small perturbation of every matrix entry need not give a small additive error in D.

## 2. The information first appears on a complete lap

For positive j less than m, $\operatorname{Tr}(T^j)=0$, while

$$
\operatorname{Tr}(T(z)^m)=m(1-z)p .
$$

A stronger statement holds. Fix the wires, output and gate count. Take any trace word using fewer than m step factors. Each step factor can be $T(z)$ or $T(z)^\dagger$ with its own z. Insert arbitrary diagonal clock weights tensored with identity on data, at any positions. For the same word and weights the value is independent of **all** the gates.

**Proof.** Expand only over clock positions. A contributing walk returns to its start. In fewer than m steps it has zero net winding around the clock, so every edge crossed is traversed equally often in each direction. It cannot visit both special edges. To connect the two across one side uses at least L ordinary edges plus both special edges, and every used edge would have to be traversed at least twice. Thus each walk uses an interval of ordinary unitary edges and at most one special edge. Choose a basis at each visited clock vertex to turn every ordinary edge there into identity. This is possible since the visited graph has no cycle. If there is a special edge, start with identity bases at its two endpoints and proceed outward. The special edge stays unchanged. The clock weights commute with these changes and the trace is unchanged. The remaining value is independent of the ordinary gates. For $m=2$ the only positive shorter length is one and its trace is zero. ∎

Even nonlinear processing of all these shorter traces cannot decide both outcomes. The claim fixes the observations. It does not cover algorithms that use gate entries separately, data-dependent insertions, the full lap, or a rewritten shorter circuit. Increasing expression depth by repeated squaring can describe a long word cheaply. The theorem counts step occurrences after expansion.

## 3. Reading the invariant without the clock matrix

For this circle, the single real value $D(-1)$ suffices. The [existing compiler](bqp_experiment_v5.py) forms the cubic Boolean phase of $U^\dagger Z_o U$ on the zero input. The standard [circuit-to-polynomial correspondence](https://arxiv.org/abs/1607.08473) gives

$$
D(-1)=2^{-h/2}\sum_x(-1)^{f(x)} .
$$

Here h is the even Hadamard count in the compiled expression. Free path bits need not number $h/2$. The denominator stays attached throughout.

The evaluator first removes variables with affine derivatives by exact summation. If $f=xA+B$ with A affine and both A and B independent of x, the sum over x is twice the remaining sign on $A=0$ and zero elsewhere. A nonconstant A determines one other variable by substitution. The optional general coordinate step uses the project's binary kernel search for such directions. Each successful step reduces the variable count and records its signed factor.

The remaining global computation is as follows.

1. Treat every cubic monomial as a three-element set. Greedily collect disjoint triples, take their union and delete redundant positions while preserving coverage. If k positions remain, every one of the $2^k$ assignments to them leaves a quadratic phase. A maximal disjoint family of size d needs at least d positions in any cover and supplies at most 3d here.
2. Each quadratic signed sum uses only binary algebra. A paired term can be eliminated by
$$
\sum_{x,y}(-1)^{xy+xA+yB+C}=2(-1)^{AB+C},
$$
where A and B are affine in the remaining variables. A final nonconstant linear sign sums to zero. Otherwise the constant determines the sign and free bits give powers of two.
3. Bound all unvisited groups together. Let r be the rank of a principal block of the binary polar matrix that stays fixed for every assignment. The code excludes endpoints of every quadratic coefficient that a pinned cubic could change. With v free bits the absolute sum of each group is at most $2^{v-r/2}$ before restoring the elimination factor. Squaring a quadratic sign sum and changing variables to a displacement kills every displacement outside the radical. The remaining fraction is at most $2^{-r}$, proving the bound.
4. Add and subtract the resulting bound for all unfinished groups from the running integer sum. Intersect with the known physical range. Stop if the interval rules out one promise region. A winding claim made this way relies on the original promise. If both labels remain possible at budget exhaustion, return no answer.

This is a global calculation on monomials. There is no intermediate quantum state or full clock matrix. The implementation reuses the earlier polynomial machinery. The integer sizes, cubic storage, binary elimination, cover and per-group calculations are polynomial in the input length. A streaming sweep uses polynomial space and at most $2^k\operatorname{poly}(n,L)$ time. If the discovered cover is logarithmic in input length, the method is polynomial. There is no universal logarithmic bound here.

## 4. Checks and costs

Run both commands from this directory.

```sh
python circuit_winding_checks.py
OPENBLAS_NUM_THREADS=1 python clock_winding_checks.py
```

The [global evaluator checks](circuit_winding_checks.py) use the standard library. The [clock diagnostics](clock_winding_checks.py) deliberately form small independent NumPy matrices for verification. See the [run log](circuit_winding_checks.log).

* 300 Boolean phases gave 773 quadratic groups. Every signed sum and the common rank bound were checked against enumeration.
* On the previous seed 42997, 83 of 200 circuits were promised. Both elimination orders returned the correct winding on all 83 with a 1,024-group budget. In the axis-first order all 83 finished their sums. The other order stopped early once. On panel index 155, counting from zero, one of two groups gave $D(-1)\in[0,1]$, enough to exclude YES. The other 117 circuits are excluded from the promised decision count.
* The archived 283-gate stress circuit, seed 2027, had 29 cover positions with the axis-first order. The run stopped unresolved after 1,024 of 536,870,912 possible groups. The separate reference gave $p=16607/65536$. This is a limit of this run, not a lower bound on that circuit.
* The independent clock checks verified 200 determinant and full-lap identities and tested conditioning on promised inputs. The 254 mixed shorter words on two opposite circuits agreed. The proof in section 2 covers arbitrary lengths.

## 5. Why the invariant cannot just be attached to each piece

Consider any exact block summary that permits replacing a block by another with the same summary in arbitrary larger circuits, including repeated uses on disjoint registers, with fresh wires. Assume only that every promised final decision is preserved. Then two blocks of the same width with equal summaries have the same unitary action up to global phase.

**Proof.** Call the two actions U and V and put $W=U^\dagger V$. If W is not scalar, there is a preparable vector x for which $|\langle x|W|x\rangle|<1$. If any computational basis vector is not an eigenvector, take that vector. Otherwise W is diagonal, and an equal superposition of two labels with different diagonal entries works. Such a superposition is prepared with X, H and CX, using one differing bit as a pivot.

Prepare x, use the unknown block, apply the fixed inverse of U and undo the preparation. With U the output is certainly all zero. With V the probability of all zero is $a=|\langle x|W|x\rangle|^2<1$. Use t independent copies and test whether any bit is one by reversible logic. Acceptance is zero in the first case and $1-a^t$ in the second. A finite t makes the latter at least 2/3. Both complete circuits are promised and require opposite windings. This contradicts interchangeable summaries. ∎

The number of repetitions can be large for very close blocks. This is a statement about exact reuse in arbitrary finite contexts. It does not assert efficient discrimination of every pair or require an exponentially long encoding. The gate list itself is a short lossless encoding. In the project alphabet the only scalar phases are ±1.

The conclusion is stronger than saying the winding bit alone fails to compose. Any summary that identifies two genuinely different actions must lose a possible future decision under the stated reuse requirements. A summary tailored jointly to the actual input and actual readout avoids that requirement.

## 6. A quantitative restriction on combining separate summaries

A different bound applies even to a single use with ordinary short gate lists. Suppose a prefix and suffix are summarized independently and combined by the sign of a real score

$$
s(A,B)=\sum_{j=1}^r a_j(A)b_j(B).
$$

The functions can be arbitrary and the nonzero score need only have the correct sign. Take m data wires and a zero target. Prefix x writes a binary string using X. Suffix y XORs the subset indicated by y into the target using CX. The correct positive-for-NO sign table is the $2^m$ by $2^m$ Walsh matrix $H_{xy}=(-1)^{x\cdot y}$. Each dot product is over the binary field. If desired, make both lengths exactly m using a disjoint dummy wire for unused gate slots.

The score table has rank at most r. Forster's [sign-rank bound](https://www.sciencedirect.com/science/article/pii/S0022000002000193) gives rank at least $N/\|H\|_{op}$ for any real matrix with that strict sign pattern, where $N=2^m$. Since $HH^T=NI$, this forces $r\ge2^{m/2}$. The checks verify all 1,364 prefix-suffix pairs and row orthogonality for m from one through five.

More generally if a d-coordinate prefix summary is combined by a real polynomial of degree at most k in those coordinates, with arbitrary suffix-dependent coefficients, expanding the monomials yields

$$
\binom{d+k}{k}\ge 2^{m/2}.
$$

For polynomial d, constant degree cannot suffice. In fact $(d+1)^k$ bounds the monomial count from above, so $k\log_2(d+1)\ge m/2$. The bound concerns a single strict polynomial sign test. Modular arithmetic, a comparison tree or a different nonlinear operation can evade it. The displayed X and CX computation itself is easy by binary elimination. This is a restriction on the combination rule, not on the whole decision problem.

## Conclusion

The negative direction has a stable whole-circuit index. The construction does not need to know the answer in order to define the loop. Reading the index is the computational problem. Short clock traces cannot reveal it, exact interchangeable summaries must preserve the block's action, and a fixed low-degree real combination of small separate summaries is insufficient. These results favor using the actual preparation and the actual readout together. They do not establish a deterministic polynomial-time evaluation of the index for arbitrary promised circuits.
