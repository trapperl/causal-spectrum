# How many questions make all the products linear?

[Research solver](nonlinear.py) · [Verification](nonlinear_checks.py) · [Output](nonlinear_checks.log) · [Sudoku index](README.md)

The [joint compiler](../joint_compiler.md) combines constraints using helper bits. The [parity compiler](../parity_sets.md) searches for XORs of bits that make the combined calculation quadratic. Sudoku supplies extra structure. Each nonlinear equation left by the [binary solver](sudoku.py) is a product of two affine forms. We can use that structure to price **all** the products together.

* A polynomial-time pass bounds the minimum number of fixed parities within a factor of two. The bound includes arbitrary mixtures of data and helper bits.
* The exact minimum $d$ can be found in $3^d$ times a polynomial. After that, $2^d$ linear systems give the completion count and every forced placement. This is polynomial time whenever $d$ is logarithmic in the input size.
* Uniqueness alone cannot guarantee small $d$. Even adaptive trees asking bounded-degree nonlinear questions face a size obstruction under the binary proof rules in section 4.

These are proof drafts. The guarantees concern a specified representation and specified proof operations.

## 1. Price the products together

Begin with single choices. Over the binary field each group must have odd parity and every pair in it must have product zero. Together these conditions mean exactly one. Solve the linear equations, combine the products to extract any further affine equations, and repeat as in [the original solver](README.md). Retain the products themselves. Free binary coordinates $x$ now describe each surviving indicator as an affine form. The remaining checks have the form

$$
q_j(x)=(a_j(x)+u_j)(b_j(x)+v_j)=0,
$$

where $a_j,b_j$ are linear and $u_j,v_j$ are constants. Each solution corresponds to one completion because the free coordinates parameterize the affine space injectively. Any extra affine equations $q_j=0$ can also be retained.

Choose a space $C$ of linear questions and fix answers to a basis. The unfixed directions are $H=C^\perp$. The quadratic part of a product on every such slice disappears exactly when its two linear parts restricted to $H$ are dependent. Indeed its second difference on directions $s,t$ is

$$
a_j(s)b_j(t)+a_j(t)b_j(s).
$$

If the forms are independent on $H$, two directions realize the pairs $(1,0),(0,1)$. Otherwise this expression always vanishes. Over the binary field the restricted forms are dependent exactly when one vanishes or both agree. Ignore pairs already dependent. For every other product the condition is

$$
C\text{ contains at least one of }a_j,\ b_j,\ a_j+b_j.
$$

This means that fixing the first factor, the second factor or their XOR suffices. One question can satisfy many products, including through linear combinations of previous questions.

**Quick bound.** Scan the two-dimensional spaces $\langle a_j,b_j\rangle$. Maintain their selected sum $S$, initially zero. Whenever the next plane intersects $S$ only at zero, add the whole plane. All skipped planes still intersect the final sum. If $r$ planes were selected, they are in direct sum, so any successful question space contains at least $r$ independent vectors, one from each. The sum itself works and has dimension $2r$. Thus $r\le d\le 2r$. Only Gaussian elimination and a single scan are needed.

**Exact discovery.** At any incomplete choice of $C$, take one unhit plane. Every successful extension contains at least one of its three nonzero vectors. Try each, adding one dimension and reducing modulo the updated space. This is complete by induction. Try depths from $r$ up to the supplied limit or $2r$, whichever comes first. Through depth $h$ the total nodes over all these searches are $O(3^h)$ by a geometric sum. Each node costs polynomial work. Equivalently, one may use $S$ directly at a cost of at most $4^d$ slices with no optimization search.

**Evaluation.** For each assignment to the selected parity basis, apply its affine substitution to the original products, retaining the constants. In Boolean arithmetic $z^2=z$ and $z(z+1)=0$. Solve the resulting linear equations. An inconsistent slice contributes zero, and a slice with $t$ remaining free bits contributes $2^t$. A placement is possible on that slice if its reduced expression is nonzero, and forced if it is identically one. Union the possible sets and intersect the forced sets over consistent slices. Distinct slices are disjoint. All counts have polynomial bit length. No candidate-by-candidate feasibility queries are needed.

## 2. Could the quantum compiler ask fewer questions?

Introduce a fresh selector $y_j$ for each check and form $P(x,y)=\sum_j y_j q_j(x)$ over the binary field. Summing $(-1)^P$ over all selectors gives zero if any check fails and $2^{\#\text{checks}}$ otherwise. This is the exact [joint construction](../joint_compiler.py). Adding any degree-at-most-two phase does not affect the following degree claim.

**Claim.** The smallest number of independent parities on $(x,y)$ making $P$ quadratic on every slice is exactly $d$ from section 1. This remains true under invertible affine changes of the joint coordinates.

A data-only solution makes each check affine, so $d$ questions suffice. Conversely, let $W$ be the common kernel of $h$ successful mixed questions in $V\oplus Y$, the data and selector spaces. Write $H$ for its projection onto $V$ and $K=\{y:(0,y)\in W\}$. If $H$ has codimension $c$ in $V$, then $K$ has codimension $h-c$ in $Y$ by rank-nullity.

Let $B_j$ be the second difference of $q_j$. The third difference of $P$ vanishes on triples from $W$. Take one pure selector direction $(0,k)$ for $k\in K$, and lift any $s,t\in H$ to two directions in $W$. The third difference gives

$$
\sum_j k_j B_j(s,t)=0 .
$$

Consequently the map $y\mapsto\sum_j y_j B_j|_{H\times H}$ has rank at most $h-c$. Pick a basis of its image from the individual restricted forms. For each basis member restrict $H$ further by setting its **first factor's linear part** to zero. This kills that member on the smaller space. By linearity it kills the entire image there. The resulting data subspace has codimension at most $c+(h-c)=h$, so $d\le h$.

The proof uses the fact that each basis member comes from one product. An arbitrary quadratic can require more than one restriction. Affine changes preserve the minimum because parity slices pull back to parity slices with the same codimension. The argument does not cover nonlinear changes of variables, arbitrary new checks or early stopping after detecting an inconsistent slice.

## 3. Which problem is expensive?

The [recorded run](nonlinear_checks.log) finds 44 independent planes in direct sum on the third original puzzle after the existing binary preprocessing. Thus even optimally mixing selector bits needs at least 44 independent questions to guarantee a quadratic joint phase on every slice. Fully enumerating the answers would cost at least $2^{44}$ slices. The [earlier solver with learned pairs](pairs.log) already solves that same puzzle. The bound prices **full linearization in this representation**, not the puzzle or the work needed to decide its answer.

For the theoretical unique family we can go further. We need a way to charge adaptive proofs, including extremely unbalanced ones.

## 4. A size bound for adaptive nonlinear questions

Use the Boolean polynomial calculus over the binary field in [the uniqueness note, section 2](uniqueness.md). A line denotes a polynomial equal to zero, with Boolean powers reduced. One may add lines or multiply by a variable within the degree bound. All degrees below are in the original placement variables.

Consider a tree proving inconsistency of some equations. At a fork ask any polynomial $p$ of degree at most $k$ and add $p=0$ or $p+1=0$ to the corresponding child. The choice may depend on every previous answer. Permit arbitrary deductions of degree at most $D$ at each node, with $D\ge k$. Each leaf must derive $1=0$. Count the leaves of the actual tree, including early contradictions. Assume $k\ge1$.

**Claim.** A tree with $L$ leaves gives a single polynomial calculus refutation of degree at most

$$
D+k\lfloor\log_2 L\rfloor .
$$

**Proof by induction on the tree.** A leaf is immediate. At an internal node, first keep the node's ordinary deductions. Let $A$ be the degree-at-most-$k$ indicator of entering the smaller child, either $p$ or $1+p$. The smaller child assumes $1+A=0$. By induction it has a refutation under that assumption. Multiply each line of that refutation by $A$.

* The added assumption becomes $A(1+A)=0$, an identity in the Boolean ring.
* For each inherited premise, derive the multiplied line by expanding $A$ into monomials, multiplying one variable at a time and adding. This adds at most $k$ to the degree.
* Additions still work and variable multiplications commute with the common factor. The final line is $A=0$.

The smaller child has at most $L/2$ leaves, so the extra degree fits the claimed bound. The derived line $A=0$ is exactly the larger child's assumption. Append its inductive refutation directly, with **no** extra degree on that side. This proves the claim. The proof bounds degree alone and makes no efficiency assumption about expanding $A$.

**Apply the claim to unique boards.** Take the [existing torus construction](uniqueness.md) with parameter $m$ and append the assumption that the active switch placement is one. This is the wrong value. The earlier proof's linear map sends that placement to the same function as the constant one. Thus the extra equation maps to zero just like the axioms, while the contradiction $1=0$ still fails the test. For every integer degree $e\ge2$ with $3e<m$ a refutation is impossible. Hence for $D\ge2$,

$$
D+k\lfloor\log_2 L\rfloor \ \ge\ \lceil m/3\rceil .
$$

For fixed $D,k$, this requires exponentially many leaves in $m$, even if every branch picks different questions. The construction has $O(m^2)$ bounded-size local gadgets, including the total wiring to distribute the switch. Taking the smallest allowed powers of two in the padding gives box side $O(m^2)$ and at most $O(m^8)$ cells. The leaf bound is therefore superpolynomial in explicit board size.

For the fixed parity solver we can take $k=1,D=2$. Free coordinates can be chosen as original nonpivot indicators. Linear substitution in a product uses degree at most two, as shown in the earlier note. After the chosen questions every leaf has only affine equations left, including the wrong switch assumption. Gaussian elimination refutes each leaf. Even an inconsistent slice can simply stop. With at most $2^d$ leaves this forces $d\ge\lceil m/3\rceil-2$ for this family. Section 2 transfers this lower bound on the minimum fixed dimension to mixed selectors.

**Scope.** A tree here is a proof ruling out a wrong value. A procedure given a uniqueness promise that merely finds one completion need not produce such a proof. Shared conditional calculations in a directed acyclic graph can have many more leaves when unfolded. The argument does not bound their stored size, nor does it handle unrestricted new variables, unbounded-degree operations or arithmetic in another field. Indeed the [modulo-three solver](thirds.py) already succeeds on this construction.

## 5. Reproduce and use

From the parent research directory run the following with assertions enabled.

~~~sh
python -m sudoku.nonlinear_checks
python -m sudoku.sudoku_checks
python -m sudoku.pair_checks
~~~

The first command compares all 128 subsets of the seven two-dimensional spaces in three binary dimensions against the [original mixed search](../parity_sets.py). It checks counts and both placement masks on every four-clue subset of one complete 4×4 board against filtering all 288 completions. These are implementation checks. The proofs above do not depend on the experiments.

~~~python
from sudoku.nonlinear import prepare, packing, solve
from sudoku.sudoku import read
from sudoku.sudoku_checks import EXAMPLES

grid = tuple(map(int, EXAMPLES[2]))
system = prepare(grid)
if system is not None:
    upper = len(packing(system.planes))
    print(upper // 2, upper)   # 44, 88

result = solve(grid, limit=8)
if result is None:
    print("Control budget exceeded")
elif not result.count:
    print("No completion")
elif result.count == 1:
    print(read(9, result.forced))
else:
    print(result.count, "completions")
~~~

The depth limit caps the number of parities, not elapsed time. The exact optimization can take exponential time within that limit. This is a research solver. The browser game is unchanged.

## 6. What would get past the tree bound?

The [reuse compiler](../reuse_compiler.md) suggests a different accounting question. Can many incompatible assumptions share a single calculation without sharing a false conclusion? A useful proof would specify an efficiently computable description of what a subproblem still needs, show that equal descriptions allow the same answer to be reused, and bound the total number of descriptions **generated**, including rejected ones. A small number of successful leaves alone gives no such bound. The [integer projection](arithmetic.md) is another available operation outside the binary proof model.
