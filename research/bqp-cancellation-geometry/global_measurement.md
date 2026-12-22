# Combining an entire measurement before evaluating it

[Solver](global_measurement.py) · [Study and data](global_study/README.md) · [Direct checks](global_measurement_checks.py) · [Check log](global_measurement_checks.log) · [Original benchmark](scaling_challenge/README.md)

Next · [Testing the promise and proving order independence for affine summation](promise_width.md)

**Answer.** For a testable class of circuits the compiler can combine arbitrarily many overlapping nonlinear gates into a single quadratic sign calculation. On a promised input in this class the surviving quadratic part has binary rank at most two. A second method compiles a closed sign sum for every circuit, but its evaluation cost can grow exponentially with the number of variables that interact at an elimination step. Neither result establishes a general polynomial algorithm.

We use zero input and the native real gates H, X, CX and CCX. Let $U$ be the circuit, $p$ the probability of measuring one on wire $o$, and $s=1-2p$. NO means $p\le1/3$ and YES means $p\ge2/3$. All operations below are exact. The solver takes a gate list and a measured wire. It receives no track, reference value or phase decomposition.

## 1. Find a common coordinate system

The [earlier compiler](invariant_spaces.md) could spend its budget splitting a readout into questions on subsets of wires. Here a parity on a thousand wires is still one word. The [Clifford frame](influence_space.md) puts gates written at different times into common input coordinates.

Represent a signed real Pauli word by $(x,z,b)$ for $(-1)^b X^x Z^z$. Multiplication adds masks modulo two, and adds the extra sign $z\cdot x'$ when multiplying by $(x',z',b')$ on the right. Two words commute exactly when $x\cdot z'+z\cdot x'=0$ modulo two.

Remove gates outside the output cone and compact the wire indices. Read the gates in chronological order, accumulating H, X and CX into $C$. Store the images $C^\top X_i C$ and $C^\top Z_i C$. H exchanges two images. X changes one sign. CX multiplies the control X image by the target X image and the target Z image by the control Z image.

For a CCX on controls $a,b$ and target $t$, record the triple

$$
(A_j,B_j,D_j)=C^\top (Z_a,Z_b,X_t) C.
$$

The notation denotes three separate conjugations. These are commuting symmetric involutions within each triple. Let $R_j$ be minus one on their simultaneous negative eigenspace and plus one elsewhere. This is the conjugated CCX since a controlled X has negative sign exactly when both controls are one and the target is in the negative eigenspace of X. Moving each CCX through the accumulated $C$ gives

$$
U=C R_m\cdots R_1,\qquad P=C^\top Z_o C.
$$

Induction proves the factorization for arbitrary gate order. The test below concerns the recorded words in this frame, not the visual pattern of the gates.

## 2. One quadratic calculation

**Theorem.** Suppose all recorded words commute across all triples. The solver computes $s$ in deterministic polynomial time. The terminal word $P$ need not commute with them. No gate-by-gate enumeration of Pauli terms in the reflected measurement is required.

**Step A — combine the signs.** Use binary labels for eigenvalues, with one denoting minus one. On the joint eigenspaces with labels $l$, the product of the reflections has sign $(-1)^{F(l)}$ where $F$ is the XOR of the products of the three bits of each triple. Let $d$ mark precisely the words anticommuting with $P$. Moving $P$ through the product changes labels by $d$. Hence

$$
U^\top Z_o U=P\,(-1)^{F(l)+F(l+d)}.
$$

The sign on the right acts first. A triple with labels $a,b,c$ and flips $u,v,w$ contributes

$$
abc+(a+u)(b+v)(c+w)=u b c+v(a+u)c+w(a+u)(b+v)
$$

over the binary field. Thus one can add at most three products of affine forms per gate directly to a common quadratic expression. Repeated terms cancel before any sum is evaluated.

**Step B — determine which labels occur on the input.** By binary elimination choose commuting group words $G_1,\ldots,G_r$ with independent X masks spanning all recorded displacements. The remaining reduced words are signed diagonal checks. Each diagonal check acts by its known zero-input sign on the entire span of the vectors $G^y|0\rangle$, where $G^y=\prod_i G_i^{y_i}$, by commutation. Every recorded label is therefore an affine form $l_j(z)$ of the $r$ generator eigenbits $z$ on this span. Signs from multiplication are retained. The implementation checks new independent words against the existing generator basis. A dependent mask inherits commutation. This also checks the diagonal constraints, even if they disappear from the eventual sign sum.

The generator eigenbits have uniform distribution on zero input. Indeed every nontrivial product $G^y$ moves zero to a different computational label. Expanding a joint eigenprojector leaves only the identity term in its zero-input mean, giving $2^{-r}$ for each assignment. No ambient state vector is needed.

**Step C — close the measurement.** If the X mask of $P$ lies outside the span of the generator displacements, $P$ sends the whole span of the orbit to an orthogonal subspace, so $s=0$. Otherwise solve for $v$ making $P G^v$ diagonal. Let $b$ be the sign bit of that product. Then $\langle0|P=(-1)^b\langle0|G^v$. Combining the three steps gives

$$
\boxed{s=2^{-r}\sum_z(-1)^{b+v\cdot z+F(l(z))+F(l(z)+d)}.}
$$

The flip vector $d$ is computed on the original signed words. Computing those flips after dropping diagonal checks on zero input could change the result. The formula above only substitutes the orbit labels after forming the derivative.

**Step D — sum the quadratic without listing the assignments.** For a pair $x,y$ joined by a quadratic term, write the exponent as $xy+xL+yM+N$ with $L,M$ affine in the remaining bits. The average over $x,y$ is $(-1)^{LM+N}/2$. Each elimination leaves a quadratic expression. At the end a nonconstant linear sign averages to zero and a constant gives its sign. The implementation stores a symmetric binary adjacency matrix and a linear mask including the constant. It never constructs the cubic expansion in generator coordinates.

**Rank consequence.** Each paired elimination reduces the binary rank of the polar matrix by two. Translating $x$ by $M$ and $y$ by $L$ isolates the nonsingular pair $xy$ from the remaining quadratic $N+LM$ by an invertible affine change. Thus after $j$ pairs the original rank was $2j$ if no edges remain. The sign is zero or $\pm2^{-j}$. A promised sign has magnitude at least $1/3$, so $j\le1$. In this class the only possible promised probabilities are $0,1/4,3/4,1$. Low rank alone does not guarantee the promise since a leftover linear term can annihilate the mean.

**Cost.** With $n$ active wires and $T$ gates there are at most $3T$ recorded words and at most $2n$ independent binary masks. Each reduction, commutation check against a whole basis, and affine product update costs at most $O(n^2)$ elementary bit operations up to indexing costs. Paired elimination takes at most $O(n^3)$. The sweep and quadratic calculation fit $O(Tn^2+n^3)$ bit operations up to indexing, parsing and sorting, with $O(Tn+n^2)$ bits of mask storage. A rejection also fits the bound. The theorem includes the work of discovering the common coordinates. Compatible triples can overlap without a sparsity or locality assumption.

## 3. When the common coordinates fail

A conflict says the test above is unavailable. It makes no claim that the circuit itself is hard. The second route uses the project's [gate-to-phase construction](bqp_experiment_v5.py) on the complete product $U^\top Z_o U$. Conjugate flips by H to obtain diagonal signs. Give each internal Hadamard output a binary path variable. Both endpoints are zero. Each H contributes a quadratic sign and a factor $1/\sqrt2$. Each diagonal gate contributes a sign of degree at most three. The H count $h$ is even. Thus

$$
s=2^{-h/2}\sum_x(-1)^{f(x)} .
$$

This formula is for one output sign, with no component probabilities required.

**Eliminate compatible pairs first.** If the only monomial containing both $x,y$ is $xy$, the same identity works with arbitrary functions $L,M$ of other variables. In the unnormalized sum it contributes a factor two and replaces the pair by $LM$. Products of monomials use set union because bits square to themselves. The code only accepts replacements with a term-count bound no larger than the deleted count and degree bound at most four. A heap revisits affected pairs. Every accepted rewrite removes two variables. The number of terms never increases and the number of candidate insertions is polynomial. An unused variable contributes another factor of two.

**Combine overlaps before summing.** For a remaining variable collect every factor mentioning it. Multiply these factors on their joint set of variables, then sum over that variable exactly once. The result is one factor on its neighbors. By distributivity this preserves the full signed sum, including opposing contributions. Induction over the eliminations proves correctness. The order chooses the fewest neighbors, breaking ties by variable index.

For scopes of sizes $k_i$ including the eliminated variable, the number of joint assignments processed is $\sum_i 2^{k_i}$. Each requires additional work proportional to the number and indexing of its factors. Intermediate integers need only polynomial bit lengths because the factors combine disjoint sets of previously summed variables and each original sign has magnitude one. The order, folds and discovery are polynomial outside the table work. A logarithmic maximum scope suffices for polynomial cost with appropriate budgets. There is no proof of a logarithmic bound in general.

The experiment allows at most 16 variables per elimination scope and 2,000,000 joint assignments in total per circuit. If either would be exceeded the solver abstains before building that joint table. This cap does not count all elementary operations. Both methods are deterministic and use integer or rational arithmetic.

## 4. Check or use the code

Run from this research directory with Python 3.12. The compiler itself uses the standard library and the repository's gate module.

~~~python
from global_measurement import solve

gates = [('H',0), ('H',1), ('CCX',0,1,2)]
answer = solve(gates, 2)
assert str(answer['probability']) == '1/4'
~~~

Use **python global_measurement_checks.py** to compare 2,500 random native circuits and 600 randomly rotated commuting circuits against explicit state-vector simulation. The script also checks 400 quadratic averages and 400 more general eliminations against direct binary sums, including constants and isolated variables.

The [frozen study](global_study/README.md) separates success on commuting programs, bounded contraction, and failures at the width limit. This is a proof for a recognized class and an exact conditional algorithm on a wider class. No novelty claim or general complexity-class equality follows.
