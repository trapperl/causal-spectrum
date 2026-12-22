# How much subset search can a weighted square proof replace?

[Experiments and scope](focus.md) · [Exact algorithm](focus_weights.py) · [Previous integer checker](squares.py) · [Previous test](phases.py)

**Proof draft.** On an aligned graph of choices, suppose there is *some* vertex subset on which the earlier integer square test succeeds. There is a polynomial-time procedure that finds a checkable weighted contradiction without trying all subsets. It may find a different obstruction. The worst-case polynomial below is far too large for practical use. The default integrated search uses a small budget and can miss proofs.

This result concerns one certificate language on an explicitly given graph. It neither solves arbitrary coloring nor finds the smallest inconsistent set. It says nothing about the cost of recovering a graph from an arbitrary compressed representation.

## 1. Matrices allowed by the equations

There are $n$ rows and $k\ge 3$ labels. A choice of one label per row must give distinct labels at the ends of every edge. Let $A$ denote adjacency. Put $C=(k-1)I-A$. Work in the space of real symmetric matrices with the Frobenius inner product, counting each off-diagonal twice. Define

$$
L=\{W: W_{ij}=0\text{ for distinct nonneighbors},\ \langle C,W\rangle=0\}.
$$

For a coloring use the vectors $z_c(i)=k[\text{row }i\text{ takes label }c]-1$. The matrix $\sum_c z_c z_c^T$ agrees with $kC$ on the diagonal and the edges. Hence any $W\in L$ satisfies

$$
\sum_c z_c^T W z_c = k\langle C,W\rangle = 0.
$$

A positive definite $W$ contradicts this equality. The saved weights list the diagonal followed by the edges in lexicographic order of the selected local row indices. Replay checks their integer types, the inner product, the graph coordinates and positive definiteness.

This is a form of the classical semidefinite relaxation for [strict vector coloring and the Lovász theta number](https://link.springer.com/article/10.1007/s00454-017-9899-2). Our search uses a projected perceptron. For context on such methods see [Peña and Soheili](https://arxiv.org/abs/1512.06154). The argument here gives explicit arithmetic and a bound relative to the checker already in this project. No priority claim is intended.

## 2. An exact separating direction

Store only diagonal and edge entries. To check a symmetric integer matrix, perform symmetric elimination in natural order using the fraction-free recurrence

$$
a'_{jl}=\frac{p a_{jl}-a_{ij}a_{il}}{p_{\rm prev}},\qquad j,l>i,\quad p=a_{ii},
$$

starting with previous pivot one. Each trailing entry after $i$ eliminations is the determinant of the submatrix consisting of the first $i$ rows and columns bordered by the specified row and column. Indeed the ordinary Schur complement of the leading block is that bordered determinant divided by the leading determinant, by block elimination. Substitution into the next Schur step gives the displayed recurrence and exact division. All earlier pivots are positive.

If all pivots are positive the matrix is positive definite. At the first nonpositive pivot, take that variable equal to one, all later variables zero, and solve the previous triangular rows backwards so that all earlier completed squares vanish. The pivot divided by the preceding positive determinant is the resulting quadratic value. Clearing denominators gives a nonzero integer $v$ with $v^T W v\le0$. All minors have polynomial bit length by the determinant bound from the product of row norms. The rational back substitution solves the leading linear system, so its reduced fractions also have polynomial bit length by the determinant formula for a linear solve.

## 3. Learn weights from failed checks

Assume there exists $Y\in L$ of Frobenius norm one with least eigenvalue at least $\rho>0$. Start at $W_0=0$. If the test succeeds, return the weights. At failure number $t+1$, let $B=vv^T/(v^Tv)$ for the separating direction above. It has Frobenius norm one, $\langle W_t,B\rangle\le0$ and $\langle Y,B\rangle\ge\rho$.

Round each entry down on a dyadic grid of denominator the first power of two strictly greater than $8n(t+1)$. Call the result $R$. The error norm is at most $1/(8(t+1))$. Add the orthogonal projection of $R$ onto $L$ to $W_t$. Projection zeros nonedges and then subtracts $C\langle C,R\rangle/\langle C,C\rangle$. Since $C$ itself vanishes off the supported positions, nonedges need never be computed. All iterates can be kept as integers over the current grid denominator times $\langle C,C\rangle$. The denominators are nested, and a common positive scale changes neither the pivot signs nor the separating property.

Each update has norm below two, so $\|W_t\|_F\le2t$. Its inner product with $W_t$ is at most $2t/(8(t+1))\le1/4$, and its squared norm is at most $(9/8)^2$. Thus $\|W_t\|_F^2\le 3t$. On the other hand,

$$
\langle Y,W_t\rangle\ge t\rho-\frac18\sum_{i=1}^t\frac1i\ge t\rho-\frac14\sqrt t.
$$

The last bound uses $\sum_{i=1}^t i^{-1/2}\le2\sqrt t$. Cauchy–Schwarz rules out $t\ge9/\rho^2$ failed updates. Entries have bit length polynomial in the input size and $\log(t+1)$. This also supplies a practical stopping rule with a smaller budget. Exhaustion means only that this run was inconclusive.

## 4. Why a hidden accepted subset gives a sufficient margin

A general strictly positive integer matrix might have exponentially small relative margin. Here the conservative downward rounding in the **particular old checker** supplies an extra bound.

Suppose a subset $S$ of size $s$ passes `phases.positive`. It has at least one edge and $s\ge2$. Let $H$ be its integer input matrix including the $2^{40}$ scaling inside `squares.positive`. It is a positive multiple of $2m_S I+s(k-1)A_S$, so its zero extension is in $L$. Every entry has absolute value at most

$$
U=2^{40}(1+n^2)n(n+k).
$$

The first diagonal pivot $p$ satisfies $1\le p\le U$. At that step the checker replaces the true Schur complement by itself minus $E=rI-F$, where $r=s-1$ and $F$ consists of the fractional parts of the subtracted products divided by $p$, reflected symmetrically. Each lies between zero and $1-1/p$. By diagonal dominance $E\succeq(r/p)I$. Subsequent steps also subtract positive semidefinite corrections. Successful pivots therefore imply that the true first Schur complement dominates $I/U$.

Write the first row after the pivot as $p b^T$. Then $\|b\|^2\le n U^2$. Completing the square for a vector $(x,y)$ gives a lower bound

$$
(x,y)^T H(x,y)\ge U^{-1}\big((x+b^Ty)^2+\|y\|^2\big).
$$

Since $x^2+\|y\|^2\le 4n U^2((x+b^Ty)^2+\|y\|^2)$, the least eigenvalue of $H$ is at least $\delta=1/(4nU^3)$.

Zero extension alone leaves zero directions outside the unknown subset. For the existence argument only, write $P_S$ for the diagonal indicator of $S$ and set

$$
Z=\operatorname{embed}(H)+\frac\delta2\left(\frac{s}{n}I-P_S\right).
$$

The correction is diagonal of trace zero. Thus $Z\in L$, including when the graph has arbitrary extra edges to the exterior. Its smallest eigenvalue is at least $\delta/(2n)$ and its Frobenius norm is at most $2nU$. Normalization gives $\rho\ge 1/(16n^3U^4)$. **The algorithm never needs $S$, $H$ or $Z$.** It can use the bound computed from $n,k$ alone.

Consequently `focus_weights.find(g,k,focus_weights.bound(len(g),k))` suffices whenever any induced subgraph passes the old integer square test. The support can be trimmed by trying each vertex deletion and keeping only successful deletions. This uses at most $n+1$ searches. At the theoretical budget, if a proper subset of the final support passed the old test, a vertex outside that subset would have been removable when tried, a contradiction. The returned weighted support can still be larger than another weighted proof elsewhere. The claim is relative to the old test. The same embedding argument works for a permitted subgraph whose edges are a subset of the available edges.

## 5. Why this cannot prove universal progress

Take the 21 two-element subsets of seven elements. Join disjoint pairs. A color class is a pairwise intersecting family. Either all its pairs contain one point or the family is contained in a triangle. To see this, two distinct intersecting pairs can be written $ab,ac$. A pair missing $a$ must be $bc$, and no fourth distinct pair meets all three. Singleton and empty classes fit in a star.

A star has at most six pairs. Two or more nonstar classes give at most $2\cdot 3+2\cdot 6=18$ pairs. Three stars cover at most $21-\binom42=15$, and a triangle can add at most three. Four stars leave at least $\binom32=3$ pairs uncovered. Four labels are impossible.

Yet use centered incidence vectors $u_S=1_S-(2/7)\mathbf1$. Their squared norm is $10/7$ and disjoint pairs have inner product $-4/7$. Normalize them to unit length. Their edge inner product is $-2/5$. Append a common coordinate by taking the direct sum of $\sqrt{20/21}$ times each normalized vector and the scalar $\sqrt{1/21}$. The new unit vectors have edge inner product $-1/3$. Their Gram matrix agrees with $C/3$ on the diagonal and edges. Its inner product with any $W\in L$ is zero, impossible for positive definite $W$ since the Gram matrix is positive semidefinite and nonzero. The vectors restrict to every subset, including any selection of edges.

This is a limit even with arbitrary real weights and unlimited time for this test. The simple star-or-triangle argument suggests looking next for constraints on whole sets of jointly compatible choices.
