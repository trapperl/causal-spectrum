# A total cost bound for the parity method

[Strategy verdict](strategy_verdict.md) · [Original product reduction](nonlinear.md) · [Proof status](proof_status.md) · [Finite checks](total_work_checks.py)

**Verdict.** One fixed procedure decides every positive exact-one instance. Its total cost is at most $O(N^4 3^p)$ in the indexed bit model below. The exponent $p$ is computed by elimination before searching. The procedure can take all $3^p$ attempts on impossible inputs of size polynomial in $p$. This closes the polynomial worst-case claim for this traversal.

There is a second result. On possible inputs, the traversal already takes polynomial time in the size of the **smallest** exact sum of parity signs supported on solutions, even if nobody supplies that sum. A short sum of this kind cannot explain how to get past the large packings. This is a statement about explicit linear parity expansions in the given coordinates. It leaves factored expressions, nonlinear coordinates and other algorithms open.

This is a proof draft. The analysis starts from the existing [plane packing argument](nonlinear.md#1-price-the-products-together). The three-way traversal and the comparison with optimal parity expansions below are separate from the frozen Python classifier.

## 1. The input and the algorithm

Let $N$ be one plus the explicit input bit length. Number the occurring Boolean variables consecutively. For every positive exact-one triple $(x,y,z)$ impose, over the binary field,

$$
x+y+z=1,\qquad xy=0.
$$

Odd parity allows one or three true positions. The product rules out three. This works also for repeated positions. Eliminate the linear equations. If inconsistent, reject. Otherwise parameterize their solutions bijectively by $u\in\mathbb F_2^r$. The remaining conditions are

$$
A_j(u) B_j(u)=0,
\qquad A_j(u)=a_j\cdot u+\alpha_j,\quad B_j(u)=b_j\cdot u+\beta_j.
$$

An affine product, meaning a product with dependent linear parts, can be incorporated as a linear equation. In the procedure analyzed here, do this until stable, reparameterizing after each rank increase. Over Boolean inputs $v^2=v$ and $v(v+1)=0$. Reject any contradiction. Each rank increase removes at least one free bit. The following traversal also works on a residual product system supplied directly, including leftover affine checks.

**Pack.** Start with the zero space $U$. Scan the products in input order. Select a product exactly when adjoining its two linear parts increases the dimension of $U$ by two, and then enlarge $U$ by both. Keep the actual selected factors including their constants. Let $p$ be the number selected. Thus $\dim U=2p\le r$. This $p$ counts independent pairs of linear forms. The distinct packing in [the strip pass](strip_theorem.md) counts disjoint triples.

**Branch.** Assign the two values of each selected factor pair in turn. Try only $(0,0),(0,1),(1,0)$. Do no internal pruning. At a leaf, impose all these affine values and reduce all the other products. Solve the resulting linear system. For decision one can stop at the first consistent leaf. For counting, add the sizes of the affine solution sets at all leaves.

**Why every leaf is linear.** Every skipped pair has rank at most one modulo the final $U$, because that was already true when skipped. Restricting to fixed values of the selected factors kills $U$ in the linear parts. Thus in every remaining product one factor is constant or both have the same linear part. The product is affine in either case. Independence of the selected $2p$ forms makes every proposed assignment to them consistent before the other checks. Every true solution occurs in exactly one leaf.

## 2. Charge the entire computation

Use arrays of bits with $O(\log N)$-bit indices. Even charging $O(\log N)$ per indexed bit operation suffices. A dense elimination or change of coordinates on $O(N)$ rows of $O(N)$ bits costs $O(N^3)$ indexed bit operations. Maintain an incremental basis for packing, testing two rows at a time. This takes $O(N^3)$ indexed operations in total. At one leaf a constant number of dense eliminations and evaluations suffices. A solution count requires at most $r+1$ bits. Counters, copying the path and constructing one witness fit in the same per-node allowance.

For the initial closure, maintain the current affine forms instead of repeating dense elimination. Once the initial linear equations are eliminated, scan all products for dependence in $O(N^2)$ indexed operations per round. On finding a new independent affine equation, solve for one free bit and substitute into all $O(N)$ stored forms, also in $O(N^2)$ indexed operations. Restart the scan. Preserve the forms for the original variables. There are $O(N)$ rounds. Use this implementation for the stated bound.

Take $C N^4$ as a uniform upper bound for the one-time preprocessing and separately for the nonrecursive cost of any node. With $h$ pairs still unassigned give the node budget

$$
B(h)=C N^4\frac{3^{h+1}-1}{2}.
$$

Then $B(0)=C N^4$ and $B(h)=C N^4+3B(h-1)$. The children collectively fit, including on a negative input. The whole run costs

$$
T\le C N^4+B(p)=O(N^4 3^p), \qquad p\le \lfloor r/2\rfloor.
$$

A depth-first implementation uses polynomial space. This is a bound on a specified implementation, with no oracle for finding good branches or a favorable scan order. The polynomial exponent is conservative.

**Why there is no universal polynomial here.** Every impossible residual instance makes this traversal process all $3^p$ leaves. To see that $p$ can grow linearly in the number of free bits even on such inputs, take $2q$ bits, $q\ge2$. For every distinct pair $i<j$ impose

$$
x_i x_j=0,\qquad (1+x_i)(1+x_j)=0.
$$

These require all the bits to differ pairwise, which is impossible. The planes are the coordinate pairs of a complete graph. Every maximal matching is perfect, so every scan has $p=q$. No individual product is affine. There are $O(q^2)$ checks.

For literal positive triples use $E(F,F,T)$ to fix zero and one, $E(x_i,\bar x_i,F)$ for complements and $E(x_i,x_j,s_{ij})$, $E(\bar x_i,\bar x_j,t_{ij})$ with private last bits. The parity equations determine the private bits. The product $F^2=0$ fixes $F$, the complement products then vanish, and the indicated pair products remain. An invertible affine reparameterization preserves the ranks. The input length is $O(q^2\log q)$, so $3^q$ is superpolynomial in that length. Earlier rejection by combining products or checking partial branches changes the algorithm. No lower bound for such changes is inferred.

## 3. What a sparse parity sum could buy

Suppose the residual solution set $S$ is nonempty. Write $\delta=|S|/2^r$. On each consistent leaf the residual affine system has some rank on the $r-2p$ free bits. Let $t$ be the smallest of these ranks. Define $K$ as the fewest nonzero coefficients in any real sum

$$
f(u)=\sum_{\lambda} c_\lambda(-1)^{\lambda\cdot u}
$$

that vanishes off $S$ and is nonzero somewhere. Coefficients may have either sign and arbitrary magnitude. Only one solution needs to carry nonzero weight. The proof never asks the algorithm to find the optimal coefficients. For background on the parity basis see [O'Donnell, Analysis of Boolean Functions, section 1.3](https://www.cs.cmu.edu/~odonnell/papers/Analysis-of-Boolean-Functions-by-Ryan-ODonnell.pdf). Orthogonality follows by pairing inputs that differ in one nonzero coordinate of the difference of two frequencies.

**Theorem.** On every such input,

$$
2^{-2p-t}\le \delta\le (3/4)^p2^{-t},
\qquad
2^{p+t}\le K\le 2^{2p+t}.
$$

**Density.** A largest leaf contains $2^{r-2p-t}$ solutions. There are at most $3^p$ nonempty leaves, all disjoint. Divide by $2^r$.

**Upper bound on $K$.** The indicator of a largest leaf inside $S$ is the product of indicators of $2p+t$ independent affine equations. Each has two parity terms. Expansion uses at most $2^{2p+t}$ terms.

**Lower bound on $K$.** Use the $2p$ selected affine factors as the first coordinates $y$, completing them to invertible affine coordinates $(y,z)$. This permutes parity frequencies and changes some signs. Write

$$
f(y,z)=\sum_\nu g_\nu(y)(-1)^{\nu\cdot z}.
$$

1. Choose $y_0$ with $f(y_0,\cdot)$ nonzero. Its support lies in an affine space of codimension at least $t$ in the $z$ coordinates. Translating any frequency by a normal to that space changes its coefficient only by a sign, since that normal has constant parity throughout the support. A nonzero coefficient therefore has at least $2^t$ distinct translates. At least $2^t$ of the $g_\nu$ are nonzero.
2. Fix any such $\nu$. Whenever one selected pair in $y$ is $(1,1)$, $f(y,z)$ is zero for every $z$, so $g_\nu(y)=0$. Index the parity coefficients of $g_\nu$ by $p$ pairs of frequency bits. In a line of four entries varying one frequency pair with the others fixed, the signed sum with signs $(+,-,-,+)$ vanishes. This follows by setting that input pair to $(1,1)$ and taking the corresponding coefficient on the other pairs. A nonempty line therefore has at least two nonzero entries.
3. A nonempty array with this property has at least $2^p$ nonzero entries. For $p=0$ there is one. Otherwise a nonempty line along the first axis gives two nonempty slices. Each slice inherits the condition on all remaining axes. Induct and add their sizes.

Different $\nu$ use disjoint frequency sets. Multiplication gives $K\ge 2^t 2^p$. This proves the theorem.

## 4. Consequences for a universal proof

For every satisfiable input, even without knowing $\delta$, $K$ or $t$ in advance, the all-leaf computation takes at most

$$
O\!\left(N^4\min\{K^{\log_2 3},\ (1/\delta)^{\log_{4/3}3}\}\right).
$$

The exponents follow from $2^p\le K$ and $(4/3)^p\le 1/\delta$. The computation also finds an affine set of solutions whose expanded indicator uses at most $K^2$ terms, since $2p+t\le 2(p+t)$. All of these estimates concern the same traversal. It computes the leaf ranks directly.

**A one-sided implication.** If a uniform preprocessing theorem guaranteed $K\le N^c$ on every satisfiable residual instance, select the packing first. If $2^p>N^c$, reject by that theorem. Otherwise run the full traversal. This would also bound the cost on negative instances. The analogous test uses $(4/3)^p$ for a promise of density at least $N^{-c}$. Such preprocessing would have to preserve existence and have polynomial total cost and output length.

**What fails in the current coordinates.** For $q$ disjoint triples the affine parameters are $q$ independent pairs, so $p=q$, $t=0$, $\delta=(3/4)^q$, and $K=2^q$. For the last equality set the first bit of every pair to zero and use the indicator of that subspace. These are easy satisfiable inputs. Their role is to disprove both global promises for the stated representation. They give no lower bound for finding a single witness by another algorithm.

**Stopping decision.** The traversal has a complete work proof and fails the universal polynomial test. Searching for a short explicit parity sum supported on solutions cannot rescue a large packing in the same affine coordinates. An indicator of many affine equations can have a short factored description and exponentially many expanded terms. The theorem does not bound general circuits, nonlinear phases, refutations on negative inputs by other methods, or the cost of every possible solver. It establishes neither P = NP nor P ≠ NP.

### Reproduction

From the parent research directory run `python -B -m sudoku.total_work_checks` with assertions enabled. The [check](total_work_checks.py) compares the leaf counts with full enumeration. It tests the Fourier bounds by computing exact ranks of parity matrices on failed assignments, trying increasing frequency-set sizes until a nontrivial kernel exists. It uses the existing elimination helpers. It leaves all solver entry points unchanged.

The check covered 3,699 small systems (all subsets of the four forbidden points in dimension two, and up to three distinct forbidden affine lines in dimension three), one four-bit two-pair check, and 900 additional seeded systems of up to nine bits. Exact minimum term counts were computed for 255 distinct nonempty supports across the small and two-pair checks. Negative traversals for $q=2,\ldots,6$ used 9, 27, 81, 243 and 729 leaves. These finite tests do not replace the general proofs.
