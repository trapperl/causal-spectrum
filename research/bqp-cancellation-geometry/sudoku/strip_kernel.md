# Recovering a solution from the equality case

[Code](strip_kernel.py) · [Checks](strip_kernel_checks.py) · [Output](strip_kernel_checks.log) · [Local obstruction](joint_exchange.md) · [Proof status](proof_status.md)

The [old square test](phases.md) rejects a recovered coloring graph when its matrix is positive definite. When the matrix is singular it can still tell us where every solution must lie. The classical context is [Hoffman coloring](https://doi.org/10.1016/j.laa.2025.01.036). We use that equality condition to recover the assignments in the doubled Sudoku representation, with no graph or source labels supplied. This is a proof draft with no claim of priority.

## A constructive theorem

On a simple graph with $n$ vertices, $m$ edges and adjacency matrix $A$, form

$$M=2mI+2nA.$$

If $M$ is positive semidefinite with nullity $r$, we can decide three-colorability and construct a coloring in $3^r\operatorname{poly}(n)$ time. On [the doubled encoding](joint_exchange.md) of a connected graph of minimum degree at least two the same bound, with a polynomial in the explicit input length, suffices to reconstruct the original Sudoku witness or reject it. The solver can discover the graph from the anonymous strip equations. The theorem covers logarithmic nullity with an appropriate cap.

**Proof.** For each color set $z_c(i)=3[\text{vertex }i\text{ has color }c]-1$. At each vertex the three coordinates have squared norm six and adjacent vectors have inner product $-3$. Therefore

$$\sum_c z_c^\top M z_c=2m(6n)+2n(-6m)=0.$$

For a positive semidefinite matrix this puts each $z_c$ in the kernel. In particular the scalar codes $-1,0,1$ for the three colors also form a kernel vector, by taking a scaled difference of two such columns. Find $r$ free coordinates by Gaussian elimination. Try the three codes there and solve for every other coordinate. Keep only solutions in the code alphabet that actually color all edges. Every coloring is represented. A nonempty edge rules out a constant assignment. Zero free coordinates then give a contradiction. This does not require a floating eigenvalue or a known partition.

The implementation uses exact symmetric fraction-free elimination. A negative pivot or a zero pivot with nonzero remaining row proves indefiniteness, the latter by its two-by-two principal minor. A zero row leaves one free coordinate. Positive pivots scale the Schur complement by positive factors. The Bareiss update divides by the last positive pivot, skipping zero rows, so entries are minors of the original matrix and have polynomial bit length. Back substitution rejects a nonintegral or out-of-range code as soon as encountered. Indefiniteness and excessive nullity return unknown. The default nullity cap is two.

**Recovery from shuffled equations.**

1. Use [binary contraction](strip_decision.py) and deduplicate the resulting triples. On the reduction each signed variable has a consistent orientation. Slacks occur twice and each vertex indicator occurs one plus its degree times. So frequency separates the two types without a supplied map.
2. The triples without a slack are the vertex menus. Each remaining triple prohibits selecting both nonslack entries. Recover aligned color names by [the earlier region traversal](phases.py). Each original graph edge exposes exactly the bijection of forbidden equal colors. Transport from one root is consistent because the source had global color names. The two copies form separate connected regions.
3. A certified impossible region suffices for rejection since any solution would color it. On success synchronize the second copy to the first. Match each vertex-color indicator to the other copy by the **set of shared slacks** incident to it. Colors give different slack names, and distinct vertices cannot share an entire star of size at least two in a simple graph. Thus the correspondence is unique. Every slack now has a common value in the two copies. Restore all original placement bits with the recorded signs and verify every exact-one group.

A failed structural test or failed lift yields unknown. The graph theorem needs no minimum degree, but automatic discovery in the specified encoding uses the stated degree and connectivity conditions. The implementation takes compact exact-one groups. It can be called on the row, column and hole information extracted from a Latin strip as in [the previous reduction](strip_theorem.md). It is an optional pass. The existing classifier has not been rerouted.

## A separation on both feasible and impossible inputs

The following two infinite collections can require linear width for the local analysis of [the preceding note](joint_exchange.md#3-a-width-bound-in-the-other-direction), yet the new solver succeeds with nullity at most two. More precisely, on the impossible collection no contradiction follows within this width. On the feasible collection **every individual allowed indicator value survives** and even some globally incompatible pairs survive. We do not derive a lower bound on finding an arbitrary feasible solution by a different method.

Take random $t$-lifts of the complete graph $K_{17}$ and the complete tripartite graph $K_{8,8,8}$. Replace every vertex by $t$ copies and every edge by an independent uniform perfect matching of its fibers. Both graphs are 16-regular. By [Bordenave, Corollary 24, p. 32](https://arxiv.org/pdf/1502.04482#page=32), with probability tending to one all new adjacency eigenvalues have magnitude below eight, since $2\sqrt{15}<8$. This ensures connectivity because the old top eigenvalue 16 is simple. The old eigenvalues persist via functions constant on each fiber. The normalized matrix is $M/n=16I+2A$.

* On $K_{17}$ the other old eigenvalues are $-1$. The matrix is positive definite, proving impossibility.
* On $K_{8,8,8}$ the other old eigenvalues are $-8$ twice and zero on the within-part contrasts. The matrix is positive semidefinite of nullity two. Its kernel consists of functions constant on each lifted part, with the three constants summing to zero. Assigning a different color to each part works. Any coloring must be constant on each part by the kernel argument. All six color permutations work.

**Local sparsity in the same model.** Let $n=bt$ with fixed base size $b$. On a specified set of $s\le\alpha n$ vertices, $a=\lceil1.1s\rceil$ proposed edges have probability zero if inconsistent with their matchings. Otherwise their probability is at most $(2/t)^a$ by exposing the required entries of the independent permutations, for $\alpha$ sufficiently small. There are at most $\binom{s^2}{a}$ ways to specify them. A union bound over $\binom ns$ sets gives at most $[C(s/n)^{0.1}]^s$ for a constant depending on the base. Summing as in [the sparse construction](joint_exchange.md#5-the-hard-examples-exist) shows the local density condition holds with probability tending to one. Both properties therefore hold together for arbitrarily large lifts.

The local extension lemma applies to all tuples up to a sufficiently small positive constant times $n$. Any vertex can take any color in a one-vertex closure. A properly colored edge can also be used as a seed for either slack value when its endpoints form a closed set. More generally, even if a short cycle enlarges this closure, color the enlarged set from scratch by peeling and permute the three colors on it to obtain either slack value. For large lifts choose two vertices in the same lifted part at graph distance greater than three. They exist because degree is bounded. Their pair is closed, and different colors survive locally. They can never differ globally. The matrix equations recover exactly this missing equality.

The probability statements establish existence of infinite families. The algorithm itself is deterministic conditional on its matrix test. No random generation assumption enters its verdict.

## Checks and limits

[Replay output](strip_kernel_checks.log) from Python 3.12 with assertions enabled.

~~~sh
python -S -m sudoku.strip_kernel_checks
~~~

* On all 33,867 labeled simple graphs with one to six vertices, there were 32 verified colorings, 921 rejections compared with brute force and 32,914 abstentions. This pass is deliberately narrow.
* With seed 592001 two three-fold lifts passed through the complete reduction to anonymous, shuffled placement equations. The 51-vertex instance was refuted at nullity zero with 178,392 holes. The 72-vertex one had nullity two and the reconstructed witness passed every original equation for 252,864 holes. Neither full padded grid was materialized.
* Twelve five-fold lifts per base were tested at the graph level only. All twelve in each group gave the predicted result. These small tests do not establish the asymptotic sparsity property.
* A cap below the needed nullity and an indefinite impossible graph both produced unknown.

**What prevents a universal proof.** Section 6 of [the local obstruction](joint_exchange.md) gives an NP-hard subfamily admitting a positive definite vector Gram matrix even on the unpinned graph. Its nonzero $M$ cannot be positive semidefinite, regardless of the nullity budget. The family survives both methods. Increasing either fixed budget cannot give a proof for this procedure. The [follow-up proof](pinned_vectors.md) handles a vector test that respects the pinned colors.
