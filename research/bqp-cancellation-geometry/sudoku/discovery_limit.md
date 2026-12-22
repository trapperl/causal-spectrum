# A limit to mapped counting proofs, and a different test

[Discovery theorem](discovery.md) · [Walk and matrix checker](block_bound.py) · [Finite controls](reuse_checks.log)

**Claim.** For every fixed treewidth k there are resource graphs with an impossible target that survives every mapped pattern bound of width k, with no restriction on pattern size and even allowing arbitrary nonnegative weights. The same resource occupancies admit a positive semidefinite degree-two moment witness on the request equations. Yet the graphs constructed below admit a different polynomial-time proof of the shortage from their unlabelled adjacency matrices.

These are statements about specific relaxations on the [guarded Sudoku construction](overlap.md). The negative result is about linear inequalities on individual resource occupancies alongside the specified moment constraints. It does not allow arbitrary products of the new inequalities, repeated cuts on transformed models, or unrestricted algebraic reasoning. The asymptotic family is proved to exist by a probabilistic argument. The finite code test at the end illustrates the new verifier on a different, smaller graph.

## 1. Why unbounded pattern size can still miss a shortage

Use [Kostochka, Král’, Sereni and Stiebitz, Theorem 2](https://iti.mff.cuni.cz/series/2009/441.pdf). For fixed k there is a constant g such that every graph of treewidth at most k and odd girth greater than g has circular chromatic number at most $5/2$. Increase g to at least five. Such a graph maps to the pentagon. Equivalently one can use the Nešetřil–Zhu result stated there as Theorem 3.

If G has girth greater than g and a graph F maps to G by an edge-preserving map, F cannot have an odd cycle of length at most g. Its image would be an odd closed walk containing a short odd cycle. Therefore every width-k pattern on G maps to the pentagon. The pentagon has five independent pairs with each vertex occurring twice. Pulling them back to F gives independent sets averaging two fifths of the total vertex weight. Consequently

$$
\alpha_a(F)\ge (2/5)\sum_u a_u
$$

for every nonnegative weighting. Every point in $[0,2/5]^{V(G)}$ satisfies **all** the mapped inequalities. It suffices to construct a high-girth G with a true capacity strictly below a target in that box.

## 2. A sparse graph hiding a 13-vertex obstruction

Let H have vertex set $\mathbb Z_{13}$ and steps $\pm1,\pm5$. Its capacity is four by [the earlier proof](overlap.md). Let C be its adjacency matrix. Replace each label by an independent group of r vertices. Permit edges only between groups whose labels are adjacent in H. Put $n=13r$ and take r divisible by four. We want a graph of girth greater than g whose adjacency matrix A satisfies

$$
\left\|A-\rho(C\otimes J_r)\right\|_2
\le O(d^{3/4}),\qquad d=\rho r\longrightarrow\infty .
$$

Here the norm is the spectral operator norm. The expected degree scale is $4d$. We take d to grow as a fixed positive power of r up to a factor tending to one.

### Existence

Start with N vertices per label. Set $\eta=1/(4g)$, $D=N^\eta$ and $\rho=D/N$. Insert each allowed edge independently at probability $\rho$. The expected number of cycles of lengths 3 through g is at most $\sum_{\ell=3}^g(13N\rho)^\ell=O(N^{1/4})$. With probability tending to one fewer than $\sqrt N$ cycles occur, by Markov's inequality.

Let Z be the centered symmetric adjacency matrix. For any fixed positive integer s,

$$
\mathbb E\,\mathrm{tr}(Z^{2s})=O_s(ND^s).
$$

To see this, expand in closed walks. Independence and centering kill a term using an undirected edge exactly once. A surviving term has at most s distinct edges and at most one more vertex than edges. For e distinct edges there are $O_s(N^{e+1})$ labellings. Each contributes at most $\rho^e$ in absolute expectation, since centered Bernoulli variables have absolute value at most one and second moment at most $\rho$. Summing gives the estimate. Thus

$$
\Pr(\|Z\|_2>D^{3/4})\le O_s(ND^{-s/2})=o(1)
$$

for a fixed $s>2/\eta$. Both desired events therefore occur together.

Remove one vertex per short cycle and trim each group to the same $r=4\lfloor(N-\lceil\sqrt N\rceil)/4\rfloor$. The centered matrix restricts to a principal submatrix, so its norm cannot increase. Delete any isolated two-vertex components' edges as well. These edges form a matching of norm at most one. Now $r/N\to1$ and $d/D\to1$, giving the asserted estimate. The last deletion ensures there are no adjacent vertices with identical closed neighborhoods, since the graph is triangle-free. Hence the signature grouping of the [strip solver](overlap.md) recovers distinct resources. The random choices are used solely to prove existence.

### Capacity gap

If U and V are sets in adjacent groups with no edges between them, then

$$
\rho |U||V|\le O(d^{3/4})\sqrt{|U||V|}.
$$

This follows by testing the norm estimate on their indicator vectors. At least one set therefore has size $O(rd^{-1/4})=o(r)$. The groups occupied above that threshold by an independent set form an independent set in H. At most four groups are large. Thus

$$
4r\le\alpha(G)\le4r+o(r)<p=19r/4
$$

for all sufficiently large r. The lower bound uses all copies of an independent four-set. This makes p requests impossible, yet $x_v=p/n=19/52<2/5$ satisfies every inequality in section 1 and sums to p. Compiling these requests makes the active switch impossible and the inactive completion unique.

## 3. Why the previous global square test also admits this point

This is a simultaneous first-moment and quadratic witness. Let $K_0$ be the symmetric circulant on 13 labels with entries by cyclic distance 0 through 6 equal to

$$
(0,0,3,3,4,0,4)/28 .
$$

The row sum is one and the diagonal and H edges have weight zero. The [previous rational checker](overlap_checks.py) verifies $I+4K_0$ is positive definite. Take

$$
B=(I+4K_0)\otimes J_r,\qquad K=(B-I)/(5r-1).
$$

B is positive semidefinite, with diagonal one and row sum $5r$. K is symmetric, stochastic, nonnegative and zero on all forbidden pairs, including equal resources. Since $p\le5r$, $I+(p-1)K$ is a convex combination of I and B, and $I-K$ is positive semidefinite by stochasticity and symmetry.

For request i choosing resource v set the first moment of $X_{iv}$ to $1/n$. Use $I/n$ as each within-request second-moment block and $K/n$ for every cross-request block. Splitting the request dimension into its constant direction and its orthogonal complement gives exactly the two positivity checks above. A sum over one whole request represents the constant coordinate. All Boolean diagonal, row-sum, multiplied row-sum and forbidden product constraints hold. Slacks and carries use the affine substitutions of [the square construction](squares.md). Individual resource occupancy $\sum_i X_{iv}$ has first moment $p/n$ as required. Thus even adding all width-k mapped inequalities **at the level of first moments** does not refute this branch.

Separately, the [earlier bounded-degree integer coordinate argument](capacity.md) can restrict its local injections to the $4r$ independent resources. Every remaining exclusion slack still reads at most two requests. For fixed lift degree and fixed trial depth the same sufficient size condition eventually holds. These two witnesses need not agree on every higher moment. This does not prove a lower bound on an arbitrary feedback loop combining integer projection and semidefinite cuts.

## 4. Finding the shortage without knowing the groups

The key observation is that short cycles can be absent while many walks of a suitable longer length carry information about the hidden partition. Only the original unlabelled graph and the 13-vertex proof pattern are needed. The construction parameters g, $\eta$, $\rho$ and the generating labels are not inputs to the algorithm.

### Recovering approximate groups

Set $P=C\otimes (J_r/r)$ and $M=A/d=P+E$. Then $\|E\|_2=O(d^{-1/4})$. For a fixed m expand $M^m-P^m$ into words in P and E. Every mixed word contains a P of rank at most 13, so its Frobenius norm is at most $\sqrt{13}$ times its operator norm, which tends to zero. The remaining all-E term has Frobenius norm at most $\sqrt{13r}\,\|E\|_2^m=o(1)$ for fixed $m>2/\eta$. Thus

$$
\|M^m-P^m\|_F=o(1).
$$

There are 13 distinct rows of $P^m=C^m\otimes(J_r/r)$. For a symmetric C, $C^m$ has the same kernel as C. Since the rows of C are distinct, the rows of $C^m$ are also distinct. Different ideal centers are separated by at least $c_m/\sqrt r$ for a positive constant $c_m$. All but $o(r)$ rows of $M^m$ lie within $c_m/(20\sqrt r)$ of their own center, by the Frobenius estimate.

In the remaining rows choose a row minimizing the distance to its $\lceil r/2\rceil$-th nearest row, counting itself. Take its r nearest rows as the next group and remove them. Some untouched true group has $r-o(r)$ good rows, so the winning radius is at most twice the error radius. The ball contains a good row. Its center therefore lies within three error radii of a true center. All remaining good rows from that center precede every good row of every other center in the distance ordering. The center must belong to a previously untouched group because a processed one has only $o(r)$ rows left. Induction for 13 steps gives groups differing by $o(r)$ vertices from the true groups up to permutation.

The algorithm compares squared row distances of the **integer** matrix $A^m$. The positive common rescaling is irrelevant. It tries powers from one through the binary length of n, eventually including the required fixed m. It can stop on any verified successful grouping.

### Checking an approximate partition exactly

For a proposed pair of size-r groups let D be its cross-adjacency matrix, e the number of cross edges and $R=r^2D-eJ_r$. Take

$$
L=\left\lfloor (p-1-4r)/9\right\rfloor .
$$

Require $e>0$ and verify the strict inequality $\|R\|_2<(L+1)e$ by checking positive definiteness of $((L+1)e)^2 I-RR^\top$ with fraction-free integer elimination. If two subsets with no edges between them each had at least $L+1$ vertices, their indicators would give $\|R\|_2\ge e\sqrt{|U||V|}\ge (L+1)e$. Thus it is safe to draw a conflict between the two groups for occupancies above L.

For a correctly paired pair of approximate groups corresponding to an edge of H, changing $o(r)$ members on either side changes the expected cross-block from $\rho J_r$ in only $o(r^2)$ entries of magnitude at most $\rho$. Its Frobenius error is $o(d)$. The restriction of the original centered matrix to these rows and columns has operator norm $o(d)$ as well. Hence $\|D-\rho J_r\|_2=o(d)$ and $e=(1+o(1))\rho r^2$. Subtracting the empirical mean instead changes the norm by at most another $o(d)$. It follows that $\|R\|_2/e=o(r)$, whereas $L/r\to1/12$. Every required H edge eventually passes.

The solver tries to place H bijectively in this 13-vertex graph of certified conflicts. At most four groups can then exceed L. The total capacity is at most $4r+9L<p$. This conclusion needs only the checked partition and pair inequalities. No statistical model is trusted by the verifier.

The number of permutations is bounded by the constant $13!$. Matrix powers through $O(\log n)$ have entries of $O(\log^2 n)$ bits. The fraction-free elimination uses minors of polynomial bit length by the determinant bound. This proves polynomial bit cost, including finding the groups, on the stated family. Practical resource limits remain substantial.

## 5. Finite example and open question

The [code test](reuse_checks.py) uses 13 groups of 16 vertices, joining adjacent groups of H completely except for a matching. After a random permutation the algorithm found groups at power one. At target 76 it certified $L=1$ and the bound $4(16)+9=73$. Removing all edges in a chosen two-by-two rectangle invalidated the certificate, as required. This example tests the mechanism. It is not an empirical test of the large-girth existence theorem.

The proof depends on recovering a recognizable 13-group structure with a quantitative separation in walk counts. For arbitrary guarded graphs there is no such promise. Indeed, for any simple graph and target p, testing whether the active setting extends is exactly the independent-set decision problem by construction. The off setting always supplies a completion, so solving for **one** completion of those guarded boards alone would be trivial. Deciding general Sudoku, finding a solution-preserving move on every solvable board, and eliminating a particular active setting must be kept distinct. See [the original complexity target](capacity.md). A universal progress theorem remains open.
