# Can one prescribed table come from completed grids?

[Algorithm and experiments](global_pairs.md) · [Sudoku reduction](strip_theorem.md) · [Finite checks](masked_checks.py) · [Results](masked_checks.log)

Research proof draft. The contribution proposed here is the explicit reduction with a prescribed table on this project's strips. It needs independent review. General correlation polytope membership and limitations of local hierarchies have a substantial literature. See the references below.

## Statement

Fix integers $k\ge2$ and $h\ge\max(3,k)$. The input is a generalized Sudoku and rational probability tables for every set of at most $k$ Boolean placement indicators. Ask if a probability distribution on completed grids has **exactly those marginals**.

**Claim.** This decision problem is NP-complete, even on the three-symbol strips of the [boundary theorem](strip_theorem.md). In the reduction we can supply, on both yes and no instances, a common extension of the given tables through any prescribed fixed order $h$ with the following properties.

* Tables are normalized, nonnegative, agree under every marginalization and obey the exact-one rules. Whenever an entire rule and a conditioning event fit, the rule holds with conditional probability one.
* The moment matrix on all indicators of events involving at most $\lfloor h/2\rfloor$ bits is positive semidefinite (PSD). This includes products and complements. After pinning $s$ bits to a positive event, the same conclusion holds at degree $d$ whenever $2(s+d)\le h$.
* Every solution of the original SAT instance admits a randomized encoding inducing the **same** tables through $h$. All these tables can be computed without a SAT witness.

The decision input can include all the tables through $h$ by taking $k=h$. We can also add the separate signed integer support tests in section 5. Width is fixed before taking the input size to infinity. The construction has large constants.

**Membership in NP.** Write a column of zeroes and ones for each completed grid, with one coordinate for normalization and one for each supplied event. A distribution is a nonnegative combination of columns giving the data. Remove linear dependencies by moving weights along a dependence until one weight vanishes, preserving all equations. At most the number of rows remain. Solve on independent rows using Cramer's rule. With $m$ rows and common input denominator $D$, a common denominator of the weights is at most $D m!$. Weights lie in $[0,1]$. This is a polynomial certificate even if the starting distribution used real weights.

## 1. Hide a solution in sums and flows

Start with positive one-in-three SAT. Over $\mathbb F_q$ for $q=2$ or $3$, enforce $X^2-X=0$ on each variable. Require $X+Y+Z-1=0$ for each triple. For $q=2$ include $XY=XZ=YZ=0$ to exclude three true positions. For $q=3$ the sum equation already suffices. This system is equivalent to the input, including repeated variables.

Replace each variable by the sum of $L=2h+1$ field shares. Use the same shares everywhere the variable occurs. Expand every equation into a list of signed terms. Each term $c_v$ reads at most two shares. Give each equation its own oriented complete graph with one vertex per term, adding zero terms to reach at least $2h+1$ vertices. Introduce a field variable $y_e$ per edge. With $B$ the incidence matrix (outgoing positive), require

$$ (By)_v=c_v. $$

A **star** reads the shares for one term and all incident edges and checks this one equation. Stars in different graphs can share input shares. The edge sets are disjoint. A flow exists precisely when the demands sum to zero in each graph. Necessity follows by summing. For sufficiency fix all non-tree edges freely and eliminate leaves of a spanning tree. Its last equation holds by the sum condition. Thus a global assignment to wires yields a SAT solution by summing the shares, and every SAT solution lifts.

## 2. Compute all small views without a solution

For any set $S$ of at most $h$ stars, take the touched shares independent uniform and sample the touched edge values uniformly subject just to the equations at $S$. This is always possible. In each clique, each selected vertex has a distinct edge to a vertex outside the selected set. Sample all other touched edges independently, then use these edges to meet the demands. The number of choices is independent of the demands.

These laws agree as $S$ shrinks. Given a smaller view, choose any newly revealed shares. Each newly exposed vertex has a free edge to the outside of the larger set, untouched by the smaller view. Solve with these pivots. The extension count is constant. This also proves full support on all locally valid views.

Now fix **any** satisfying assignment. Independently for each variable split its value uniformly among shares with that total, then take independent uniform solutions of the flow equations given the shares. At most $2h<L$ shares per variable are observed, so those shares really are independent uniform. Given all shares and any locally valid observed edges, the remaining clique in each equation is connected and has balanced residual demand. By the tree argument the number of extensions is independent of the observed values. This proves equality to the computed law, including its actual probabilities. It is the step needed for hardness of a *prescribed* table.

## 3. Compile the views into Sudoku

A wire means a share or a flow variable. Introduce one Boolean flag per value of each wire, and one per allowed tuple at each star. Exactly one value per wire and one tuple per star must be selected. At each incidence equate each value flag to the sum of tuple flags giving that value.

All these constraints have positive exact-one triple encodings. Write $E$ for exactly one. Force $F=0,T=1$ with $E(F,F,T)$, and give a bit $w$ a complement by $E(w,\bar w,F)$. For a disjoint sum $w=a+b$ use $E(a,b,\bar w)$. Build binary sum trees with the specified parent at the root, using $T$ for normalization. A single child equates to its parent by adding $F$, and an empty sum forces parent zero. All auxiliary bits are determined. Each bit is a function of one star, one wire or constants. Assign each wire bit a fixed incident owner star and omit unused wires.

Apply the [strip construction](strip_theorem.md#theorem). By its binary wiring identities each placement is a copy or complement of one Boolean bit, or constant. To evaluate any output scope use the views of its fixed owners and push the law forward. Wire values agree wherever read. In particular if a wire is read by a tuple sum at one star and its value flag at another, the two readings use the same wire. Each encoded triple holds when jointly observed. The strip equations reduce to binary identities or copies of triples. Taking larger width by a constant also supplies every rule multiplied by any requested bounded-width event. For example width $t+3$ suffices for rules times events on $t$ bits.

All graphs, alphabets, tuple lists and local enumerations per equation have size bounded in terms of $h$ alone. The strip and the list of all width-$h$ tables have polynomial size for fixed $h$. Each probability is rational, computed by finite enumeration of the touched stars. By section 2 a yes input has an exact joint distribution with these tables. On a no input even a single completed grid would decode to a solution. This proves the reduction.

## 4. Why the entire moment matrix is PSD

It would be insufficient to check small principal submatrices one at a time. Here is a single Gram representation. First condition on **all** shares sampled independently, whether or not their totals solve SAT. Work over the disjoint union of the cliques. Extend any function of at most $d=\lfloor h/2\rfloor$ stars to arbitrary incident edge values, then expand in field characters $\chi_a(y)=\omega^{a\cdot y}$ where $\omega=\exp(2\pi i/q)$. Its label $a$ is zero outside edges touching the function's star set $A$.

For two labels $a,b$ on $A,C$ the prescribed inner product averages $\overline{\chi_a}\chi_b$ under the equations on $A\cup C$. By summing over the kernel of those rows the answer is zero unless

$$ b-a=B^\top f,\qquad \operatorname{supp} f\subseteq A\cup C. $$

Indeed translation by a kernel vector with nontrivial character would multiply the average by a factor different from one. The orthogonal complement of the kernel is the row space. In the displayed case the result is $\omega^{f\cdot c}$.

Existence of this supported potential is equivalent to $a,b$ being in the same coset modulo the **full** gradient space. A potential for their difference is constant off $A\cup C$ in each clique because all edges between outside vertices have zero difference. Subtract that constant separately in each clique. This gives a unique normalized potential.

Choose one anchor label $a_*$ per represented coset, with its own star set $A_*$. For each label take the normalized potential $f_a$ for $a-a_*$ on $A\cup A_*$. For two labels in one coset, $f_b-f_a$ vanishes at an outside vertex in each clique since $3d<2h+1$. It therefore has the correct normalization for $b-a$ on $A\cup C$. Assign each character the unit coordinate of its coset multiplied by $\omega^{f_a\cdot c}$. These are simultaneous Gram vectors. Take linear combinations for the functions and average their Gram matrices over the independent shares. This gives exactly the required real PSD matrix. Conditioning amounts to multiplying both functions by the same event indicator and dividing the result by its positive probability.

## 5. Adding the earlier signed integer test

Here is a strengthening for fixed $r\ge3$. Use section 1 through section 3 **twice**. First turn the source into a Boolean triple system by the $q=3$ construction of width at least $3r+3$, stopping before Sudoku. Treat that system as the input of the $q=2$ construction at width $H\ge\max(h,4r+6)$, then compile to Sudoku. The outer layer alone gives sections 2 and 4 for the final tables. A satisfying source lifts through both layers.

For every positive assignment on at most $r$ output bits, there exist normalized **signed integer** tables through order $r$, agreeing under projection and zero wherever the corresponding conditional real tables are zero. The integer witnesses can differ for different pins. They need only respect support, with no equality of numerical probabilities. Here is the argument.

1. Refine the pin to one complete positive view $V$ of its outer owner stars. This fixes at most $2r$ shares per outer secret and all edges incident to the selected vertices. Conditional on this *full view*, the outer tables give consistent laws with denominators powers of two. All remaining shares are free and edge extensions solve linear equations with a constant number of choices. Refinement avoids relying on an arbitrary event having dyadic conditional probabilities.
2. Construct a second family respecting the same view using the inner local law. For each outer secret (an inner Boolean variable) keep the prescribed shares. Put all unspecified shares at zero except one free share chosen once per secret, which restores the required sum. In each outer clique keep the prescribed edges and solve the residual graph by a fixed spanning tree with other free edges zero. This works whenever the relevant input equation holds. At the exposed vertices the prescribed demands already hold because all shares they use were fixed.
3. Each requested output bit now reads at most the three inner variables of one input triple, or just one variable for a Booleanity equation. Use the entire relevant triple even for a product term. For a scope of at most $r$ bits take the inner law on the union of these dependencies and apply the deterministic functions just described. The inner law satisfies each needed triple. Its probabilities have denominators powers of three, which is preserved by summation. The deterministic choices are the same on overlaps. Every sampled view together with $V$ satisfies the observed outer equations and agrees on wires. Section 2 gives it positive outer support. This establishes support containment even if the inner system has no global solution.
4. Clear denominators across each family to obtain integer arrays of masses $2^a$ and $3^b$. Bézout coefficients combine them to mass one. All projection identities and required zeros survive.

Thus even adding these tests leaves the reduction intact. This statement concerns the specified support and pin rules. It does not assert that the numerical fractional tables equal a nonnegative integer solution, or that every other algorithm in the project fails.

## Implications and checks

A deterministic polynomial decision procedure for extension **just on the images above** would decide positive one-in-three SAT in polynomial time. A procedure deciding whether any table comes from a grid would also suffice, since the point mass on any completion works. A procedure rejecting one arbitrary table cannot in general reject its Sudoku. The reduction makes that implication valid for the particular tables it constructs.

The small [checks](masked_checks.log) compare actual flows to the view rule over both fields, check PSD in unbalanced four-vertex examples and compare the views for different satisfying secrets in $xy=0$. They test components. The asymptotic construction and the two-layer argument are mathematical drafts, with no claim to have enumerated those boards or formally verified the proof.

## Related work

* [Positive one-in-three SAT](https://doi.org/10.1016/j.dam.2008.09.011) supplies the NP-complete source.
* [Pitowsky, Correlation polytopes, their geometry and complexity](https://www.iaorifors.com/paper/8045) addresses general correlation membership. [Wainwright and Jordan](https://people.eecs.berkeley.edu/~jordan/sail/readings/wainwright-jordan-fnt.pdf) discuss local and global marginal polytopes.
* [Chan, Ng and Peng](https://eccc.weizmann.ac.il/report/2024/066/) and [Chan and Ng](https://eccc.weizmann.ac.il/report/2025/026/) study hierarchy lower bounds including combinations with affine integer tests. Their random-instance results are distinct from the deterministic construction here. No priority claim is intended.
