# When cut rank suppresses a parity on correlated gate outputs

The [previous rank bound](promise_grid_proof.md) required the exposed bits to be independent. Here disjoint source groups may each expose an entire correlated vector, including vectors with missing patterns or exactly duplicated coordinates. The gate entry also tries conditioning on an unknown original fair bit shared by many groups. The output guarantee remains deterministic polynomial-time decision on the recognized class. It applies to quadratic readout guards of a fair-seed reversible circuit.

## Read the law and the effective rank

Use the existing [component reader](residual_summaries_proof.md) on the triangular definitions compiled from gates. Before considering the readout interactions, different components use disjoint original seeds. For each component recover its positive multiplicities on the exposed coordinates. If a component uses n seeds, h retained definitions and t exposed bits, the reader can choose the smaller of 2^n original assignments or at most 2^(h+t) quadratic sums. This work is checked against the local budget.

For each output table take an origin in its support and a binary basis for differences from that origin. Express every supported point in this affine chart. Substitute each original coordinate by its affine expression in the chart in **every guard**, retaining constants and cancellations. Its dimension d is the number of independent differences. A table can occupy only part of its affine hull: the algorithm retains its true multiplicities and gives the other chart points zero mass. A deterministic component is substituted outright. Quadratic guards stay quadratic.

For each remaining chart certify an upper bound on the absolute mean of every **nonconstant** linear parity. Through dimension seven compute the exact maximum by a Walsh transform. For larger requested caps, process the outcomes by descending weight, selecting an affine basis. If its lightest point (including the origin) has probability β, every nonconstant parity has a point of each sign in this basis, so 1−2β bounds its absolute mean. This sparse option only manipulates listed outcomes and may give a looser bound. Let ρ be the largest certified local bound. Let b be the largest d. Measure the binary cut rank r of a queried quadratic in these chart coordinates, putting *whole groups* on each side. This removes deterministic directions before computing rank. For instance, two copies of a bit crossed with two copies of a second bit can present a rank-two identity on the wire labels, but the XOR of their two matched products vanishes on every reachable assignment.

**Theorem.** For independent groups with b≥1 and ρ<1 as above, every quadratic parity F and every whole-group cut satisfy

$$
|\mathbb E(-1)^F|\;\le\;\left(1-\frac{(1-\rho)(1-\rho^2)}{4b}\right)^r .
$$

The phase can have constants, linear terms and arbitrary interactions within each side. For fixed bounds b≤b₀ and ρ≤ρ₀<1 and polynomial-cost table extraction, the gates alone suffice for deterministic inverse-polynomial additive approximation of a conjunction of the guards, and hence for every promised decision in this class. The default entry uses b₀=7 and ρ₀=3/4. These are sufficient parameters; they do not classify all useful correlations.

**Concrete corollary.** Suppose each recovered source group feeding the quadratic guards is computed from at most three private fair input bits. Its support has at most eight points, so its affine dimension is at most seven regardless of the number of exposed wires. Every nonconstant parity in the reduced chart takes each sign on at least one of the eight original settings (padding unused seeds if necessary), hence its bias is at most 3/4. The default parameters cover every such correlation law, with a local budget of at least eight. More generally, for any **fixed** number s≥1 of private fair bits per component, use dimension cap 2^s−1, bias cap 1−2^(1−s) and local budget at least 2^s. The same proof works regardless of the local deterministic functions or the number of exposed wires. Sparse charts meet the cap because every listed basis point has weight at least 2^(−s). The degree of the runtime polynomial can depend on s. This corollary does not assert a uniform polynomial for growing s. The decision entry accepts the fixed caps via `max_block_dimension` and `max_block_bias`. Groups with more seeds can still pass the actual table and bias checks.

## Proof of the bound

Write the phase at the cut as f(X)+XᵀCY+g(Y). X and Y are independent collections of blocks, and rank(C)=r. Coordinates *within* a block need not be independent. By Cauchy–Schwarz over Y, then expanding the square with an independent copy X′ and dropping signs,

$$
|\mathbb E(-1)^F|^2
\le \mathbb E_{X,X'}\prod_j |\widehat P_{Y_j}(C_j^T(X+X'))|.
$$

Here C_j denotes the columns of the j-th right block and its hat denotes the mean of a linear sign under that block's actual distribution. Each factor is one at frequency zero and at most ρ elsewhere. Equivalently, include each right block in a set J independently with probability 1−ρ. The last expression is bounded by the probability, averaged over J, that C_Jᵀ(X+X′)=0.

Fix J and put s=rank(C_J). The image of X+X′ is a sum of independent left-block images. Add their linear image spaces in order to form W₀⊆W₁⊆… of final dimension s, starting at zero. Each dimension increment is at most b, so at least s/b blocks increase the span. For an increasing block choose a linear functional that vanishes on the previous space and is nonzero on this block's image. On X_i+X′_i this parity has bias at most ρ² by independence of the two copies. No prescribed coset of the previous space therefore has probability greater than u=(1+ρ²)/2 under the new summand. Convolution bounds the largest point mass of the partial sum by its previous maximum times that coset mass: to reach a fixed point the new summand must lie in just one such coset. A nonincreasing step never increases the maximum point mass. In particular,

$$
\Pr[C_J^T(X+X')=0]\le u^{s/b}.
$$

Choose r independent columns of C before drawing J. Write m_j for their number in right block j, with 0≤m_j≤b and Σm_j=r. The retained columns remain independent, so s≥Σ_{j∈J}m_j. Averaging the last bound over independent block selections gives a product of factors ρ+(1−ρ)u^(m_j/b). Convexity of u^x on [0,1] bounds each by 1−a m_j/b, where a=(1−ρ)(1−u). Bernoulli's inequality gives 1−a m_j/b ≤ (1−a/(2b))^(2m_j). Multiply, then take the square root to obtain the theorem. If every component is deterministic the phase is already known exactly.

## A polynomial dichotomy and a shared seed

Write q for the per-rank factor in the theorem. The [gate entry](promise_grid.py) uses the previous mask schedule and residual routine. At a cut with q^r≤ε, use a zero sign estimate with certified radius q^r. If the maximum rank in a chosen order has q^r>ε, then r=O(log(1/ε)) for fixed b₀,ρ₀. Each exact residual table then has at most 2^(r+1) states. This bound only needs the inclusion of the reachable coefficient vectors in the cross-matrix row space and allows holes in each local table. Counts have polynomial bit length. Polynomially many requested parities, local costs and operations on the resulting intervals give width at most 1/D for inverse precision D, using ε=1/(4D) and the earlier small-bias mask schedule. D=4 resolves the 1/3-versus-2/3 promise. The constant in the precision exponent can be large.

If the original groups fail, the solver tries each active **original fair seed**, prioritizing seeds occurring in many defining equations. On each of its two values it restricts the compiled polynomials, eliminates newly affine names and rediscovers the components, charts and laws. It only accepts a candidate if both branches fit the conditions. There are at most linearly many candidates, two structural checks each, and only the selected pair needs numerical evaluation. Since the seed is originally fair, the two certified probability intervals are averaged with weight 1/2. Their widths do not amplify. The branches need not individually be promised. More generally the unconditional absolute bias is at most the average of the two branch rank bounds, and a low-rank branch can be priced exactly. This proves the same polynomial guarantee when such a single shared original seed exists, even though the unconditioned groups may have correlations across the entire circuit. The method does not assign an assumed weight to an arbitrary computed bit.

## Gate examples and a counterexample to using marginals alone

For each group use two fair bits a,b and expose (a,z)=(a,ab). Its probabilities on 00,10,11 are 1/2,1/4,1/4 in the coordinate order (a,z). It has three support points, full affine dimension two and maximum parity bias 1/2. No invertible affine relabeling makes these two bits independent: a product law on two binary coordinates can have support size one, two or four, while a bijection preserves support size three.

Pair k left and k right groups. For pair i accumulate a_L z_R + z_L a_R. The cross matrix has an invertible 2×2 block per pair, hence effective rank 2k. Directly, its sign flips exactly when both a's are one and their b's differ, with probability 1/8; the whole sign mean is (3/4)^k. The gate-derived bound is (61/64)^(2k). At k=32 the error is below 1/16. The test disables exact evaluation of nonconstant parities on the high-rank cases. Taking the conjunction of two independent such accumulator parities gives p=((1−(3/4)^k)/2)²≤1/4, and an output complement gives YES. All three nonzero guard masks have a qualifying high-rank cut at k=32.

Now introduce one shared fair seed S and make each gate group compute z=a+S(a+ab). Given S=0 every z equals its a, and every pair contribution cancels. Given S=1 the previous law is restored. Each exposed a is fair and each exposed z has marginal probability 3/8. The joint affine hull on the exposed vector is full because the S=1 branch already spans it. Nevertheless the unconditioned parity bias is (1+(3/4)^k)/2, at least 1/2 for arbitrarily large raw rank. Balanced marginals and even full affine span alone cannot justify discarding the parity. The solver found the shared seed among 129 initial fair bits at k=32 and obtained a NO interval; flipping the output yielded YES. It also handles a conjunction in which both parities share that same S, by averaging the two conditional joint probabilities.

## What would finish the complexity proof?

Uniform bounded-error quantum circuit decision is the relevant universal problem. Given any language in BQP, its polynomial-time circuit generator and the input give a polynomial-size circuit with a promised answer. A deterministic classical polynomial-time solver for every such circuit gives BQP⊆P. The reverse inclusion follows by reversible classical computation. Standard amplification leaves room for gate synthesis when changing universal gate sets. [Watrous on quantum complexity](https://cs.uwaterloo.ca/~watrous/Papers/QuantumComputationalComplexity.pdf) · [Hadamard and Toffoli universality](https://arxiv.org/abs/quant-ph/0301040)

Thus one general decomposition theorem could suffice. It must give a uniform classical procedure to **find** the pieces, evaluate every needed contribution at the required precision, and recombine them with polynomial total bit cost in the original input size. A certified interval of width strictly less than 1/3 is sufficient; a point estimate of absolute error strictly below 1/6 is also sufficient. If a piece solver itself needs a promise, its calls must satisfy that promise or return unconditional bounds adequate for recombination. Polynomially many polynomial-cost calls with a uniform polynomial bound suffice. A compact formula for exponentially many calls only helps if its aggregate can also be evaluated within that budget.

This round proves those properties for the stated positive distributions and their two-branch mixture. A gate list with interleaved Hadamards can also be written as a signed path sum, where cross terms interfere and converting a normalized mean to the physical answer can amplify error. A universal reduction retaining cancellation and controlling that cost remains open. The [earlier obstruction for specific frozen solvers](universal_coverage_proof.md) illustrates why coverage has to be proved for the actual uniform algorithm.

[Block recognition and conditioning](correlated_rank.py) · [Integrated promise solver](promise_grid.py) · [Reproducible checks](correlated_rank_checks.py). Run `python correlated_rank_checks.py` from this directory. Checks include exact enumeration on 100 randomly generated local-law systems, affine cancellations and offsets, the seven-dimensional one-hot support, both promised output polarities, and small gate-level comparisons with the independent statevector simulator.

The [coherent reduction and table obstruction](coherent_reduction_barrier_proof.md) follows the universal-decomposition question into circuits with interfering Hadamards.
