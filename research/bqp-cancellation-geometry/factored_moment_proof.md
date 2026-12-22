# Independent contributions to the same output

**Result.** For the fair-coin reversible gate model, exponentially many joint assignments to intermediate values can be replaced by a sum of local costs. The algorithm discovers groups from the gates, even when several groups feed each measured bit and several measured bits depend on the same group. For fixed promise gap, it runs in deterministic polynomial time whenever each contributing group contains at most logarithmically many introduced names. There is no additional cap on the total number of groups, names, output checks or original seed bits in a group. The earlier translation guarantee remains available.

## What was already in the project

The last [suffix-relevance witness](suffix_relevance_proof.md) was a miss for a particular joint-pattern calculation. We ran the existing [Round 75 gate solver](cancellation_geometry_v75.py) unchanged for m = 2, 3, 8 and 32 blocks per accumulator. It gave the exact YES probability by reduced min-fill each time. The older [backward Pauli calculation](bqp_experiment_v5.py) with independent-prefix components also gave the exact answer with a four-term cap, through m=128, or 1,282 gates. Its work counter on that instance recorded 3,443 local expansion contributions; the counter excludes preprocessing.

The four-term bound for the component calculation without the stabilizer quotient holds for every size of this witness. Just before the final NAND the observable is a combination of the identity, the two accumulator signs and their product. When pulled back through an accumulator update, each signed accumulator containing the target gains the sign (−1)^(helper·c). At the preceding cut the circuit has kept the helper with its two private seeds in a three-wire component, and c in its own independent component. The existing projection evaluates all their contributions immediately. It leaves only accumulator signs or the identity. When a still-small accumulator component is also projected, that can only remove its sign. Pulling through a helper preparation then creates no larger observable. Thus at most four words survive. Discovering the prefix components and evaluating their bounded-size states also take polynomial work on these gate lists. The observed min-fill rows above are finite runs; this four-term proof concerns the component calculation.

## The principle

If the contribution of independent input group B to the output vector is Y_B, the vector can be their bitwise XOR, even when its individual output bits are highly correlated. For any mask s,

$$
\mathbb E[(-1)^{s\cdot (\oplus_B Y_B)}]
     =\prod_B\mathbb E[(-1)^{s\cdot Y_B}].
$$

This follows by multiplying the signs before averaging independent input groups. It preserves the joint effect of a group on every bit queried by the mask. Multiplying the marginal acceptance probabilities of individual output bits would in general give a different answer. The [one-pattern estimator](joint_pattern_proof.md) needs exactly these parity means to estimate the probability that all the suffix checks agree with their target.

## Recover the groups and evaluate their means

Use the existing compiler on the gates. It yields r requested quadratic guard polynomials G, together with h quadratic name equations C_j=0, on independent original seeds and auxiliary fair bits. Each equation defines one fresh auxiliary bit in terms of earlier variables. Ignoring an optional final complement, the physical acceptance is the probability that the actual guards match their target. The consistent assignment to the names is unique per seed.

Construct a hypergraph on the variables using two rules.

1. Put the whole support of each name equation in one edge. Its truth value constrains all these variables together.
2. Put each nonconstant monomial of every requested guard in its own edge. Terms in a guard are combined by XOR, so distinct terms do not have to belong to the same group. Keep constants as a separate sign.

The connected components give the groups. The implementation reuses the project's monomial component finder. Every name and all inputs to its defining equation belong to the same component. In each component there is exactly one assignment to its names for each assignment to its original seeds, by introduction order. Components with no contribution to a guard can be omitted. The remaining groups are independent in the physical seed distribution.

For a mask s, let P_B be the XOR of its selected guard terms from group B. Let h_B count that group's name equations and let n_B count all its variables, including its names. The exact physical local parity mean is

$$
M_B(s)=\sum_{v\in\{0,1\}^{h_B}}2^{-n_B}
       \sum_{u_B}(-1)^{P_B(u_B)+\sum_j v_j C_j(u_B)}.
$$

Indeed, summing over v gives zero on an inconsistent assignment and 2^{h_B} on a consistent one. After normalization each original seed assignment has its correct physical weight. Each inner sign polynomial is quadratic, so the [existing quadratic Gauss routine](cancellation_geometry_v16.py) computes its sum in polynomial time, including for a group with many seed bits. When P_B vanishes, the local mean is exactly one. Multiply the local means and the known constant sign, then use the one-pattern estimator at ordinary output precision. There is no global rarity factor to undo in this representation.

For inverse precision D the number of quadratic sums is bounded by

$$
O\!\left(\min\{2^r,(1+rD)^2\}\sum_{B}2^{h_B}\right).
$$

The sum runs over contributing components. Compiling, finding the components and computing the bound take polynomial time without enumerating assignments. Intermediate mask sums have O(n_B+h_B) bits before normalization; the product of local denominators uses O(Σ n_B) bits. At fixed D, the displayed bound is polynomial when max h_B ≤ c log₂(L+1) for fixed c and gate input length L. The polynomial-time discovery needs no supplied partition.

The gate entry first finds the earlier uniform translations. If their residual exponent is nonpositive that route is already polynomial at fixed D. Otherwise it compares upper bounds on quadratic-sum counts and takes the cheaper route. Polynomial overhead per sum and for both plans preserves both sufficient conditions. The comparison concerns work bounds; an additive interval can suffice where full enumeration would have returned an exact value. A single large group with many names and insufficient translation symmetry can leave both bounds exponential.

## Two families, two different reasons they are easy

**Independent triples.** In the previous zero-initialized accumulator witness, each helper equation is y_i+a_i b_i=0 and its guard contribution is y_i c_i. The two rules group exactly a_i,b_i,c_i,y_i. Across both accumulators there are 2m such groups, one name apiece. The four output masks suffice for an exact answer. Each selected triple contributes mean 3/4 because a_i b_i c_i equals one with probability 1/8. Thus

$$
p=1-\left(\frac{1-(3/4)^m}{2}\right)^2>3/4.
$$

This covers all m ≥ 2 directly from gates. The old global pattern route used 2^(2m+2) mask terms. The updated entry gave the exact answer on 2,562 gates with m=256 and 512 names.

**One shared control.** Replace the per-triple c_i by the same independent bit a in both groups of m updates. The component rule now joins everything. The earlier uniform shifts still work: write each accumulator as a times its group sum of names. Shifting any even subset of names in either group preserves both accumulator polynomials and shifts the consistency equations. This removes 2m−2 dimensions. Two guard equations and the two XORs of the consistency equations suffice after that reduction. Conditional on a=0, both accumulators are zero. Conditional on a=1, each accumulator sign has mean 2^(−m) and the two groups use independent seeds. The exact NAND probability is 1 − (1/2)[(1−2^(−m))/2]². The implementation selected the translation route at m = 2, 8 and 32.

**Correlation control.** Take four copies of the same bit Y=1+ab+acd in Boolean algebra, with independent fair seeds, and require all four to be one. Since b XOR cd is fair independently of a, Pr[Y=1]=3/4. Treating the four marginal probabilities as independent would give 81/256, across the promise gap on the NO side. The physical parity calculation gives one for an even number of copies and −1/2 for an odd number. It recovers the correct YES. This tests which quantities may be multiplied.

## Reproduction

Run the [factored-moment checks](factored_moment_checks.py), [translation checks](suffix_relevance_checks.py), and [pattern checks](joint_pattern_checks.py) with Python 3. In addition to the families above, checks cover an approximate 16-guard readout and its complement, and all 480 physical parity requests from 60 random small gate lists by direct seed evaluation. The [updated solver](joint_pattern.py) uses the same gate entry point as before. The structural guarantee in this note assumes independent initial fair bits and a reversible classical suffix; it gives no universal bound for promised quantum circuits.
