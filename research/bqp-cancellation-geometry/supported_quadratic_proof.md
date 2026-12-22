# Exact evaluation on populated disagreements

The [tool inventory](tool_inventory.md) asked when two aligned Fourier branches could hand their unresolved contribution to a polynomial-time evaluator. There are two separate requirements. The fitted readout must be correct where the branches disagree, and its two remaining expectations must be cheap to evaluate. This algorithm imposes the evaluation requirement *while fitting* the readout. It checks agreement only on points with nonzero probability. A growing promised family below admits no quadratic fit on the full disagreement set.

[Rounds 61–63](cancellation_geometry_v63_proof.md) already simplified readouts using impossible outcomes and recovered quadratic identities. Round 51 already recovered hidden blocks. The additional result here is a complete *cost-constrained fit* on the product support of the aligned disagreements, with a joint polynomial bound on discovery and exact evaluation. It uses the support of one aligned branch throughout.

## Theorem

Use the verified two-phase layout of the [quartic readout theorem](quartic_readout_proof.md), with its gate-extraction restrictions, or supply the two explicit bounded-degree Boolean polynomials. F has degree at most three, G at most four, and the final measurement is an affine parity. L includes data width and input description length. Fold the measurement using Round 60 and use the [alignment test](aligned_branch_proof.md). Write f for the first folded branch phase, μ for its squared normalized Walsh amplitudes, H for the cubic-or-lower folded readout, ℓ for the recovered frequency shift, and Δ(w)=H(w)+H(w+ℓ). Binary polynomial operations below are over the two-element field.

The sufficient condition is as follows.

1. The algorithm finds a translation alignment. In one of the coordinate systems described below it finds blocks of width at most B, on which f and Δ are each sums of block-local polynomials (in mutually dual coordinates).
2. On the populated points with Δ=1, H agrees with some sum of block-local Boolean quadratics, including arbitrary local affine terms and a constant.

For either tested partition, the quadratic-existence test is necessary and sufficient for condition 2. Both finding this certificate and evaluating the exact output probability take deterministic time poly(L,2^B). In particular the method is polynomial time at B=O(log L). The program's default cap is max(6,bit length of the gate layout's data width). A caller can supply a different cap; larger caps change the cost guarantee. Failure to align, exceeding the cap or failing the linear system is an abstention. This is a sufficient family for exact simulation and hence for the promised decision.

### Discovery from gate inputs

The gate reader verifies the layout and recovers both phases with the existing degree-four extraction budget. For each candidate the program first tries the connected components of the monomials of f and Δ in the supplied coordinates. Singleton variables are included. If that partition declines, it invokes [Round 51](cancellation_geometry_v51.py) on the cubic tensor of f. This second route requires a zero cubic radical. Round 51 solves the linear equations for the center and its idempotents to find independent tensor blocks. Center decomposition for nondegenerate multilinear forms is established mathematics. [Huang, Lu, Ye and Zhang](https://arxiv.org/abs/2110.07915)

If x=Cz is the recovered input change, the old frequency label at new frequency v is C^(-T)v. The algorithm rewrites f on C and rewrites H and Δ on C^(-T). It merges blocks touched by any cross-block monomial in the *complete* f or Δ. This accounts for possible quadratic couplings that the cubic tensor alone cannot detect. H can still couple many blocks. Its full monomial graph is not used to merge them. These are polynomial-time operations at the stated degrees. No changes of coordinates, block labels, local probability tables or fitting quadratic are supplied. The algorithm does not search all partitions or all alignments. The all-size family below has a unique frequency alignment and recoverable blocks under compatible invertible linear changes.

### Why the fit is exact on the relevant outcomes

For block i compute its normalized Walsh spectrum by the fast Walsh transform of its sign truth table. Let S_i be the local frequencies with nonzero weight. Factorization of the sign of f implies the *joint probability distribution* is the product of the block distributions. Its support is therefore exactly the Cartesian product of the S_i. The algorithm never constructs that full product.

On each S_i, evaluate the local squarefree monomials, starting with the constant. Gaussian elimination finds a basis of their value columns and expresses each monomial's restriction in that basis. Products of these local basis functions are linearly independent on the Cartesian product: their evaluation matrix is a tensor product of full-column-rank matrices. Thus expressions in the product basis have unique coefficients. Compute those coefficients only for monomials that occur in the fit. A term of degree at most five meets at most five blocks, and each local factor expands into at most 2^B terms. Even the simple expansion into at most 2^(5B) terms per monomial has the required polynomial bound.

Let Q range over one constant and the linear and quadratic monomials internal to the recovered blocks. Solve the coefficient equations

    Q Δ = H Δ   on the product support.

This is linear in the coefficients of Q. The right side has degree at most five. For each candidate monomial m, form the support-reduced column for mΔ. Solving this system is equivalent to the stated agreement condition, including the case when some disagreement points are impossible. Any solution has the required evaluation cost, so an arbitrary solution of this *constrained* system suffices.

### Why both expectations are cheap

Let M(R) be the expectation of the sign of R under μ. The alignment identity gives, before a final complement,

    p = 1/2 − [M(Q) − M(Q+Δ)]/4.

Indeed 1[Δ=1]=(1−(−1)^Δ)/2, the two branches cancel on agreement, and replacing H by Q on populated disagreements is exact. Q and Δ are sums of local weights. Both expectations factor into products of local signed means computed from the same local probability tables. Local probabilities have denominator dividing 2^(2B); the joint denominator divides 2^(2N) for N branch wires. The integer bit costs therefore remain polynomial. This is where the width and fit requirements work together. A quadratic fit with unrestricted couplings would not have this evaluation guarantee.

## A family separating the two fit criteria

Use a selector bit b. For each of two five-wire blocks define

    g(a,x,y) = xᵀy + a xᵀ(I+M)y,   M = [[0,1],[1,1]],

with two-bit x,y. Uppercase letters are dual frequency labels. Both slices in a have flat Walsh magnitudes since I and M are invertible. Summing over x gives slice sign (−1)^(Yᵀ M_a^(-1) X), with M_a equal to I or M. Transforming the selector therefore enforces

    A = P(X,Y) = Yᵀ M X

because I+M^(-1)=M. Every choice of X,Y occurs. P is nonlinear, so this support is a genuinely nonlinear graph. Use primed labels A′,X′,Y′,P′ for the second five-wire block.

Add a separate three-wire product block for a local readout J equal to the product of its first two frequency bits. Add m more disjoint three-wire product blocks with analogous readouts J_i. A triple sign has squared Walsh mass 9/16 at zero and 1/16 at each of seven other points. Therefore every J_i is one with probability 1/8; J and all J_i are independent with sign mean 3/4.

Let f be the sum of the two five-wire phases and all triple phases. Set

    F = f + ba
    Δ = 1 + Σ_i J_i
    H = AΔ + P + J + X′₁(A′+P′)
    G = bH,  measured shift e_b.

The construction uses 14+3m data wires and polynomially many gates. The folded phases are f and f+a, and the frequency alignment flips A. Δ is indeed D_A H. On populated frequencies A=P and A′=P′. Thus H=J whenever Δ=1. J is a working local quadratic. No affine readout suffices even on populated disagreements: keep all other blocks fixed at a populated disagreement and vary the three-wire block of J over its full support.

On the full disagreement set *no quadratic at all* can match H. Fix the J_i blocks to zero so Δ=1 and fix the first five-wire block and the J block. The remaining dependence on the primed variables contains the nonzero cubic X′₁P′. Restricting a quadratic to this subcube cannot produce a cubic. Likewise the previous disagreement-hull method gives [0,1]: within ΣJ_i=0, either orientation is a graph A=P+J+X′₁(A′+P′)+c. Its defining function is nonlinear and has full domain in these other variables, so the graph has full affine span. The separate set ΣJ_i=0 contains the origin and every unit vector, so also has full affine span.

The cubic tensor on each five-wire block is da wedged with the nonsingular alternating polar form of xᵀ(I+M)y on four satellite wires. Every nonzero satellite direction gives a nonzero contraction. A direction with a-component one gives a contraction of rank at least four. In a direct-sum decomposition such a direction in a summand would require a summand of dimension at least five (the direction itself is in the contraction kernel). Hence the block has zero radical and is indecomposable. The analogous statements hold for a three-wire volume tensor. For a direct sum of zero-radical blocks, inserting arguments in different summands in the center equations forces every off-diagonal component of a central map to vanish. The block projections are themselves central idempotents. Round 51 consequently recovers these summands after a hidden linear change. Under such changes the two folded phases are related by an input translation and a frequency shift; zero radical makes that alignment unique. Changes of branch origin multiply Walsh amplitudes by a sign and preserve the squared law. All required local fits transform accordingly.

Taking Q=J proves the exact answer for all m,

    M(J) = 3/4,     M(J+Δ) = −(3/4)^(m+1),
    p_m = [5−3(3/4)^m]/16.

In particular p_m<5/16<1/3 at every finite size, and the complemented circuit is promised YES. Each added block changes the exact probability. Width five suffices at every size. The code may choose another equally valid fitted Q.

## Which earlier bounds fail here

The [full-disagreement fit](tool_inventory.md) has no solution and the [aligned hulls](aligned_branch_proof.md) remain unresolved, as shown above. The earlier [grouped approximation](quartic_readout_decision.md) has r=n−2, with n=14+3m: the cubic radical of F is the single b direction, which fixes t_a=1, leaving n−1 homogeneous difference dimensions including b.

There is also an exponential lower bound on the number of sums requested by the archived [quartic exact evaluator](quartic_readout_proof.md) on this family. This concerns its specified enumeration. It uses k≤2 selectors because fixing A and X′₁ makes H quadratic. For m≥3 every working choice of at most two selectors has a mask with nonzero A coefficient. Otherwise direction e_A is tangent to every cell; the derivative in that direction would be affine on the cell, yet it restricts to 1+ΣJ_i on the 2m pair coordinates with at most k linear conditions. The alternating polar rank there is at least 2m−2k>0. Restricting to codimension k can remove at most k rows and k columns in an adapted basis.

Take the selector cell containing the point A=1 with every other frequency coordinate zero. Holding all coordinates except the 2m pair coordinates fixed inside that cell shows its quadratic extension has polar rank R≥2m−2k. In Round 59 the possible differences supplied by a quadratic weight are an affine translate of its polar image. The first-phase radical imposes only t_a=1. At least one indicator-character twist is consistent: if e_A is outside the polar kernel, the polar image already moves the a bit; otherwise choosing a twist with A coefficient one toggles the radical equation at e_A. In a consistent call, at least R−1 homogeneous difference dimensions survive, and quotienting by the one-dimensional first-phase radical loses at most one more. Thus some call has d≥2m−2k−2≥2m−6. The old method enumerates at least 2^(2m−6) quadratic sums for m≥3 whenever it carries the exact computation to completion. Forecasts below use its actual selector choices and are stronger on the tested instances.

| m | Data wires | Old exact plan, quadratic sums | New maximum block width | Exact acceptance |
|---:|---:|---:|---:|---:|
| 2 | 20 | 10,880 | 5 | 53/256 |
| 4 | 26 | 164,480 | 5 | 1037/4096 |
| 8 | 38 | 41,943,680 | 5 | 307997/1048576 |

Other routes can still accept these circuits. The comparisons here establish a structural separation from the specified methods, without asserting classical hardness for the family.

## Verification and scope

The gate solver found the exact answer in the displayed coordinates and after inverse-transpose paired linear rewrites of both phase blocks (including mixing the measured wire). It also checked all four natural output complements. The natural 17-wire control matched an independent exact gate simulator; larger family answers used the independent formula above. Thirty additional small inputs matched full Walsh sums, and separate controls exercised a failed fit and a width refusal. On the four hidden constructions, R75's reduced min-fill route returned the exact answer within four seconds on all four. The new solver returned within four seconds on the 17-, 20- and 26-wire cases and timed out on the 38-wire case; the untimed structural check completed that same case exactly. Thus the new route added no timed decisions on these compact encodings.

After seeing those results, a separate encoding control expanded the two smaller hidden phase polynomials into monomials before compiling gates. The extracted phases and readout were identical to their compact counterparts. The 17-wire description grew from 530 to 9,754 gates, and the 20-wire description from 617 to 26,473. On the expanded encodings the general portfolio timed out on both; the new solver returned the exact NO probabilities 11/64 and 53/256 in 0.10 and 0.51 seconds. These are post-hoc, equivalent encodings of two previously tested circuits, with one timed call per method on this host. They show representation sensitivity and do not establish a general speed advantage.

This result needs an aligned pair of branches, a discoverable product law in a chart of affordable width, and a block-additive quadratic fit on the populated disagreements. The proof does not bound these properties for all promised circuits. The next structural question is whether exact local support identities remain usable when the blocks share a small boundary instead of factoring independently.

[Solver](supported_quadratic.py) · [Checks](supported_quadratic_checks.py) · [Recorded checks and plan forecasts](supported_quadratic_checks.log) · [Compact encoding timings](supported_quadratic_comparison.log) · [Expanded encoding timings](supported_quadratic_expanded.log)

Run from this research directory with the project dependencies installed.

```sh
OPENBLAS_NUM_THREADS=1 python supported_quadratic_checks.py
OPENBLAS_NUM_THREADS=1 python supported_quadratic_checks.py --comparison
OPENBLAS_NUM_THREADS=1 python supported_quadratic_checks.py --expanded
```
