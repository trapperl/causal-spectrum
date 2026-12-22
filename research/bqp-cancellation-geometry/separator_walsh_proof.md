# A deterministic promise decision with a logarithmic separator in the first phase

## Claim

Consider the project's verified two-phase Hadamard/Boolean-phase layout with an affine final readout. Use the [existing bounded-degree gate extractor](quartic_readout_proof.md). The first recovered Boolean phase F has degree at most three, the second G has degree at most four, and L includes the gate description and data width. All Boolean polynomials are squarefree over the binary field. Fix constants B ≥ 1 and c ≥ 0.

Build a graph on the first-phase variables, joining two variables whenever they occur in the same monomial of F. Suppose there exists a set of at most c log₂(L+2) vertices whose deletion leaves every component either

- of size at most B, or
- without a cubic monomial all three of whose vertices survive.

**Theorem.** Given just the gates and output wire, there is a deterministic polynomial-time algorithm for the usual promised decision on these inputs. It can approximate the acceptance probability to any prescribed inverse-polynomial additive error. The second phase can couple arbitrarily many components through its monomials. Both translated-branch alignment and a quadratic fit to the measured readout can be dispensed with. The bound is for fixed B and c. It concerns approximate probability and exact promised *decision*.

The earlier [supported quadratic theorem](supported_quadratic_proof.md) gives exact probabilities and permits blocks of logarithmic width under its stronger readout conditions. [Round 64](cancellation_geometry_v64_proof.md) and the [grouped quartic decision](quartic_readout_decision.md) already derandomize bounded-degree sign tests. [Round 45](cancellation_geometry_v45.py) already conditions a doubled sum on a small cubic cover for a quadratic readout derivative. The result here is a different sufficient condition. Its main step is a locally samplable representation of **signed products of different conditional Walsh amplitudes** with a global error multiplier controlled solely by the separator. A large number of leftover nonlinear blocks is allowed.

## Finding the separator

At any stage take a connected component larger than B containing a surviving cubic triple. Start from that triple and grow a connected vertex set to size D = max(3,B+1). Such a set exists, including when the triple alone already exceeds B. Delete the entire set and repeat. Stop when the residual condition holds. Each deleted set is connected, has more than B vertices, and contains an original cubic triple. Any feasible separator must hit it. The deleted sets are disjoint, so if the optimum is k the algorithm removes at most Dk vertices. Connected components, surviving triples and witnesses can all be found in polynomial time. Reject this route if the resulting size K exceeds Dc log₂(L+2). A parser with several candidate layouts can examine all its polynomially many candidates under the same budget. No partition or selector assignment is advice.

This condition is stated in the extracted coordinates. Any independently computed polynomial-size list of invertible linear charts can also be tried, using the inverse transpose on frequencies and the transpose on the frequency shift when the old input is C times the new input. A guarantee in an unspecified hidden chart would additionally require a discovery theorem.

## Keep the interference between separator assignments

Let s be the frequency shift from the final parity and put R(w)=G(w)+G(w+s), of degree at most three. Write A(w)=2⁻ⁿ Σₓ (−1)^(F(x)+w·x). The exact pre-complement measured sign in this layout is

    E = 1−2p = Σ_w (−1)^R(w) A(w) A(w+s).

This is the [shifted-overlap identity](quartic_readout_proof.md). An output complement negates E. The formula also handles s=0.

Write w=(u,v₁,…,vₘ), with u on the K separator bits. At a separator input a, F is cₐ plus a sum of component phases fᵢ,ₐ. Mixed monomials cannot remain between residual components by construction. Let Aᵢ,ₐ be the normalized Walsh amplitudes of fᵢ,ₐ. Then

    A(w) = 2^(−K) Σ_a (−1)^(cₐ+a·u) ∏ᵢ Aᵢ,ₐ(vᵢ).

For fixed a,b,u define νᵢ(v)=Aᵢ,ₐ(v) Aᵢ,ᵦ(v+sᵢ). Substitute the last identity twice. The contribution at a,b,u is 2^(−2K) times

    (−1)^(cₐ+cᵦ+(a+b)·u+b·s_separator)
        × Σ_{v₁,…,vₘ} (−1)^R(u,v₁,…,vₘ) ∏ᵢ νᵢ(vᵢ).

There are 2^(3K) choices of a,b,u. Parseval and Cauchy–Schwarz give Σᵥ |νᵢ(v)| ≤ 1, since both amplitude vectors have Euclidean norm one. In particular the total variation bound for the inner product measure stays at most one regardless of the number of components. Terms with a ≠ b matter. On the two-wire control F=G=x₁x₂, s=e₁ and separator x₂, the exact probability is zero. Discarding those terms gives 1/2.

## Represent each inner sum by a bounded-degree Boolean sign

For a component of width bᵢ ≤ B, compute both short Walsh tables. The numbers νᵢ(v) have common denominator T=2^(2bᵢ). A deterministic lookup indexed by 2bᵢ+1 uniform bits returns a frequency V and a sign bit J. Allocate 2T|νᵢ(v)| entries to frequency v with its indicated sign. Pair the remaining entries at frequency zero with opposite signs. The number of remaining entries is even and nonnegative. This gives exactly

    E[ (−1)^J 1{V=v} ] = νᵢ(v).

Each lookup output bit, including the sign, is a Boolean function of at most 2B+1 independent bits and hence has degree at most 2B+1. This does not require the local frequency support to be affine.

A larger residual component has quadratic conditional phases for *every* a and b. For a quadratic of polar rank r its normalized Walsh amplitude is zero off an affine subspace and has magnitude 2^(−r/2) on it, with a quadratic sign in affine coordinates. To see constructivity, reduce the alternating polar matrix by binary elimination to r/2 paired coordinates and radical coordinates. Absorb affine terms into the pairs by shifts. Each pair contributes magnitude 1/2 and a bilinear frequency sign, and summing the radical imposes affine equations. The residual constant contributes its sign. This yields the support, sign and rank in polynomial time, including constant and affine phases.

Intersect the two affine Walsh supports, shifting the second by sᵢ. If the intersection is empty, the whole term vanishes. Otherwise use Gaussian elimination to sample the intersection uniformly by an affine function of d independent uniform bits, where d is its dimension. Accumulate the two quadratic signs in a single bit J. The signed measure thereby represented must be multiplied by the positive dyadic factor λᵢ=2^(d−(rₐ+rᵦ)/2). This is its total variation and is at most one. This construction also works for a zero-dimensional intersection and retains relative signs.

Use independent uniform bits for all component samplers. Multiply the large-component prefactors to get λ ≤ 1. The inner sum is exactly λ times the uniform sign mean of

    P = R(u,V₁,…,Vₘ) + Σᵢ Jᵢ.

Degree(P) ≤ 3(2B+1). The degree bound does not grow with the number of pieces, the density of the readout, or the size of a quadratic component. P can be evaluated on a bit string in polynomial time from the lookup tables, affine parametrizations and recovered R. The number of underlying bits is O(n) for fixed B. No global product support is enumerated.

## Error and running time

Use [Emanuele Viola, Theorem 2](https://www.khoury.northeastern.edu/home/viola/papers/d.pdf). For fixed degree d, enumerating the seeds of the explicit generator estimates a Boolean sign mean to additive error δ in time polynomial in the number of bits and 1/δ. The seed length is O(d log(n+2) + d 2^d log(2/δ)). Halve the tolerance if using a convention that bounds probability error. This use is deterministic. Zero-bit samplers can be evaluated directly.

Each inner error is at most δ because λ ≤ 1. Summing all errors with the outer coefficient gives |Ê−E| ≤ 2^K δ. For example, δ=2^(−K)/8 gives error at most 1/8 on E and 1/16 on p; thresholding at 1/2 then decides either side of the 1/3 versus 2/3 promise. For probability tolerance η one may use δ=min(1/2, 2η·2^(−K)). There are polynomially many terms because K=O(log L), and 1/δ is polynomial for inverse-polynomial η. The component amplitudes or prefactors and the uniform seed averages have dyadic denominators of polynomial bit length. A common seed length may be used for every term, padding unused bits. Products and accumulation therefore have polynomial bit cost as well. This completes the decision proof. The generator's degree dependence can make this bound very expensive in practice.

## An all-size promised family outside the alignment hypothesis

Take t ≥ 4, h ≥ 1 and t independent stars. Star j has one hub aⱼ and h pairs xⱼᵢ,yⱼᵢ. Append h independent triples with variables uᵢ,vᵢ,zᵢ. Define

    F = Σⱼ aⱼ Σᵢ xⱼᵢ yⱼᵢ + Σᵢ uᵢ vᵢ zᵢ.

On frequency labels let Xⱼ be the parity of the h frequencies dual to the xⱼᵢ, and Uᵢ the frequency bit dual to uᵢ. All sums in the following polynomials are binary. With A₁ the hub frequency, use

    H = X₁ + X₂ X₃ (Σ_{j=4}^t Xⱼ + Σᵢ Uᵢ),
    G = A₁ H,      s = e_{a₁}.

Thus R=H. These phases have polynomial-size gate descriptions by the project's monomial oracle. For h=2^t and B=3 each oversized star needs at least one deletion and deleting its hub suffices. The exact minimum is t=Θ(log L), while a set hitting **all** cubic monomials needs at least t+h coordinates. Each of the t stars and h residual nonlinear triples enters the measured readout.

Fold on the first hub as in [Round 60](cancellation_geometry_v60_proof.md). Its zero branch is independent of its first star's satellite inputs. The one branch contains the quadratic Σᵢ x₁ᵢ y₁ᵢ on those same inputs. A translation and an affine sign twist of the zero branch cannot create that quadratic, so the previous alignment identity fails. In the one branch, X₁ is an independent fair bit, giving sign mean zero. In the zero branch, X₁=0. For each other star, ignoring its hub frequency eliminates interference between the two equiprobable hub slices by character orthogonality. The zero slice concentrates on zero frequency and the quadratic slice has flat spectrum. Hence Pr(Xⱼ=1)=1/4. Each independent triple has squared Walsh mass 9/16 at zero and 1/16 at each nonzero bin, giving Pr(Uᵢ=1)=1/4 as well. All these bits across pieces are independent.

The event X₂X₃=1 has probability 1/16, and the signed bias of the remaining parity is 2^(−(t−3+h)). The zero-branch sign mean is 15/16 + 2^(−(t−3+h))/16. The folded formula p=1/2−(M₀−M₁)/4 gives

    p(t,h) = 17/64 − 2^(−(t+h+3)) < 1/3.

Complementing the output gives a YES family. This separates the hypotheses of the two proofs. Other project methods may also decide these examples.

## Checks and remaining question

Run `python separator_walsh_checks.py` in this directory. Forty-eight seeded small cases compared the complete signed separator expansion with direct Walsh evaluation. A two-wire control also used the independent gate simulator. Across 96 pairs of small quadratic phases, direct transforms gave 82 nonempty affine intersections with flat magnitude and quadratic sign and 14 empty intersections. The two star-family controls below also passed gate extraction. Direct Walsh transforms gave 67/256 and 135/512 for (t,h)=(4,1),(5,1), and the existing alignment test declined both. Separator discovery alone was exercised at 180, 421 and 966 data wires, returning 16, 20 and 24 vertices against optima of 4, 5 and 6. These last checks do not evaluate those circuits. The companion is an exhaustive identity checker for small inputs. The runtime guarantee uses the published generator; seed enumeration was not benchmarked.

The theorem budgets a *global* set of shared bits. It does not yet handle a long chain of overlapping nonlinear blocks that has a small interface at every cut but needs linearly many vertices deleted to split it into bounded pieces. Extending the signed-sampler construction to that setting would require preventing either the accumulated error multiplier or the sampler degree from growing at every interface. General promised circuits also need a coverage argument beyond this two-phase layout.
