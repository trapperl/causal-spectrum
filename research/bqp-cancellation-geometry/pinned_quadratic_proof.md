# Quadratic readouts on input bits fixed by a private frequency

The [complementary affine proof](chain_cancellation_proof.md) fails its physical partition test if a cubic monomial occurs in both the first phase F and the shifted readout R. Here the same monomial can occur at every link. The extra information comes from the *value* of the private frequency. Some values determine input bits on the second interfering branch. We retain the frequencies on those coordinates until after summing the other frequencies. This gives a normalized Boolean sign mean even when quadratic interactions remain active.

We use the project's [verified two-phase gate layout](quartic_readout_proof.md), zero input, recovered first phase of degree at most three, second phase G of degree at most four, shift s, and R(w)=G(w)+G(w+s). The output sign before a complement is E=1−2p=Σ_w (−1)^R(w) A(w)A(w+s), with A the normalized Walsh amplitudes of F. L includes gate description and data width. Boolean polynomial arithmetic is squarefree over the binary field. [Round 64](cancellation_geometry_v64_proof.md) already used conditional quadratic spectra of the input phase. [Round 66](cancellation_geometry_v66_proof.md) used zero signed boundary bins. The result below uses a forced input value to remove a readout interaction from the *free* frequencies of a shifted overlap.

## The fixed-coordinate identity

Partition the input into a on S and x on X, with F(a,x)=c(a)+x·g(a). The components of g have degree at most two. Write the frequency as (u,v) and the shift as (s_S,s_X). For fixed a, summing x in the first amplitude fixes v=g(a). A candidate second assignment b must satisfy g(b)=w, where w=v+s_X.

Suppose P=P(v) is a set of coordinates known to equal one for every b with g(b)=w. An empty fiber is allowed; it will be rejected by the final equality test. After fixing v and the frequencies on P, assume that R is jointly affine in the other S frequencies. Take independent uniform a,y on S, let u₀ equal y on P and zero elsewhere, and define

    bᵢ = 1                                      for i in P,
    bᵢ = aᵢ + DᵢR(u₀,v)                          for i outside P.

Then the exact identity is

    E = E_{a,y} [ (−1)^[c(a)+c(b)+R(u₀,v)+(a+b)·u₀+b·s_S]
                  · 1{g(b)=v+s_X} ].

Indeed, expanding both amplitudes leaves the factor 2^(−2|S|) and the exponent c(a)+c(b)+R(u,v)+(a+b)·u+b·s_S. In the sum over the free frequencies the exponent is affine. Character orthogonality sets each free bᵢ to the value displayed above and contributes 2^(|S|−|P|). The remaining bᵢ are already forced. The coefficient becomes 2^(−|S|−|P|), exactly that of uniform a and uniform frequencies on P, even though P depends on a. Extending those frequencies by unused independent y bits leaves the result unchanged. In particular no per-link absolute weight is multiplied into the error. Using the first fiber in place of the shifted second fiber can give an incorrect certificate.

## A discoverable polynomial-time condition

Fix a constant C≥1. If gⱼ is a single squarefree monomial involving aᵢ, the event wⱼ=1 forces bᵢ=1. Choose at most C such j for each i. Let Pᵢ(v) be the OR of their wⱼ bits and put i in P exactly when Pᵢ=1. More general forced values could justify the identity; this recognition rule only uses positive monomials. For the given guards, certify affineness by checking the Boolean polynomial identities, for every pair of distinct i,k in S,

    (1+Pᵢ(v))(1+Pₖ(v)) DᵢDₖ R(u,v) = 0.

This is a coefficient check on *all* u,v and is sufficient on the reachable ones. It allows a quadratic edge with only one fixed endpoint and also accommodates cancellation of terms. Pᵢ has degree ≤C in v, so verification costs polynomial time for fixed C. A failed test is an abstention. The code tries the first C eligible private bits in wire order for each i.

For gate-only discovery, group wires occurring in exactly one first-phase monomial of size at least two, with no occurrence in any other monomial, by that unique monomial. Choose one such leaf from every nonempty group for X; other wires form S. Each choice makes F affine in X. Try all choices if their number is at most (1+n+|F|+|R|)², otherwise this route declines. Enumerate the admitted gate layouts. **Theorem:** for inputs with a passing choice in this polynomial search and fixed C, a deterministic polynomial-time algorithm decides the 1/3 versus 2/3 promise and achieves any inverse-polynomial additive probability tolerance. This condition includes the long chains below without supplying cut positions. It makes no completeness claim for all possible physical partitions or all possible fiber consequences. The graph recognition rule below also works beyond the leaf-choice budget.

To prove the runtime, substitute v=g(a). Each pin indicator has degree ≤2C in a and each coordinate of u₀ has degree ≤2C+1 in a,y. Set D=max(2,2C+1) and H=2C+2D. The selected bᵢ has degree at most H by the explicit formula Pᵢ+(1+Pᵢ)(aᵢ+DᵢR(u₀,v)). Replace the equality indicator by the sign mean on independent uniform t on X with exponent t·(g(b)+v+s_X). The complete exponent then has degree at most 3H, independently of the number of shared cubics and of the rank of their conditional quadratic forms. Its value at a point is computable in polynomial time from the coefficient lists.

By [Viola's fixed-degree generator, Theorem 2](https://www.cs.columbia.edu/~viola/papers/d.pdf), enumeration of a polynomial number of seeds estimates this normalized sign mean to δ in time polynomial in L and 1/δ for fixed C. With δ=1/8 the final probability error is at most 1/16. All finite averages are dyadic; their accumulators have polynomial bit length. The implementation uses the same explicit small-bias construction as the complementary solver and switches to exact enumeration only when its work exponent is no larger than the seed length. Constants in the general generator bound are very large.

There is an exact quadratic shortcut. At fixed a,v, if R restricted to u is quadratic and has no coupling between P and its complement, the free assignment b is independent of y. A failed fiber equality gives zero. Otherwise the remaining conditional contribution is a normalized quadratic Gauss sum on P multiplied by the known outer sign. The normalization is 2^(−|P|), with no assumption that the Gauss sum is positive or full rank. Mixed pinned/free edges use the general identity instead. [Gate solver](pinned_quadratic.py)

## The same cubic on every edge

On a simple graph use a vertex bit aᵢ and one private xₑ per edge e=ij. Take the first phase f=Σₑ xₑ aᵢ aⱼ and the identical readout polynomial J=Σₑ Vₑ Uᵢ Uⱼ on its frequencies. To realize its probability in the project layout, introduce b,d, set F=bd+f, s=e_b, and G=B(D+J), where uppercase B,D are frequencies. R=D+J. The two-wire bd factor has normalized Walsh amplitudes (−1)^(BD)/2; multiplication by the shifted copy cancels the sign of D. Consequently E is exactly the squared-Walsh mean sign of J for f.

Summing the private x's gives Vₑ=aᵢaⱼ with a uniformly sampled. More explicitly, the probability of v is the size of {a:g(a)=v} divided by 2^|S|, by Parseval. Conditional on that v the pre-Walsh vertex state is the normalized uniform superposition over the fiber. Every active edge fixes both endpoints to one on that entire fiber. The state factors on these fixed coordinates, so their Fourier frequencies are joint independent fair bits, independent of the other frequencies conditional on v. J ignores all other frequencies. We may therefore use fresh uniform y on all vertices. Putting ξᵢ=aᵢyᵢ gives **independent Bernoulli(1/4) bits** and the exact result

    p = Pr[ Σ_{ij∈edges} ξᵢ ξⱼ = 1 mod 2 ].

This argument requires no limit on the number of possible guards incident to a vertex. The sign exponent in the uniform a,y bits has degree four even for a dense graph. Hence deterministic inverse-polynomial approximation on every such graph follows from the same generator. A direct gate recognizer checks the bd pair, equality of all the cubic terms in F and R, one degree-one private leaf per triple, and distinct residual pairs. Private-leaf ambiguity inside a triple permits any one of the leaves. The graph identity proves correctness for the resulting representation.

* On a path with m links, keep two signed weights according to the last ξ bit. Start at (3/4,1/4). Each edge updates (A,B) to (3(A+B)/4,(A−B)/4). After m updates p=(1−A−B)/2. This takes O(m) arithmetic operations on O(m)-bit integers after clearing dyadic denominators. Long bare paths can be in the promise gap. Conditioning the original input vertices all to one activates the whole path's quadratic form on the pinned frequencies. Its polar rank on N vertices is 2 floor(N/2), by eliminating adjacent endpoint pairs. The exact recurrence thus handles unbounded conditional rank.
* On a tree, the two signed weights become two messages per edge. With parent value t, a vertex contributes 3 times the product of the children's messages at zero plus (−1)^t times their product at one. Divide the root message at zero by 4^N. Components multiply at the level of sign means.
* On a complete bipartite graph with sides k,l, the output is the product of the two side parities of ξ. Thus p=(1−2^(−k))(1−2^(−l))/4. Every size is promised NO and complementing gives YES. When both side sizes grow, the shared cubics and the required physical separator rank both grow. In particular, for the balanced graph one can pack linearly many disjoint constant-size connected edge gadgets containing triples (use disjoint fixed-size groups on each side). Any fixed-width old separator must hit each one. The cubic derivative coefficients at UᵢUⱼ identify the private translation for edge ij and those at VₑUᵢ identify the translation on its other endpoint. Thus the readout translation quotient is injective on all graph coordinates. The old visible-rank criterion also needs linear rank in the side size. This is a separation of criteria; it says nothing about other portfolio routes.

## A promised chain with long-range readout

Use a path with m=2k links, vertices 0,…,2k and private frequencies Vᵢ for link (i−1,i). Keep bd and s as above. Let o(i) be the odd endpoint of link i and define

    J₀ = (Σ_{j even} Uⱼ) (Σᵢ Vᵢ U_{o(i)}).

Every original chain cubic occurs in J₀. There are also distant quadratic interactions at fixed V. Each active term pins its odd endpoint, so the general test succeeds even when its even endpoint is free. Combine repeated odd-frequency terms over the binary field. The coefficient at odd vertex 2j−1 is a₂ⱼ₋₁(a₂ⱼ₋₂+a₂ⱼ). Whenever some coefficient is nonzero, the odd parity is fair (it includes a pinned odd bit) and the even parity is independently fair (at least one active edge pins an even bit). This follows from factorization of the conditional state on all pinned coordinates. If all coefficients vanish, J₀ is zero. Given the even inputs, the probability that all coefficients vanish is 2^(−number of changes between neighboring even inputs). Those changes are independent fair bits because the first even bit and the changes biject to the full even string. Hence

    p₀ = [1−(3/4)^k]/4.

This variant alone has a low visible rank on the even-coordinate cut. To separate both previous criteria on the **same promised chain**, keep the chain and add four independent three-wire product phases, one per new private frequency W,T₁,T₂,T₃. Each such bit is Bernoulli(1/4) by the same product-fiber identity (or by its eight Walsh values). Let T be the parity of the three T bits and let π permute the links. Use

    Q = Σ_{i=1}^m Uᵢ V_{π(i)},          J = J₀ + W(Q+T).

The additional interactions are affine in U at fixed private frequencies. In the first phase the interior link-private wires are unique leaves; endpoint ambiguities, the bd choice, and the four three-wire components give at most 2·4·3⁴=648 leaf choices, within the stated budget on these layouts. C=2 suffices. The new term retains a nonzero signed contribution because the mean sign of T is 1/8. Conditioning on W gives the exact identity

    p = 3p₀/4 + [1−M(J₀+Q)/8]/8,

where M is the original chain's squared-Walsh sign mean. Thus p≤3/16+9/64=21/64<1/3 at every length. Output complementation yields YES. The four-link opposite-half matching gives 409/2048; the main theorem suffices without knowing M in closed form.

The earlier complementary 2-SAT split is impossible because every original cubic appears in F and R. For the old visible rank, a translation supported on the paired (Uᵢ,V_{π(i)}) coordinates has a derivative whose terms involving W include W times the polar linear form of Q. No term of J₀ contains W. As the matching is nonsingular on all 2m paired axes, a constant derivative forces that translation to vanish. All these axes are independently visible. Pack disjoint runs of a fixed number of adjacent triangles, with one skipped link between runs, each longer than the old fixed block-width cap. Each run must be hit and all its coordinates except possibly vertex zero are paired. The global separator and its visible rank must both grow linearly with m. These claims refer to the extracted physical representation.

## Verification and remaining restriction

Run `python pinned_quadratic_checks.py` from this directory. Ninety small signed overlaps agreed with full integer Walsh transforms, including sixty private shifts. Every conditional Gaussian shortcut in these controls agreed with direct summation. A false guard on the wrong shifted fiber was rejected. The controls include general overlap signs, not all corresponding to derivatives of a second gate phase. Separate valid gate-list tests exercised both output complements and the independent gate simulator. The graph evaluator agreed with direct biased sums on all 1,023 nonempty labelled simple graphs on five vertices. The 128-link path and the 91-data-wire complete bipartite case were evaluated exactly through the gate reader. The strengthened two- and four-link gate lists returned 165/1024 and 409/2048, both matching the independent-gadget identity; the two-link result also matched the full 19-wire Walsh transform. The large general-purpose seed enumeration was not benchmarked. [Checks](pinned_quadratic_checks.py)

A specific obstruction remains when an interaction is activated by Vᵢ=0. Knowing aᵢ₋₁aᵢ=0 forbids 11 but fixes neither endpoint. At v=0 the present guard test can leave a quadratic on two free frequencies. Handling distant couplings under these exclusion constraints is the next question. Neither a failed guard nor the exponential cost of direct enumeration establishes hardness. This is a family theorem within the two-phase layout, not a general classical simulation of promised quantum circuits.
