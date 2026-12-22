# Two ways to decide overlapping nonlinear chains

In the [previous separator theorem](separator_walsh_proof.md), deleting K shared first-phase bits led to a worst-case error multiplier of 2^K. A chain of overlapping triangles can have one bit shared between successive pieces but require linearly many total deletions. We give two deterministic sufficient conditions for such chains. One counts how many independent combinations of separator frequencies the readout distinguishes. The other eliminates all interface sums exactly before the only approximation. It can succeed even if every interface frequency is independently visible. Both results apply beyond chains.

The input throughout is the [verified two-phase gate layout](quartic_readout_proof.md), with its intermediate degree budget, recovered first phase F of degree at most three, second phase G of degree at most four, and measured affine parity. Let s be the measured shift, R(w)=G(w)+G(w+s), and L include gate description and data width. Phases use binary squarefree polynomials. Put A(w)=2^(−n) Σₓ (−1)^(F(x)+w·x). Before complementing the output the exact identity is

    E = 1−2p = Σ_w (−1)^R(w) A(w) A(w+s).

The decision promise is p≤1/3 or p≥2/3. Both theorems also give inverse-polynomial additive accuracy. Neither requires a supplied assignment of wires to roles.

## 1. Complementary affine sums

**Theorem.** Suppose the physical coordinates can be partitioned into S and X such that F is jointly affine in X with S fixed, and R is jointly affine in the frequency coordinates on S with the frequencies on X fixed. There is a deterministic polynomial-time promised decision from the gate list. The sizes of S and X, the number of interactions crossing each cut, and the rank of the readout on S need no bound.

**Discovery.** Assign one Boolean variable to each wire, true for membership in S. For every pair of distinct wires in an F monomial, at least one must lie in S. For every pair in an R monomial, at least one must lie in X. These are binary clauses, and these are all the restrictions: uniqueness of the squarefree monomial expansion gives both implications. Solve this 2-SAT instance. Any satisfying assignment works. The implementation finds one by forcing each bit in turn and testing the implication graph for contradictory strongly connected components. This costs polynomial time, as does trying all verified layouts exposed by the gate reader. This discovery guarantee is for physical coordinates.

**Cancellation.** Write input as (a,x), frequency as (u,v), and express the two recovered polynomials as

    F(a,x) = c(a) + x·g(a),          R(u,v) = k(v) + u·h(v).

Here c,k have degree at most three and every component of g,h has degree at most two. Summing x by character orthogonality gives

    A(u,v) = 2^(−|S|) Σ_{a:g(a)=v} (−1)^(c(a)+a·u).

Insert this formula twice in E. The second copy at frequency (u+s_S,v+s_X) has a summation variable b satisfying g(b)=v+s_X. The coefficient of u in the sign exponent is a+b+h(v). Summing all u kills every term except b=a+h(v) and contributes 2^|S| to the surviving terms. Since v=g(a), each a now determines both v and b. No inversion or injectivity of g or h is needed. Exactly,

    E = E_a [ (−1)^(c(a)+c(b)+k(g(a))+b·s_S) · 1{g(b)=g(a)+s_X} ],
    b = a + h(g(a)),                  a uniform on S.

This step keeps off-diagonal interference: b can differ from a in arbitrarily many bits. In particular, it incurs no per-link approximation.

**Decision.** Replace the indicator by the uniform mean of the sign of t·(g(b)+g(a)+s_X) over |X| fresh bits. E is now the ordinary uniform sign mean of one Boolean polynomial on n bits. The degree of b is at most four, c(b) at most twelve, k(g(a)) at most six, and the term with t at most nine. Thus degree twelve suffices independently of the chain length. There is no outside prefactor. Evaluating this polynomial at a point takes polynomial time by evaluating the original coefficient lists. Enumerating the seeds of [Viola's fixed-degree generator, Theorem 2](https://www.cs.columbia.edu/~viola/papers/d.pdf) approximates E within δ in time polynomial in L and 1/δ. In particular δ=1/8 gives probability error at most 1/16, sufficient for the promise. Use the opposite sign of E for an output complement.

**Executable bound.** The [solver](complementary_chain.py) implements both the exact average over a and the deterministic generator. For d=12 and target sign error 2^(−q), set h₀=max(1,ceil(log₂ n))+(4+q)2^(d−1). Draw x,y independently and uniformly from GF(2^h₀) and output the n binary bits given by the ordinary binary coordinate inner products of y with 1,x,…,x^(n−1). Every nonempty parity has bias at most (n−1)/2^h₀ by the polynomial root bound, including n=1. The XOR of d independent copies has sign error at most 16 times that bias raised to 1/2^(d−1), by Viola. A defining irreducible polynomial can be found by enumeration and trial division in 2^O(h₀) time. Seed length is 2dh₀. The code uses the exact 2^|S| sum whenever its exponent is smaller. Either branch is bounded by a polynomial in n and 2^q for fixed d; bit lengths of the dyadic accumulators obey the same bound. The degree dependence is large. In the reported circuit checks the exact path was cheaper; the full degree-twelve seed enumeration was not timed.

## 2. When the separator is large but the readout sees few independent parities

This result allows arbitrary nonlinear local phases on constant-size pieces. The readout may genuinely be nonlinear on the separator frequencies.

Let T be the subspace of global translations t for which R(w+t)+R(w) is constant in w. On T write that constant as l·t for some linear extension l. Both T and an extension are computable in polynomial time by applying the [Round 61 support-equation algorithm](cancellation_geometry_v61.py) to R: first take the radical of its cubic part, then kill the remaining linear coefficients in each directional derivative, then recover the constant signs. Equivalently, l+T^⊥ is the affine hull of the Walsh support of (−1)^R. For a physical separator S define r=dim(projection of T^⊥ onto S). Purely linear readout signs shift the allowed frequencies but do not increase this rank.

**Theorem.** Fix a block width B. If some S of rank at most c log₂(L+2) leaves every component of the first-phase monomial graph of size ≤B, then a deterministic polynomial-time algorithm finds such a separator and decides the circuit under the promise. The number of separator vertices is unrestricted.

**Discovery.** Choose a matrix whose rows span T^⊥; label each wire by its column. The rank of S is the rank of its labels. Search over spans of labels, starting at zero. At each node delete all vertices whose label lies in the current span; these include all zero labels. If a remaining component has more than B vertices, take a connected subset of B+1 vertices. Every feasible separator must hit this witness. Branch on adding the label of each of its vertices. Each choice increases the rank; stop after the allowed rank budget. If a feasible separator exists, following witnesses within it stays inside the span of its labels, and deleting additional vertices in that span can only help. This proves completeness. Iterative deepening also finds the minimum rank. The search costs (B+1)^O(r+1) times polynomial work, hence polynomial at the stated bounds, with no chain order or cut set supplied.

**Cancellation.** Let K=|S| and keep the notation (a,x),(u,v). At fixed a write F=c(a)+Σᵢ fᵢ,ₐ(xᵢ), assigning each local function zero constant. Let Aᵢ,ₐ be its normalized Walsh table. In the [coherent separator expansion](separator_walsh_proof.md), change variables from a,b to a,d=a+b. At fixed a,v,d, the only u-dependent sign is (−1)^(d·u+R(u,v)). For t∈T supported on S, translating u by t reverses this sign unless d·t=l·t. The permitted differences therefore lie in the projection of l+T^⊥ onto S (an affine space of size 2^r). Indeed the annihilator inside S of T intersected with S is exactly the projection of T^⊥. Let D be this entire coset. Orthogonality gives the exact normalized formula

    E = Σ_{d∈D} E_{a,u} [
        (−1)^(c(a)+c(b)+d·u+b·s_S)
        Σ_v (−1)^R(u,v) ∏ᵢ Aᵢ,ₐ(vᵢ) Aᵢ,ᵦ(vᵢ+sᵢ) ],
    b=a+d,                 a,u uniform independently on K bits.

In particular the inner expectations carry no factor exponential in K. For each constant-width component the signed measure in vᵢ has total variation at most one by Cauchy–Schwarz. As in the separator proof it is represented exactly by a table from 2bᵢ+1 fair bits to a frequency and sign, where bᵢ≤B. Missing absolute mass is filled with pairs of opposite signs at one frequency.

There is an additional degree issue because a is now random. Each of the at most 2^B−1 nonconstant local monomial coefficients is a polynomial of degree at most two in a. This remains true at a+d for fixed d. Use a canonical table order for every possible pair of coefficient lists. Each lookup output bit is a Boolean function of at most 2(2^B−1) coefficient bits and 2B+1 fresh bits. After substitution its degree is at most D_B=4(2^B−1)+2B+1. This bound is independent of how many separator bits influence a block. The signed product against R is therefore a uniform sign mean of degree at most max(3,3D_B) on O(n) bits for fixed B. The uniform a,u, the local sign bits, and the displayed outer sign are all included. No Cartesian product table is formed.

Estimate each of the at most 2^r such means to error 2^(−r)/8 by Viola's theorem. The total sign error is at most 1/8. Discovery, enumeration and arithmetic are polynomial for fixed B, r=O(log L). The same argument gives inverse-polynomial error in p. [Discovery and exhaustive identity checks](visible_separator_checks.py)

## Infinite chains and the difference between the criteria

Use chain coordinates z₀,…,zₘ and x₁,…,xₘ plus two extra wires b,d. The first phase and shift are

    F = bd + Σᵢ zᵢ₋₁ xᵢ zᵢ,             s=e_b.

Each triangle shares one z with its neighbor. Use capitals for frequency bits. For a Boolean J on the chain frequencies choose G=B_freq D(1+J), giving R=D(1+J). Here B_freq denotes the frequency of b, independent of the block-width notation. Folding on b puts the D frequency at zero in branch zero and one in branch one; the chain is identical in both branches. Thus p=(1−M(J))/4, where M(J) is the mean sign of J under the chain's squared Walsh distribution. Complementing the final parity gives 1−p. All the displayed gates can be obtained with the project's polynomial-size monomial oracle.

For any fixed width B the old global separator condition needs Ω(m) deletions in this physical layout, even with its exemption for large quadratic components. Pack vertex-disjoint runs of a fixed number of consecutive triangles, skipping one triangle between runs. Make every run longer than B vertices. Each is connected and has a cubic monomial, so each must be hit. This lower bound concerns the earlier theorem's stated input graph; other algebraic simplifications can apply.

**One collective parity.** For even m set J=Σⱼ Zⱼ + Σᵢ Xᵢ Xᵢ₊ₘ/₂, with the pair sum over 1≤i≤m/2 and the Z sum over j=0,…,m. Taking all z coordinates (and b) as separator gives visible rank one and singleton residual pieces. To calculate M analytically, condition on z=a. Summing the x's forces Xᵢ=aᵢ₋₁aᵢ. The character on *all* Z's forces the second copy of a to be its bitwise complement. Both copies yield the same X precisely if every adjacent pair of a bits differs. There are two alternating strings, both giving X=0. Thus M=2^(−m) and p=(1−2^(−m))/4. Gate-level discovery found two allowed differences for all tested lengths, including 42 separator wires at m=40.

**Each interface separately visible.** Let π be any permutation of the links and set J=Σᵢ Zᵢ X_π(i). The complementary affine condition holds with all z and b on S and x and d on X. For M the first sum forces vᵢ=aᵢ₋₁aᵢ. The second forces b₀'=a₀ and bᵢ'=aᵢ+v_π(i). Hence M is precisely the fraction of uniform a for which bᵢ₋₁'bᵢ'=vᵢ for every i. All remaining signs here are positive. In particular 0≤p≤1/4 for every permutation, so every family member is promised. This conclusion applies to the matching connecting opposite halves as well as the local matching.

For the identity permutation bᵢ'=aᵢ(1+aᵢ₋₁). If any vᵢ=1 then bᵢ'=0 and that equality fails. If all vᵢ=0, then b'=a and all equalities hold. The allowed strings are exactly those with no consecutive ones. Counting by the last bit gives Fib(m+3) such strings of length m+1, with Fib(0)=0 and Fib(1)=1. Consequently

    p = (1 − Fib(m+3)/2^(m+1))/4.

On this second family the visible-rank theorem also loses its guarantee for any fixed B. The quadratic part of a derivative of D·Σᵢ Zᵢ X_π(i) in direction t contains t_D Σᵢ Zᵢ X_π(i) and D times the polar linear form on the 2m paired variables. For a constant derivative it is necessary that t_D=0 and all 2m paired components of t vanish. Thus each deleted paired coordinate contributes one independent visible dimension. Except for z₀ all chain coordinates are paired; the disjoint-runs argument forces Ω(m) visible rank. The gate-level complementary sum succeeds regardless. This establishes a separation of sufficient conditions, not a lower bound against the full portfolio.

## Checks and scope

- The complementary solver's 2-SAT criterion matched exhaustive partitions on 120 small phase pairs. All 87 accepted pairs matched a direct Walsh calculation and the other 33 had no valid split. Small constructed gate lists and their output complements also matched the independent gate simulator.
- Both local and distant matching chains were evaluated to 12 links with the exact reduced sum. At 12 links (27 data wires) the probabilities were respectively 3791/16384 and 3139/16384. Direct full Walsh checks were run through six links. Separately 93 small-field character tests checked the base generator construction.
- The visible-rank search and sign formula matched exhaustive rank minimization and direct Walsh evaluation on 60 small inputs. Nine required an affine coset excluding difference zero. The collective-parity runs beyond six links checked discovery only.

Reproduce with `python complementary_chain_checks.py` and `python visible_separator_checks.py` in this directory. The deterministic decision bound is mathematical. These checks do not benchmark asymptotic performance. The argument reuses [R10's independent-set affine expansion](cancellation_geometry_v10.py), [R61's translation equations](cancellation_geometry_v61.py), the [prior signed local sampler](separator_walsh_proof.md) and Viola's generator. It does not assert novelty of Fourier elimination or pseudorandomness.

An unresolved case is a chain where many independent boundary frequencies enter the readout *and* no complementary affine partition exists. A triple appearing in both F and R is already a local obstruction to that partition: at least two of its wires would have to be in S and at least two in X. The next constructive question is whether locally quadratic sums can replace the two exact affine eliminations while keeping a bounded-degree, correctly normalized final sign mean. General promised quantum circuits remain outside both guarantees.
