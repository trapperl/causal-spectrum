# Deciding a quartic readout by approximating groups of path differences

## Question and result

The [exact quartic-readout bound](quartic_readout_proof.md) pays for parities making the measured derivative quadratic. Can a deterministic *decision* bound avoid that search? Yes, when the first phase itself bounds the number of groups of path differences. There is also an explicit obstruction to extending the same error estimate without using the readout.

Use the same verified two-phase gate layout, or the explicit polynomial input. The first phase F is cubic or lower. The second phase G is quartic or lower. The measured parity has mask s. Write H(w)=G(w)+G(w+s) over the binary field. No restriction is imposed on the number of selectors of H. The following result gives a complementary coverage condition to the exact theorem, since its first-phase dimension can exceed the earlier dimension after using the readout. Running both routes with their polynomial caps covers their union.

**Claim.** A dimension r computable from F and s alone gives a deterministic decision algorithm costing poly(L,2^r) bit operations, including discovery, for input length L. In particular it runs in polynomial time if r=O(log L). It also works for any explicitly supplied G of fixed bounded degree, with a degree-dependent polynomial. The gate-reader claim here retains its degree-four extraction limit. The running-time assertion uses an explicit derandomization theorem, not a timing result.

## Keep the frequency variable until the last step

Let A(w)=2^(-n) sum_x (-1)^[F(x)+w·x]. The measured sign expectation is the sum over w of A(w)A(w+s)(-1)^H(w). It is at least 1/3 on promised NO cases and at most −1/3 on promised YES cases, before any optional output complement.

Use only the first set of equations in [Round 59](cancellation_geometry_v59_proof.md). Compute the radical K of the third derivative tensor of F. For a in K write D_a F(x)=b_a·x+c_a. At each fixed w and path difference t, translating x by a shows that the sum over x vanishes unless b_a·t=s·a. Solve these equations for a basis of K. Inconsistency gives E=0 (a gap input). Otherwise the allowed t form t0+S. Put U=S intersect K, r=dim S−dim U, and split the allowed t into M=2^r cosets of U. This uses polynomial-time binary linear algebra before any enumeration.

For one such coset C define its real signed weight
```
B_C(w) = 2^(-2n) sum_{t in C, x} (-1)^[D_t F(x)+s·(x+t)+w·t].
```
Then E=sum_C sum_w B_C(w)(-1)^H(w).

**Shape.** Each nonzero B_C is a constant magnitude times a quadratic sign on an explicitly computable affine support. Indeed write t=t*+Uu in basis coordinates. As in Round 59, the exponent is quadratic in (x,u): all cubic coefficients involving a free u direction vanish because that direction lies in K. The w dependence consists of a linear term and bilinear couplings to u. Put the *fixed* quadratic polar form on (x,u) in binary symplectic normal form. Each coupled pair contributes twice a sign whose exponent is the product of two affine functions of w, by summing (-1)^(ij+Ai+Bj) over i,j. Each radical coordinate contributes a factor two and one affine constraint on w, or zero when the constraint fails. Thus elimination returns the affine support, signed quadratic exponent and normalization with polynomial work and O(n)-bit dyadic coefficients. Empty supports can be skipped.

**Error normalization.** Each group has total absolute weight at most one, regardless of its dimension. For any coset D of U in the *input* space let A_D be the partial Walsh amplitude restricted to x in D, with the same 2^(-n) normalization. Then
```
B_C(w) = sum_D A_D(w) A_{D+t*}(w+s).
```
The product enumerates each ordered pair with difference in C exactly once. By Walsh orthogonality, sum_w A_D(w)^2=|D|/2^n. Summing over all D gives one. The map (D,w) to (D+t*,w+s) is a permutation, so the triangle inequality followed by Cauchy–Schwarz gives sum_w |B_C(w)| ≤ 1. These input cosets are only a device for the proof; the algorithm never enumerates them.

**Decision.** Multiply the recovered magnitude by the size of the affine support to get the group's exact total absolute weight. On that support the remaining sign is a bounded-degree polynomial sign in uniform affine coordinates: H plus the quadratic sign above. Viola's explicit generator for fixed-degree polynomials can estimate its signed mean deterministically within 1/(8M) by enumerating seeds. For a generator stated in terms of probability error use 1/(16M). Its seed length is O(log(n+1)+log(8M)) for fixed degree, so each enumeration takes poly(n,M) time. Zero-dimensional supports are evaluated directly. Since the M group weights are each at most one, the absolute error in E is at most 1/8, strictly below the promised sign margin of 1/3. Dyadic coefficients, seed averages and accumulated numerators require only polynomially many bits. Reversing an output complement is immediate. [Viola, The sum of d small-bias generators fools polynomials of degree d](https://www.khoury.northeastern.edu/home/viola/papers/d.pdf)

Rounds [63](cancellation_geometry_v63_proof.md), [64](cancellation_geometry_v64_proof.md) and [67](cancellation_geometry_v67_proof.md) already used this generator or its normalization requirement. The step here is the per-coset signed-measure decomposition and its unit bound before applying the generator. An unrestricted approximation to the bias of the original path polynomial would not justify the same error guarantee.

## Why the next step must account for cancellations

Use two bits a,b and m disjoint triples (u_i,v_i,h_i). Use the same wire names for the dual coordinates in G. Take
```
F = ab + sum_i u_i v_i h_i
G = ab (1 + sum_i u_i v_i)
s = e_b.
```
All m triples affect the readout. For F the cubic radical is exactly the a,b plane. The two translation equations fix t_a=1 and t_b=0; U=0 and r=3m. Each group consists of one difference. The normalized autocorrelation of a triple sign at zero is one, and at each of its seven nonzero shifts it is 1/2: precisely two of eight signs disagree. The a,b factor has unit correlation for the allowed shift, since its sign derivative cancels s·x up to a constant. For singleton groups the total absolute weight is exactly the absolute shifted autocorrelation, since the w dependence is only a parity sign. Factorization over triples now gives
```
sum_C sum_w |B_C(w)| = (1 + 7/2)^m = (9/2)^m.
```

Yet both promised labels occur after allowing an output flip. The Walsh spectrum of a triple sign has probability 9/16 at zero and 1/16 at each of seven other frequencies, so the event u_i v_i=1 has probability 1/8. The two-bit Walsh amplitude has sign (-1)^ab and uniform magnitude. In its shifted product the sign (-1)^a cancels the corresponding part of D_b G. The remaining acceptance event is a=1 and the parity of the m independent events u_i v_i=1 is odd, hence
```
p = [1−(3/4)^m]/4.
```
This is at most 1/4, and complementing gives at least 3/4. On the first three sizes, direct integer Walsh transforms give respectively p=1/16, 7/64, 37/256 and total absolute weights 9/2, 81/4, 729/8. These checks concern the identities; the generator was not implemented or benchmarked here.

Thus a polynomial bound on the *sum of absolute group weights* is already false on an easy, genuinely measured family. The example does not rule out different groupings or bounds on the actual signed errors. On this family conditioning on the frequency bit a leaves a constant or a sum of independent terms. A concrete next target is to discover, from general coefficients, a grouping that contracts those signed contributions before taking absolute values and to bound the cost of discovering it. The existing selector and block rules should be checked first on any proposed family.
