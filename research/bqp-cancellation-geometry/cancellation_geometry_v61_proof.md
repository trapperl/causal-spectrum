# Round 61 — Discovering impossible Fourier outcomes

## What changed

Round 60 conditions the first phase on the input parity selected by the output measurement. Within each branch it must compute the mean sign of a quadratic frequency weight H under the actual intermediate distribution. Previously it searched for canceling *path differences*. This round first asks where the intermediate outcome itself can have positive probability. The distinction resolves the previous obstruction on a growing family. The assumptions on data wires, phase extraction and circuit layouts are unchanged from the [Round 60 proof](cancellation_geometry_v60_proof.md).

### Exact affine information

Let F be a cubic-or-lower Boolean branch phase on n bits. Write A(w) for its normalized Walsh amplitude and p(w)=A(w)^2. Fourier translation shows that

```
a·w=c for every w with p(w)>0    iff    F(x+a)+F(x)=c for every x.
```

In one direction shift x in the defining sum for A(w). If the two signs disagree the sum cancels in pairs. Conversely, if the Fourier support lies in the stated hyperplane, translating x by a multiplies every term of the inverse transform by the same sign. This recovers a constant derivative. Hence the complete list of these parity constraints defines the **smallest affine space containing the support**; there can be additional zeros inside it.

All such a lie in the radical K of the third derivative tensor. Round 21 computes its basis by binary Gaussian elimination. On K, the linear coefficient vector of the affine polynomial D_aF depends linearly on a (the shift appearing in composition changes only the constant). Take a second kernel to find all a for which this vector vanishes. Recompute the constant on each resulting basis vector, then use the Round 33 affine-equation solver to reduce the system. All steps take polynomial time in the explicit input. Old code in bqp_experiment_v5 already looked for an individual constant derivative during pair reduction. The change here is to recover their entire space and apply it to the measured Fourier readout.

Substitute the pivot equations into H, keeping the free frequency coordinates in their original bit positions. The simplified H agrees on every occupied outcome. If it is constant, normalization gives its signed expectation without evaluating a single amplitude. If it is affine, one quadratic signed sum suffices by the identity below.

### Exact nonlinear exclusions in small sets of parities

For any t, orthogonality in the Walsh expansion gives

```
sum_w p(w) (-1)^(t·w) = 2^(-n) sum_x (-1)^(F(x)+F(x+t)).
```

The right side is an exact quadratic Gauss sum for cubic F. For k specified linear parities, compute the moments at all XOR combinations of their masks. A k-bit inverse Walsh transform gives the exact mass of every binary pattern. The cost is at most 2^k-1 nontrivial Gauss sums plus O(k 2^k) transform operations. Dependent or zero masks are allowed; equal moments are cached. A zero mass excludes that entire pattern, since squared amplitudes are nonnegative. This is the standard autocorrelation/Walsh identity applied to certificate discovery, not a priority claim. See [Bera, Maitra and Tharrmashastha](https://arxiv.org/abs/1808.04448).

The solver tests the two bits of each remaining quadratic monomial when the inexpensive path-difference check has not already resolved the branch. If corner (a,b) is impossible for bits u,v, then (1+u+a)(1+v+b)=0 on the support. This replaces uv by an affine function in the readout. For remaining connected components of H, it asks Round 25 for the essential parity coordinates. For a component using at most three of them it recovers the exact marginal, fits an affine function on the occupied patterns, and accepts a replacement only if every one agrees. Components need not be probabilistically independent: agreement on every occupied outcome is sufficient. If unresolved, the solver retains the better of the original and simplified Round 59 path-difference forecasts, and may evaluate a readout using at most three essential parities directly. The exponential cap controls the final enumeration; polynomial discovery, including the fixed-size queries, is still performed.

## Results and family arguments

**Round 60's boundary.** For n=2m+1 wires and the previous hard branch F=R(a), all b translations leave F unchanged. Thus its Fourier b-register is identically zero, and H(u,v)=u·v is zero on the support. For the other branch F=a·b+R(a), the previous path-difference solver needs a single quadratic sum. Both statements hold for arbitrarily many disjoint cubic triples in R. The old readout-conditioned loop count is 2^m+1. The new complete gate calculation needs one quadratic sum plus polynomial discovery. At m=48 (97 data wires) both exact probabilities, (1+2^(-48))/4 and its complement, were returned with the enumeration cap set to zero. A hidden linear reparameterization at m=6 gave the same result through the ordinary output-bit entry point.

**A family whose hard branch has full affine hull.** Each of m disjoint blocks uses bits x,y,b,c, in addition to a shared measured bit z. Write F for the XOR over blocks of bxy+cxy+cx+zbx; G is z times the sum of the products of the frequency bits corresponding to b,c. Adding the sum of bx to F swaps the two input branches, with the same G and readout.

At z=0, summing over input b,c forces their frequencies to be xy and x(1+y), respectively. These cannot both be one. The quadratic readout is zero on this branch. No nonzero affine constraint exists: in each block the cubic is (b+c)xy, its radical is the direction flipping b and c together, and the derivative there is x, not constant. Different blocks give different x coefficients, preventing a nonzero combination from canceling. At z=1 both frequencies equal x(1+y). The reduced readout is their common bit, whose mean sign is 1/2 per block; independence here follows from the conditional product phase. Equivalently the solver obtains the whole branch by one autocorrelation. Thus p=(1+2^(-m))/4 or its complement; these are promised for m≥2. In each branch the old frequency-weight equations allow difference variations in b,c only. The first-phase radical intersects those variations in one direction b+c per block, leaving old d=m in both branches.

The new solver needs three moments per pair on the nonlinear branch and one moment on the affine branch: 3m+1 quadratic sums. At m=48 (193 data wires) it executed 145 sums, versus 2 × 2^48 in the earlier enumeration. These counts exclude polynomial overhead. The older exponential loops on large inputs were not run.

**Hidden parities and the limit of discovery.** Mask each pair of frequencies B,C in the readout by the same block-local frequency X: the old pair becomes (B+X,C+X). Use dual shears in the two gate oracles and preserve physical output z. The first branch's X is an independent fair frequency: for each allowed pair, either x is fixed or the remaining y sum constrains only its own frequency; the absolute amplitude is independent of the x frequency. Both values of each original pair member occur. After masking, all *individual physical pairs* on this branch have full support. The connected readout component (B+X)(C+X) still has only two essential parities. Round 25 recovers their span; the exact parity marginal certifies the component vanishes. The solver ran both labels at 97 wires using 145 quadratic sums. A separate seven-variable control has no affine constraint and all 21 physical pairs are full, yet four of eight patterns are impossible for a specified triple of parities.

A single shared mask X across all blocks gives a boundary. The readout terms now form one connected component of quadratic rank 2m; the physical pairs still omit no corner on the hard branch. The small-component discovery rule misses the hidden pairs, even though supplying (B_i+X,C_i+X) to the marginal evaluator verifies every exclusion. In tests at m=2,6,24 the solver correctly declined under a zero enumeration cap; the remaining path-difference dimension is m. Only the m=2 case was evaluated by fallback and statevector. No claim is made that discovering these pairs is computationally hard for another algorithm. The results give no general polynomial-time bound for BQP.

## Which project tools are in use?

| Status in this result | Project tools | Role |
| --- | --- | --- |
| Active on input | R44 layout verification, R45 bounded-degree predicate extraction, R60 output-selected split using R22 affine restrictions | Recover the two phases from gates and determine which branch expectations affect the measured bit. |
| Active in support discovery | v5 binary kernels, R21 cubic radical, R16 derivatives, R33 affine equations | Discover **all** parity equations on occupied frequencies and substitute them into the measurement. |
| Active on nonlinear cases | R16 exact quadratic sums, R18 Walsh transform, R24 Boolean evaluation, R25 essential parity coordinates | Determine exact joint parity probabilities and simplify readout terms on occupied patterns. |
| Active fallback | R59 path-difference grouping, including R17 interpolation and Gauss sums | Evaluate the residual exactly when cheaper certificates are insufficient, subject to the enumeration cap. |
| Independent checks | v5 statevector, exact small Walsh spectra, R60 parameter checks and regression suite | Check answers and certificate completeness. Reference probabilities never enter discovery. |
| Available alternatives outside this solver | R47 selector search, R51 block decomposition, R50/R58 bounded-width contractions and magnitude bounds | These answer different structural questions. This program does not race them or claim dominance over them. |

This audit is scoped to the two-phase solver. It is not a claim that every archived algorithm has been integrated or compared on every instance.

**Verification.** [Code](cancellation_geometry_v61.py) and [checks](cancellation_geometry_v61_checks.py) run with `OPENBLAS_NUM_THREADS=1 python cancellation_geometry_v61_checks.py`. All 168 random gate-list probabilities (including unpromised cases) matched the independent statevector. On each of the same small first phases the full affine hull agreed with exhaustive Fourier support, and the probability table for three random, possibly dependent parities matched explicit summation. The records flag exactly which constructed cases were also checked with statevectors. Large examples were checked against the family formulas. The Round 60 regression script reproduced its archived output byte for byte after exposing the shared branch-construction helper. See [raw records](cancellation_geometry_v61_results.jsonl).
