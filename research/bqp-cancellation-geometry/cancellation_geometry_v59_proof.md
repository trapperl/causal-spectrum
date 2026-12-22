# Round 59 — An exact decision algorithm from Fourier path differences

## Statement and access to the input

On n explicitly listed binary data wires, start at zero and apply a full Hadamard layer, a clean sign oracle for F, another full Hadamard layer, a clean sign oracle for G, and a final full Hadamard layer. Measure a data bit, or a data parity s with an optional complement. The layout and polynomial-extraction hypotheses are those of Rounds 44–45: reversible X/CNOT/Toffoli compute blocks, a verified mark and uncompute, and the existing bounded-degree predicate extractor (intermediate ANFs of degree at most four). Both extracted phases must be cubic or lower. Alternatively the two explicit cubic ANFs and readout mask may be supplied directly. L includes the data width and the input description. There is no promise that an arbitrary circuit with an equivalent unitary will be recognized.

**Theorem.** From this input one can in deterministic polynomial time either certify output probability 1/2 or compute an integer d and a grouping of path pairs. The exact output probability is obtainable with at most 2^d quadratic signed sums in time 2^d poly(L) and polynomial space. In particular the decision problem on this family with d = O(log L) is in P. No hidden chart is part of the input. The exponent d is a parameter of this algorithm, not a lower bound on other algorithms.

## Derivation

All vector operations, derivatives, and exponents of signs are over the binary field. Write D_t F(x) = F(x+t)+F(x) and H = D_s G. The latter is quadratic or lower. The intermediate Walsh amplitude before G is A(w) = 2^(-n) sum_x (-1)^[F(x)+w·x]. Pulling the final parity back through the last Hadamards gives a shift by s. Substitute the Walsh expansions for A(w) and A(w+s), and write the two paths as x and x+t. Before any output complement the Z expectation is

```
E = 2^(-2n) sum_(t,x,w) (-1)^[D_t F(x) + s·(x+t) + w·t + H(w)].
```

The output-one probability is (1-E)/2. A complemented output uses (1+E)/2.

**1. Discard exactly zero groups.** Find K, the radical of the alternating third derivative T of F, by binary linear algebra. For a in K, D_a F(x) = b_a·x+c_a is affine. Translating x by a at fixed t,w changes the exponent by (b_a·t)+(s·a), since derivatives commute. Unless b_a·t=s·a, this involution cancels the entire group. It suffices to impose these equations for a basis of K.

Likewise let J be the radical of the quadratic polar form of H. For b in J, D_b H is a constant e_b. Translating w by b proves the necessary equation b·t=e_b. Use a basis of J. Let the common solution space be t_0+S. An inconsistent system gives E=0. When consistent, keeping *all* terms for every surviving t preserves the exact original sum; the equations are necessary and need not detect all cancellations.

**2. Keep the interference between possible paths.** Let U=S intersect K. Set

```
d = dim S - dim U = rank of (t -> T(t,.,.)) restricted to S.
```

Elimination on the contractions of a basis of S returns a basis of U and representatives spanning a complement. Split the allowed differences into 2^d cosets of U. Within one coset write t=t_*+Ub, where b is a vector of free coordinates and U here denotes its basis matrix.

The displayed exponent is quadratic in the joint variables (x,w,b). In F(x+t_*+Ub)+F(x) the cubic part involving x alone cancels. Any cubic coefficient involving a b coordinate is a third derivative with a direction in K, hence zero. All remaining terms in the exponent already have degree at most two. **The sum over b stays inside the same quadratic sum.** This keeps cross-path interference without treating two independent lists of possible paths as separate branches.

**3. Cost.** Gaussian elimination discovers both radicals and the affine system in polynomially many bit operations. Interpolate each restricted quadratic from its values at the zero vector, the basis vectors, and their pairwise sums. There are O(n²) such values per coset. The existing integer quadratic Gauss routine eliminates coupled variables in pairs. The signed sum over each coset has at most 2n+dim U binary summation variables; intermediate integer bit lengths including accumulation over cosets are O(n). Iterate over the cosets in Gray order without storing their list. Cubic extraction, coordinate discovery, evaluation and normalization all obey the stated bound. The implementation reuses the R17 quadratic-sum code, the R21 radical and the R44–45 gate readers. Walsh differencing and quadratic Gauss sums are established tools; this note makes no literature-priority claim.

## How this answers the research plan

In coordinates where F(x,y)=x·My+a·x+R(y) with cubic R, all x directions belong to K. Their equations force M t_y=s_x. When this is consistent, the feasible y differences vary in at most dim(y)-rank(M) dimensions. Differences with the same y component differ only in x directions in K. Consequently the discovered d is at most the number of unresolved y bits in the plan, and can be smaller after using G. This argument survives an invertible linear change of the input coordinates with its dual Fourier change. Discovery runs on the actual coefficients. For square invertible M, d=0 whenever the affine system is consistent. This includes the paired Walsh identity in the [research plan](decision-research-plan.md) as a special case.

**Separation from the old selector parameter.** Let y consist of m triples. Take R(y) to be the sum of the m disjoint triple products, x to have 3m bits and M the identity. Here d=0 for every cubic G with consistent equations. Let k be the number of independent parities that must be fixed to make F quadratic on every coset as in Round 47. We show k ≥ m/2; fixing a coordinate per triple gives k ≤ m.

If W is a codimension-k common direction space, T vanishes on triples from W. Intersect W with the span of the first coordinate in each y triple. The intersection has dimension at least m-k, and contains a vector a of weight at least m-k by setting every pivot position of an echelon basis to one. The alternating bilinear contraction T(a,.,.) has rank twice that weight, because each selected triple contributes an independent rank-two block. W is isotropic for this bilinear form since a is in W. A form vanishing on W times W has rank at most 2k: in an adapted basis only the k remaining rows or columns can contribute. Thus 2(m-k) ≤ 2k. The lower bound remains true after any invertible linear scramble. This compares the two proved parameter bounds; it is not an exponential lower bound on every way to simulate these circuits.

In the gate checks the first phase and its Walsh dual receive paired inverse-transpose shears. The second phase is the scrambled dual plus a three-bit product on physical wires 0,1,2, optionally plus wire 0. The final derivative on the ordinary output wire 0 is the product of wires 1 and 2, optionally complemented, giving probabilities 1/4 and 3/4. The solver receives neither the scramble nor the dual. The theorem allows arbitrary second cubic phases even though these analytic controls use matched phases.

## Where the bound fails on promised inputs

On 2m+1 wires, write one wire as z and the others as w. Put Q(w)=sum_i w_(2i-1) w_(2i), F=zQ and G=zQ, and measure z. Optionally add z to G. The first cubic tensor has zero radical: a direction with z component one contracts on w,w to the nondegenerate polar form of Q; a nonzero pure w direction gives a nonzero contraction with a z direction by the same nondegeneracy. H=Q (possibly plus one), whose polar radical is the single z direction. The only difference constraint is t_z=0, giving **d=2m**. In contrast, fixing z suffices for the old first-phase selector.

For completeness the probabilities are promised, not just formal worst-case parameters. Conditional on z=0 the normalized Walsh spectrum on w is a point mass in amplitude at zero. Conditional on z=1 its entries have magnitude 2^(-m), since the Fourier transform factors into m transforms of a two-bit product. If the two spectra are A_0 and A_1, the amplitudes after also transforming z are (A_0 ± A_1)/2. Pulling back the output parity and multiplying these two amplitudes gives E=(1/2) sum_w (-1)^Q(w) (A_0(w)^2 - A_1(w)^2) = (1-2^(-m))/2. Thus p=(1+2^(-m))/4 or its complement. For m≥2 these are NO and YES, respectively. The new routine would enumerate exponentially many sums; the analytic formula and the older one-selector route remain cheap.

## Checks and scope

[The implementation](cancellation_geometry_v59.py) and [checks](cancellation_geometry_v59_checks.py) run with `python cancellation_geometry_v59_checks.py`. All 144 small random gate-list cases agreed with an independent exact statevector, including 60 cases where inconsistent difference equations certified p=1/2. The scrambled family gave one quadratic sum and both predicted probabilities at 6, 12, 24 and 48 data wires. The 6- and 12-wire scrambled examples also matched statevectors. On the obstruction family we checked exact evaluation and statevectors for m=2,3,4; for m=12,48 we checked d, the cap refusal, and recorded the analytic probability without executing the exponential sum. See the [raw results](cancellation_geometry_v59_results.jsonl).

The progress is an exact polynomial-time family with discoverable structure and growing selector cost, together with a promised family that defeats this particular enumeration. Neither bounds the cost on all two-layer inputs or on arbitrary BQP circuits.
