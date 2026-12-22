# Round 60 — A coupled obstruction and a readout-conditioned algorithm

**Answer to Round 59.** There are two-cubic-layer circuits with a single data-bit readout, with both promised labels, for which the selector parameter k and the path-difference parameter d are simultaneously linear in data width. Their first cubic tensor is indecomposable over the binary field, even after any invertible linear change of data basis. A third algorithm, obtained by conditioning before recomputing path differences, solves the first family with one quadratic sum. A second family shows that even this revised algorithm can require exponentially many sums. Both families have polynomial-size gate descriptions. These are lower bounds on the specified enumerations, never on the complexity of the decision problem itself.

## Condition on the bit the measurement selects

Use the [Round 59](cancellation_geometry_v59_proof.md) circuit model and gate extraction assumptions. For an ordinary readout z, fix the first-layer input bit z=j. Let A_j(w) be the normalized Walsh transform of the sign of the restricted first phase F_j on the other wires (thus its squared amplitudes sum to one). Write H(w)=G(0,w)+G(1,w). If C_j is the expectation of (-1)^H(w) under the distribution A_j(w)^2, then the final Z expectation and the output-one probability are

```
E = (C_0-C_1)/2,       p=(1-E)/2.
```

Indeed, after the first phase and Fourier transform the amplitudes on the two frequency values of z are (A_0+A_1)/2 and (A_0-A_1)/2. The output Z is a shift between these frequencies before the final Hadamards. Their phase-weighted overlap, summed in both directions, gives the difference of squares. Each C_j has the Round 59 quadratic-weighted overlap formula, now with shift zero in the path-pair sign and H supplied as the frequency weight. The weight need not be the derivative of a phase along the *new* zero shift. The implementation shares the underlying overlap evaluator with Round 59.

For a nonzero parity s, choose a pivot in its support and use s·x as the first coordinate, retaining the other physical coordinates. Each frequency pair w,w+s has a unique representative with pivot zero. The remaining frequency labels there have the original nonpivot coordinates. The two branches are precisely the affine restrictions s·x=j; the weight is D_sG restricted to zero pivot. A zero readout parity is constant. The method includes an optional affine output complement.

Discover the branch dimensions d_0,d_1 by linear algebra on the restricted phases. The cost is (2^d_0 + 2^d_1) poly(L) and polynomial space, with an inconsistent branch contributing zero work to the sum count and zero overlap. Roots, branches, and their sign are determined by the circuit. No search over potential splits or reference probabilities is involved.

## One family defeating both earlier parameters

Take positive even ell, m=1+ell, and n=1+2m=2ell+3 data wires. Label them z, a=(a_0,a'), b=(b_0,b'), with a',b' of length ell. Measure z in both instances, without an output flip. On successive pairs use the binary matrix C with diagonal blocks [[0,1],[1,1]]. Both C and C+I are invertible. Define P(v') as the sum of the pairwise products v_1 v_2 + v_3 v_4 + ..., and R_0(a') as the sum of floor(ell/3) disjoint triple products. Addition of phases is binary. The two values of e change only quadratic couplings in F:
    
```
F_e(z,a,b) = (z+e) a·b + a'·Cb' + a_0 P(C^T a') + R_0(a')
G(h,u,v)   = h [u_0 + P(v')]
```

Second-phase coordinates h,u,v are the Fourier counterparts of z,a,b. The same G and the same measured wire are used for both e. Each family member can be compiled by the existing monomial phase-oracle builder in polynomial size.

**Probability and new cost.** In the conditional branch j=e, summing over b forces v_0=0 and v'=C^T a'. Summing over a_0 forces u_0=P(v') on the Fourier support. Hence H=u_0+P(v') vanishes everywhere that this branch has mass and C_j=1. In the other branch the bilinear pairing matrix diag(0,C)+I is invertible: for each v there is exactly one a, so all Fourier amplitudes have the same magnitude 2^(-m), whatever R_0 is. H is balanced due to u_0, giving C_j=0. Thus p=1/4 for e=0 and p=3/4 for e=1.

The generic conditional solver attains this without being told the formula above. In each restricted first phase all pure b directions have affine derivatives and belong to its cubic radical. The affine support constraints from H fix every difference coordinate except those in b'. Therefore all homogeneous surviving differences belong to the radical, leaving dimension zero in a consistent branch. In the full-pairing branch the b-translation equations also force the a difference to vanish, whereas the linear term u_0 of H forces its first coordinate to be one. This branch is inconsistent; the other has nonzero overlap and requires one quadratic sum. Removing the whole a_0 P(C^T a') term changes the two probabilities to 1/2 minus or plus 2^(-ell/2)/4. Both fall inside the promise gap. This checks that the stated cubic correlation can matter to the decision.

**The first cubic tensor has no independent direct-sum blocks.** More generally, consider a first phase with cubic part z a·b plus any cubic in a. Write T for its alternating third derivative and B for the space of pure b directions. For nonzero b in B the contraction T(b,.,.) is the alternating form pairing the z coordinate with the linear form b·a, of rank two. The intersection of the radicals of all these contractions is exactly B. A vector in the radical of T must be in B, and every nonzero vector there has a nonzero contraction. Thus T has zero radical.

Suppose T admitted a nontrivial direct sum on X and Y. Both summands would have zero radical. A vector with nonzero components in both summands would give contraction rank at least four (the ranks of two nonzero alternating forms add). Consequently every nonzero b lies wholly in X or wholly in Y, and all of B lies in the same summand: otherwise adding one vector from each side violates the rank-two property. If B lies in X then Y is in the radical of every contraction by b, hence Y is contained in B and therefore zero. This argument is invariant under invertible changes of basis. It excludes a tensor direct sum; it does not exclude a conditional split or claim that every term must be evaluated to find the answer.

**Round 59 path differences.** The first radical is zero, and H=D_hG has quadratic rank ell. Its affine radical equations are consistent and leave exactly the ell difference coordinates corresponding to v' free. In particular the u_0 derivative pins the a_0 difference to one. Hence d=ell on each label. Round 59 enumerates 2^ell quadratic sums.

**Round 47 selectors.** Restrict z,b,a_0 and any unused a' coordinates to zero. The cubic becomes r=floor(ell/3) disjoint volume forms on 3r coordinates. A common direction space of codimension k that kills the cubic tensor restricts to a subspace W of dimension at least 3r-k on these coordinates. We show dim W ≤ 2r. Take a basis w_1,...,w_h of W and a generic vector a=sum_i t_i w_i over the rational function field in the t_i over GF(2). A triple is active if the projection of W to it is nonzero. If there are u active triples, a has a nonzero projection on each of them since the t_i are independent symbols. On their 3u-dimensional space T(a,.,.) has rank 2u by block additivity. W extended to this field is isotropic for the form by trilinearity, lives entirely in those blocks, and thus has dimension at most 3u-u=2u ≤ 2r. (Quotient by the radical; an isotropic space in a nondegenerate alternating space has dimension at most half.) Field extension preserves dimension, proving k ≥ r. Conversely fixing z, a_0 and one coordinate in each R_0 triple suffices, so k ≤ r+2. This proof applies to arbitrary linear selectors, including ones mixing different triples and other registers. The old two-phase evaluator loops over 4^k pairs of selector assignments.

At ell=48 the circuit has 99 data wires. The unsplit R59 count is 2^48 and the R47 count is at least 4^16. These are analytical counts of the earlier loops; the large loops were not run. The readout-conditioned gate solver actually executed one quadratic sum for each label.

## A limit for the new split

Take m a positive multiple of three, n=2m+1, q=a·b and R(a) the sum of m/3 disjoint triple products on all a. Use F_e=(z+e)q+R(a) and G=h(u·v), and again measure z with no output complement. The same indecomposability and restriction proofs apply; k ≥ m/3. The polar form of the new weight u·v has rank 2m, so d=2m before splitting.

The branch with F_j=R(a) has Fourier support v=0, hence C_j=1. Its conditional cubic radical consists exactly of all b directions; their first derivatives are identically zero. The nondegenerate quadratic frequency weight gives no further difference constraints. Thus the *algorithm* has d_j=m there despite the elementary support calculation. In the branch with q+R(a) the distribution is flat, C_j=2^(-m), and the b-translation equations give d_j=0. The probabilities are (1+2^(-m))/4 and its complement, both promised for m≥3. This establishes a limitation even after the readout-directed split. The simple analytic evaluation is evidence against interpreting the counts as a problem hardness result.

## Verification

The [solver](cancellation_geometry_v60.py) accepts recognized gate lists and explicit phases. The [checks](cancellation_geometry_v60_checks.py) compare it with exact statevectors on 168 random gate lists, both labels of the constructed examples up to 15 data wires, and two linearly scrambled 15-wire instances that preserve the physical output bit. They check cubic indecomposability against the Round 51 center algorithm on small instances and compute exact minimum selector counts on the smallest examples. The 15-wire correlation-removal controls yield 15/32 and 17/32, as predicted. The second family's six- and twelve-dimensional unsplit parameters correspond to 7- and 13-wire circuits, which were also checked against statevectors. The Round 59 regression script reproduced its saved output byte for byte after extracting the shared evaluator. See [raw results](cancellation_geometry_v60_results.jsonl). Reproduce with `OPENBLAS_NUM_THREADS=1 python cancellation_geometry_v60_checks.py`.

This is a project-level proof about specific algorithms for a restricted circuit model. It establishes no separation of complexity classes and no polynomial bound for all promised circuits.
