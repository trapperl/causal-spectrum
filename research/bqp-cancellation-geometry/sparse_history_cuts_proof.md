# A gate-chosen time cut cannot always make sparse forward simulation meet signed backward cancellation

For zero input and one measured output, consider a specific decision rule. Evolve an exact sparse ket in the computational basis; at any reached time cut, try the gate-derived signed-history contraction of the remaining observable. The cut is chosen from the gates. Cut zero includes wholly backward evaluation and the final cut includes wholly forward evaluation. The search runs in polynomial time for polynomial caps, including unsuccessful cuts. **For every fixed polynomial cap there are promised YES and NO circuits on which every cut fails this rule.** The public portfolio can use other arguments. It decides the family below, while still abstaining on the archived 163-gate circuit at its actual default.

## The search and its total cost

Write A(x) for the real integer amplitude at a reached cut, up to its common normalization, and W for the suffix. The desired bias E is the expectation of W† Z W; p=(1−E)/2. In the previous [signed-history formula](input_diagonal_groups_proof.md) each history t ends in a word X^{x(t)} Z^{z(t)} with its signed coefficient. In the matrix element from basis string y to b this word contributes exactly when x(t)=b XOR y, with additional sign (−1)^{z(t)·y}. Thus a matrix element requires just changed affine endpoint equations and a changed affine sign in the existing quadratic calculation. W† Z W is real symmetric. Sum each diagonal element with weight A(y)², twice each upper-triangular element with weight A(b)A(y), and divide the total by the squared norm. The implementation aggregates identical displacements and linear sign forms first, absorbing constant signs. This includes interference between distinct populated strings.

Let L be the gate-description length, K the forward cap and B the backward cap. Physical wire names are compacted before mask arithmetic. A one-gate forward update from K entries produces at most 2K temporary entries, even at the first unsuccessful cut. Amplitude integers have O(L+1) bits. Store at most L+1 accepted kets. On overflow try all reached cuts in reverse order until one succeeds. At each cut there are at most K(K+1)/2 endpoint queries, each costing poly(L,B) by the signed-history theorem. The denominators of the history values at one cut divide the same power of two, with exponent at most L. Accumulating the weighted entries and normalizing therefore also uses polynomial bit length. Total bit work is bounded by (L+1)(K+1)² poly(L,B), including discovery, storage operations and all failed attempts. The code takes K=B. It leaves the result open if a nonzero grouped contribution cannot be evaluated at any cut. No oracle supplies either the cut or the endpoint groups.

This argument concerns physical-basis prefix states and the named suffix evaluator. The earlier [switching-frame theorem](switching_frames_proof.md) instead tests Clifford-frame prefix states against a different projector evaluator. Neither conditional runtime theorem supplies a universal decision guarantee.

## Family and exact answer

Use the [linked private banks](input_diagonal_groups_checks.py), changing only the order of the commuting initial H gates. Put the H gates on the m private wires d₁,…,dₘ first. Then prepare c and all pairs (aᵢ,bᵢ) in the plus state. Apply the phases dᵢaᵢbᵢ and the phases dᵢaⱼ for every i≠j. Apply H to each aᵢ and bᵢ; apply the phases caᵢbᵢ, then H to c. Use a fresh independent plus bit and c to control a Toffoli into a fresh measured zero. A final optional X flips the answer. All cubic and quadratic phases are native CCX and CX surrounded by H on their target. The circuit has O(m²) native gates and description length O(m² log(m+1)).

As in the earlier calculation the acceptance probability is

    pₘ = [1 − (3/4)^m]/4, or 1−pₘ after the flip.

Both satisfy the promise for every positive m. The new issue is whether *any time cut* avoids the earlier obstruction.

## Early cuts and late cuts

For the first r≤m gates the forward state is uniform on the 2^r assignments to the opened d wires. If K<2^m, all reachable cuts are of this form with r<m. Every later cut requires crossing a state with 2^m nonzero computational-basis amplitudes. This includes cuts where the state might subsequently shrink.

At an early cut the suffix commutes with Z on each opened d wire. Its off-diagonal elements between the populated strings are zero. We show that *every* populated diagonal element defeats the signed-history rule when B<2^(m+1). The signed-history coordinates and local tables can be read directly from the gates:

* The final fair control leaves a bit h, selecting identity or Z on c. At each later cubic phase the two free Z increments are uᵢ,vᵢ on aᵢ,bᵢ. Its integer table on (h,uᵢ,vᵢ) is 2 at 000, is (−1)^(uᵢvᵢ) on h=1, and is zero elsewhere. In particular its support spans three dimensions.
* After the middle H layer the earlier cubic phase has shift (0,uᵢ,vᵢ). The initial H on the still-closed pair wires forces both pair increments to zero. Let sᵢ be the earlier increment on dᵢ and ℓᵢ the XOR of uⱼ over j≠i. The intervening quadratic phases contribute ℓᵢ to the dᵢ Z mask and no extra sign. The earlier weight on (uᵢ,vᵢ,sᵢ) equals 1 if the pair is nonzero. At pair 00 it equals 2 for sᵢ=0 and 0 for sᵢ=1.
* On the m−r unopened private wires, the initial H in the suffix imposes sᵢ=ℓᵢ. On an opened wire there is no such H in the suffix. Its X mask is zero, its Z mask is sᵢ XOR ℓᵢ, and sᵢ remains free. For a populated basis label y the only change is the linear sign with exponent ∑_{opened i} yᵢ(sᵢ+ℓᵢ). Distinct labels give distinct sign forms because the opened sᵢ are private free bits. Their positive diagonal weights do not disappear in the implementation's grouping.

For m≥2 all these local tables have full affine support hull in their three local arguments. Each has a unique maximum magnitude, so no nonzero translation can preserve its residual magnitudes. The local constraints above therefore stabilize. The residual table forms span h, every uᵢ,vᵢ, and every free sᵢ. Their common translation kernel is zero, independently of the linear sign supplied by y. They form one component through h and the overlapping uᵢ,vᵢ. Its parity rank is 2m+1+r. In the implementation's highest-pivot chart the guard and later-bank increments precede earlier-bank increments. Thus the unopened sᵢ are eliminated in favor of ℓᵢ; an opened sᵢ remains a physical free coordinate. Any one unopened site gives a raw factor involving the m+1 distinct coordinates uᵢ,vᵢ and all uⱼ for j≠i. The rank-enumeration route and the raw-bag route both exceed B if B<2^(m+1). A final output flip changes only the overall sign.

Consequently the rule fails at *all* cuts whenever K<2^m and B<2^(m+1). Every fixed polynomial in the description length eventually satisfies both inequalities. This also explains why replacing each unfinished entry independently by its physical range gives no promise certificate here: all diagonal entries are unfinished, their normalized weights sum to one, and the populated off-diagonal entries vanish. The resulting bias interval is [−1,1]. Merging all opened diagonal labels by exact Fourier orthogonality simply reimposes sᵢ=ℓᵢ at those sites, recovering the cut-zero obstruction for the same contractor.

## What additional information solves this family

The portfolio already decides it by bounding acceptance by 1/2 from the independent fair control, with the complementary bound after the flip. There is also an exact local cancellation even if the links dᵢaⱼ are chosen from an arbitrary incidence matrix. At cut zero, ℓᵢ is then the XOR over the actual neighbors. Hold the u bits fixed. In sector h=1 any site with uᵢ=1 has earlier weight 1 for either vᵢ. Flipping vᵢ changes only the later sign at that site and cancels the entire contribution. With all u zero, all ℓ vanish and summing each vᵢ gives 2+1=3. The h=1 bias is therefore (3/4)^m; the h=0 sector gives identity, establishing the stated pₘ. This calculation explains how the gates can contain a cheap conditional cancellation across the cut's tables even when searching more time cuts cannot expose it.

## Checks on the actual entry point

The current public dispatcher calls the new search after the preceding certificates abstain. The previous 94-gate benchmark now yields 21/64 by forward simulation at its default budget, and the output flip yields 43/64. A separate promised example with cap eight exceeds both the purely forward and purely backward budgets. The new search returns 1/4 at cut eight, agreeing with the independent statevector. On the probability-preserving 163-gate linked benchmark the updated public dispatcher still returns [0,1]; the 200/201-gate collective swaps also remain unresolved at default. These finite examples refute universal decision by this version at its defaults. The all-polynomial-cap family theorem above applies specifically to the cut rule.

[Implementation](sparse_history_cuts.py) · [Gate generators and regression checks](sparse_history_cuts_checks.py) · [Archived probabilities](combined_lift_proof.md)

Run `OPENBLAS_NUM_THREADS=1 python sparse_history_cuts_checks.py` and `OPENBLAS_NUM_THREADS=1 python affine_trace_groups_checks.py --portfolio` from this directory.
