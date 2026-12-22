# Deciding from the disagreements of two Fourier branches

## What was already known for the example

The [previous note](quartic_readout_decision.md) used first phase F=ab+Σuᵢvᵢhᵢ, second phase G=ab(1+Σuᵢvᵢ), and measured shift along b. Its sum of absolute path-group weights grows as (9/2)^m. That growth concerns one estimate. The same circuit admits a much shorter exact solution using earlier results.

Split the input on b=j using [Round 60](cancellation_geometry_v60_proof.md). The first branch phase becomes ja+Σuᵢvᵢhᵢ. Summing the Fourier amplitude over a enforces A=j, also recoverable by [Round 61](cancellation_geometry_v61_proof.md). The measured derivative is A(1+ΣUᵢVᵢ). Thus branch zero has mean sign 1 and branch one has mean sign minus the bias of ΣUᵢVᵢ. Capitals here denote frequency coordinates.

| Round | Application to this reduced problem |
|---|---|
| [63](cancellation_geometry_v63_proof.md) | Its affine-projection condition fails on the second branch: the mixed derivative on the measured Uᵢ,Vᵢ directions of the input phase is hᵢ. The joint gradient projection theorem alone cannot be used there. |
| [64](cancellation_geometry_v64_proof.md) | At fixed hᵢ, the input phase on the measured pair is zero or uᵢvᵢ. The projected pair is respectively 00 or uniform. Hence Pr(UᵢVᵢ=1)=1/8 and each independent block contributes signed bias 3/4. The natural interaction graph is a matching. The quadratic-coset criterion is invariant, while the fast bipartite test in a particular basis need not be. |
| [65](cancellation_geometry_v65_proof.md) | The doubled sum for one uvh block with weight UV reduces to exactly the five-variable signed polynomial in the earlier all-size block proof. Summing the unused frequency conjugate to h sets h=h′. Summing U,V gives the cross term (u+u′)(v+v′). The residual is h(uv+u′v′)+(u+u′)(v+v′). Its multiplier after normalization is 1/16. Round 65's radical and center argument recovers these independent residual blocks after compatible invertible linear changes. |
| [66](cancellation_geometry_v66_proof.md) | Its conditional weights (3/4,0) explain cancellation if additional signs couple the designated single boundary bit per reduced block. The uncoupled original needs only the product from Round 65. |

Consequently the earlier mathematics gives the exact original p=[1−(3/4)^m]/4, even when the block coordinates are hidden by an invertible linear map and the corresponding dual map. The archived gate entry points for 63–66 checked degree at most three on G *before* doing this simplification. They decline the literal quartic gate construction. Invoking the older mathematics after the readout split and Fourier-support reduction is a different claim from saying those gate drivers accepted it.

## A weaker sufficient condition

Keep the verified two-phase layout, cubic first phase, quartic second phase, and bounded-degree gate extraction from the [quartic readout theorem](quartic_readout_proof.md). Let N be the number of free input coordinates after the Round 60 split. Let f₀,f₁ be the two cubic branch phases, μⱼ their squared normalized Walsh amplitudes, and H the common Boolean readout on the frequency representatives. H has degree at most three. All binary polynomials below use squarefree algebraic normal form.

The algorithm searches for t,ℓ,c such that

    f₁(z) = f₀(z+t) + ℓ·z + c.

It tests a disagreement condition on the alignment it finds. Blocks, a coordinate map, witnesses and probabilities are not inputs. Let B₊ be the indicator of H(w)=1, H(w+ℓ)=0, and B₋ the indicator of the reverse event. Let m₊,m₋ be the μ₀ masses of the smallest affine sets containing their respective true sets. An empty true set has mass zero by convention.

**Theorem.** Alignment and both masses for the selected alignment can be computed deterministically in polynomial time. The uncompensated acceptance probability obeys

    (1−m₋)/2 ≤ p ≤ (1+m₊)/2.

In particular m₊<1/3 certifies NO and m₋<1/3 certifies YES on promised inputs. A final output complement reverses the interval. If both thresholds are met the circuit lies in the promise gap. A failed alignment or wide interval is an abstention. When several shifts exist the implementation tests the one returned by elimination; completeness over all possible shifts is not asserted.

**1. Discover the alignment.** The difference f₁+f₀ must equal Dₜf₀ up to affine terms. Reject an uncancelled cubic. Match the quadratic coefficients: each cubic monomial ijk in f₀ contributes tₖ to the ij coefficient, tⱼ to ik and tᵢ to jk. Thus the unknown t satisfies one binary linear system. Choose a solution, compute the full derivative, and read ℓ and c from the remaining affine polynomial. Shifting the input multiplies Walsh amplitudes by signs and multiplying by a linear sign translates their frequencies. Squaring therefore gives μ₁(w)=μ₀(w+ℓ).

**2. Cancel before bounding.** Round 60 gives p=[Pr₀(H=1)+Pr₁(H=0)]/2. Substituting the recovered shift gives the exact identity

    p = 1/2 + [μ₀(B₊) − μ₀(B₋)]/2.

Agreement at w contributes zero to this signed difference even when the common value varies with w. Dropping the term with the opposite sign and then bounding by its respective hull proves the interval. In particular the proof need not approximate either branch mean.

**3. Discover and weigh the hulls.** Set Δ=DℓH. As Boolean functions B₊=HΔ and B₋=(1+H)Δ; both have degree at most five. For either nonzero indicator B, an affine equation v·w=c holds at every true point exactly when (v·w+c)B(w) is the zero Boolean polynomial. Match its multilinear coefficients. The resulting homogeneous linear system in (v,c) returns *every* affine equation on those points, hence the exact affine hull. This uses a polynomial number of degree-at-most-six coefficients and no enumeration of w.

A nonzero polynomial of degree d is true on at least a 2^(−d) fraction of the cube. Fix all variables outside a highest-degree monomial: that monomial's coefficient stays one, so at least one assignment to its variables gives one. Its affine hull consequently has codimension at most d. The hull indicator for r independent equations is the average of 2^r signed parity characters. For each mask v the corresponding moment under μ₀ is the uniform mean of (−1) raised to Dᵥf₀. This follows by expanding the squared Walsh amplitude and summing over w, which forces the two input labels to differ by v. Since f₀ is cubic, one exact quadratic Gauss sum gives each moment. At most 32 are required per nonempty hull. All coefficient work is polynomial in explicit width and gate length; all integer counts have O(N) bits. [Walsh autocorrelation background](https://arxiv.org/abs/1808.04448)

**Relation to earlier tools.** Round 61 already computed such moments and affine constraints on *occupied frequencies*. Rounds 24–26 used polynomial vanishing relations. The hull here is in a different place: it contains the points at which the two *aligned answers disagree in a specified direction*. The result weakens the independent-block and exactly pinned-frequency assumptions used for the original family. It does not subsume every circuit accepted by Rounds 63–66.

## Original, coupled and hidden coordinates

For the original example, the aligned shift flips A. Positive disagreement can occur only at A=1, which has zero μ₀ mass. The resulting interval [0,1/2] decides every promised original and its complement without recovering the product formula.

More generally, consider a branch f₀=a x y+R(x,y,z) with any cubic-or-lower R. Its A-frequency has Pr₀(A=1)=1/4, because Dₐf₀=xy has signed bias 1/2. Let f₁=f₀(·+t)+a for a translation t. These branches have a cubic gate realization with first phase f₀+b(Dₜf₀+a). Choose a readout

    H = A(1+Q) + QL

where Q is a quadratic and L is affine in frequency coordinates other than A. The second phase can be bH. Under the alignment ℓ=e_A, answers on Q=1 agree regardless of L. On Q=0 positive disagreement requires A=1. Thus m₊≤1/4 and p≤5/8. This certifies NO under the promise and YES after complementing. The bound does not require R or Q to factor. It applies to the discovered alignment; uniqueness of ℓ suffices to remove any choice dependence.

**A promised family with an indecomposable cubic.** Take f₀=x(ay+Σuᵢvᵢ), m≥1, choose t along u₁, Q=ΣUᵢVᵢ and L=X. The linear label alignment is uniquely determined. To see this, on the 2(m+1) satellite variables (a,y,uᵢ,vᵢ) the polar form ω of the parenthesized quadratic is nondegenerate. The third derivative of f₀ is dx wedged with ω. A direction with x component one induces a contraction whose restriction to the satellites has full rank 2(m+1). A nonzero satellite direction contracts to dx wedged with a nonzero satellite covector. The cubic tensor therefore has zero radical, so the translation equations determine t uniquely. It also cannot split into two nonempty independent cubic blocks in any linear coordinates. In any such split one block contains a vector whose x component is one; its contraction would be supported there and have that vector in its kernel. Rank 2(m+1) requires that block to have at least 2(m+1)+1 dimensions, the entire space. This obstruction concerns the branch cubic, not every possible simulation representation.

For a separate exact answer, marginalize over frequency X. Orthogonality makes the satellite distribution an equal mixture of the conditional Fourier laws at input x=0 and x=1. The former is a point mass at zero, and the latter is uniform by nondegeneracy of the paired quadratic. On Q=1 the aligned answers agree. On Q=0 their signed difference is 2A−1. In the point mass it is −1, and in the uniform component A is fair and independent of Q. Hence p=1/4 at every size, or 3/4 with the final flip. The gate certificate itself only needs the interval [1/8,5/8] before the flip.

Invertible linear rewrites of the input with the matching inverse-transpose frequency rewrite preserve these conclusions. Conditioning on the new measured parity gives affine parametrizations of the same two input slices with a common linear part. A different choice of slice origins is absorbed by t; it only changes Walsh signs. The readout factors through frequencies modulo the measured shift, so changing its linear representative preserves H on the quotient. A unique label shift is carried to its transformed label shift. Hulls, codimensions and their probability masses transform with it. For the original example the residual cubic radical consists of the unused a direction, whose derivative is constant: t need not be unique, but ℓ is. These statements concern compatible linear rewrites of the verified layout.

## Verification and limits

A separate seven-wire control has f₀=axy+uvh, t=eᵤ, Q=UV+H_f and L=X, where H_f denotes the frequency of the physical h wire. Both branch spectra have full support. Both outputs occur on either half of *every* single-parity partition of the branch readout. Indeed the truth function selects A or X according to Q, is balanced over the full cube, and is nonlinear. Nevertheless the aligned disagreement bound is [1/8,5/8]; the exact p is 5/16. In this control Q=1 has probability 1/4 (four nonzero labels of a triple, each of mass 1/16) independently of A. The disagreement formula gives the same answer.

The verification ran 36 gate-list comparisons against an independent exact simulator, including natural and seeded invertibly mixed coordinates and both output flips. A further 48 small checks compared the hull-mass calculation against enumerating the true points and all parity equations. Additional checks replayed the reduced Round 65 sums, observed the old raw quartic gate refusal and exercised missing alignments. The complexity guarantee comes from the proof; the checks validate the implementation.

Outside this condition, spectra may fail to align or nonlinear disagreement sets may have large affine hulls. This route then supplies limited information. A sharper outer bound would need to control the mass of the nonlinear set itself or propose a different pairing.

[Gate solver](aligned_branch_decision.py) · [Verification script](aligned_branch_checks.py) · [Recorded output](aligned_branch_checks.log). Run `python aligned_branch_checks.py` from this directory.
