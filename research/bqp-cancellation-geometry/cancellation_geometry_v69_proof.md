# Certifying a promised output without reconstructing the full observable

The general input remains a Hadamard/Toffoli circuit with a designated output and a promise of p≤1/3 or p≥2/3. This work tests two proposed replacements for the exponentially wide tables in Round 68. One keeps a symbolic sign while moving the measurement backward. The other bounds the output probability from a single certified part of the state. Both algorithms are deterministic and polynomial-time where they return an answer. They are incomplete.

## Recovering the previous obstruction directly from the gates

The backward pass starts with the measured Z. Its working representation on basis strings is

    O|x⟩ = (−1)^P(x) |x+a⟩

with addition modulo two and a Boolean polynomial P of degree at most two. Compile into Hadamards and diagonal Z/CZ/CCZ gates using Version 5. Conjugating by a diagonal sign (−1)^F adds F(x+a)+F(x) to P. For each gate this derivative is quadratic or lower. Consecutive additions cancel coefficients exactly, without expansion into basis assignments or Pauli terms. At H on bit j, if P depends on j only linearly, exchange the X and Z bits at j, including their commutation sign. An incident quadratic term at this step makes the single-translation pass decline. At a prefix consisting only of Hadamards on a basis input, a shift outside the free bits gives zero expectation. Otherwise the expectation is an exact quadratic sign sum with the appropriate input sign. Round 16 evaluates this sum by elimination. All operations involve at most polynomially many monomials.

On Round 68's raw-width obstruction the output parity specifies the all-ones translation. The backward pass adds the derivatives of the actual gate phases; their sum is zero. It returned p=0 and p=1 on the two output settings at 6, 14 and 30 wires. At 30 wires chronological dense contraction had forecast a 31-bit bucket. No symmetry or phase formula from the construction is passed to the solver.

## A sufficient condition on any circuit cut

Let the state at a cut be ψ and the remaining unitary be V. Let Π describe a sector with known probability mass w. Suppose V maps the component Πψ wholly into the output-zero subspace. Then

    p = ||P₁ V (I−Π)ψ||² ≤ ||(I−Π)ψ||² = 1−w.

If that component instead forces output one, the same argument gives p≥w. There is no intermediate measurement in the circuit. No independence assumption or assumption about interference in the remaining component is required. If w>1/3, the promise excludes one label.

The code examines control values at cuts in the gate list. It first checks the suffix by propagating known computational-basis constants on the projected sector. An unknown control never supplies a definite target value, a known zero control leaves the target unchanged, and a Hadamard erases a known computational bit. If the output is forced, the backward symbolic pass evaluates the prefix probability of the chosen control value. This order avoids computing masses for sectors whose suffix proves nothing. A previous exact gate cancellation or causal-cone restriction is only an exact preprocessing step; cut numbers refer to the resulting gate list. There are at most two controls and two binary values per gate. The prefix probes, suffix scans and polynomial calculations give a polynomial runtime bound for the search. A failed search returns [0,1].

One verified run returned [0,9/16], forcing NO since a YES instance needs p≥2/3. Flipping the output gave [7/16,1], forcing YES. Both intervals contain 1/2. Independent statevector probabilities were 63/256 and 193/256; neither exact value was needed by the decision algorithm.

## Limits on two alternative universal strategies

Take independent uniform 2r-bit registers z₁,z₂, each split into two r-bit halves u,v. Compute q(z)=u·v modulo two into a workspace bit for each register using Toffolis. Compute q(z₁)q(z₂) into the output with one more Toffoli. The true acceptance probability is ((1−2^(−r))/2)², at most 1/4. An output flip gives the opposite promised label. This one adversarial construction tests the scope of general proof strategies.

**A sparse reconstruction of the backward observable can require exponentially many terms, even for a constant approximation error.** For the actual input |0⟩, the data part of O|0⟩ is the normalized Walsh spectrum of (−1)^[q(z₁)q(z₂)]. Workspace returns to zero in this expression because the reversible computation is undone after the Z sign. Write χᵢ=(−1)^q(zᵢ). The sign equals (1+χ₁+χ₂−χ₁χ₂)/2. The normalized Fourier coefficients of χᵢ have magnitude 2^(−r), by summing over one of the two r-bit halves. Hence each frequency with both register labels nonzero has magnitude 2^(−2r−1). There are (4^r−1)² such frequencies. A sum of K scaled signed permutations has at most K nonzero entries on this input column. For Euclidean error at most 1/3 it requires

    K ≥ (4^r−1)² − (4/9)·16^r.

This grows exponentially in the 4r data bits. The lower bound applies to approximating the column in Euclidean norm. It leaves open the possibility of representing that column implicitly or certifying its single relevant diagonal entry directly. Monomial matrices and their use in quantum simulation have an established literature. [Van den Nest](https://arxiv.org/abs/1108.0531)

**Polynomially many monochromatic affine patches at the uniform input cut also need not carry constant mass.** Each nontrivial combination of q₁ and q₂ has polar rank at least 2r. Restricting a bilinear form to a codimension-d space reduces rank by at most 2d, by deleting d rows and columns in an adapted basis. An affine shift can add a linear sign without changing polar rank. A quadratic of rank R has absolute sign bias at most 2^(−R/2): squaring the bias and averaging over shifts leaves contributions only from its radical, of relative size 2^(−R). Thus for d≤r−2 all three nontrivial parity moments of the two q bits on the patch have magnitude at most 1/4. Inverting the four-point Walsh transform gives each pair of values probability at least (1−3/4)/4. Both possible outputs occur there. Every monochromatic affine patch therefore has codimension at least r−1 and mass at most 2^(1−r). Even allowing overlaps, polynomially many such patches have vanishing total mass.

The location of the cut matters. The event q₁=0 has mass (1+2^(−r))/2, forces zero output, and is a *single physical wire value* after the circuit computes the inner product. The prefix certificate computes that mass and the suffix certificate proves the implication from the gates alone. The code certified both labels through r=32 (128 data bits plus three work/output bits). At r=1 it found an earlier, simpler half-mass certificate. These proofs distinguish three tasks: reconstructing a column, covering the input with fixed affine cases, and certifying a promised output from a later intermediate variable. Only the last is required on this example.

## Verification and outstanding question

All 192 additional general circuits matched statevector checks for probability-interval containment. The new pass returned 22 exact observable results and 11 one-sided sector results, and declined 159. On the archived 17-wire circuit this pass declines; its exact probability 16607/65536 remains available using Round 68's temporal contraction. A separate coherent interference control checked that the sector routine declines when fixing a control fails to force the final output. Small Fourier spectra, promised labels and both sides of the threshold were checked independently.

An unrestricted forced sector always exists: pull the winning output projector back through V. Its mass is the original probability one is trying to determine (or its complement), so naming that projector supplies no algorithm. What is missing is a uniform polynomial-time way to find a sector with both a cheaply certified mass and a cheaply certified output implication, or an alternative sign certificate whenever this fails. The negative results concern sparse column approximation and affine patches at one fixed cut. They do not establish hardness for other sign summaries or separate P and BQP.

[Solver](cancellation_geometry_v69.py) · [Checks](cancellation_geometry_v69_checks.py) · [Raw results](cancellation_geometry_v69_results.jsonl)

Run `OPENBLAS_NUM_THREADS=1 python cancellation_geometry_v69_checks.py` from this directory.
