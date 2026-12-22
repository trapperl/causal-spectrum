# Arbitrarily placed pairs with bounded fan-out per zero guard

## Published problems checked

Bravyi, Gosset, Grier and Schaeffer explicitly pose additive-error graph-based Forrelation on general graphs as an open question. Their quantity is an overlap of graph-factorized phases with local single-qubit operators. Our input below fixes a path-product first phase and uses its squared Fourier law. Arbitrary placement of readout edges does not give a reduction from their general input model. A second nearby question, the Bremner–Montanaro–Shepherd cubic gap conjecture, concerns multiplicative approximation on an ensemble of random degree-three polynomials. A worst-case additive estimate for this circuit family supplies neither that input distribution nor that accuracy. We did not identify a published open problem settled by the current project. This is a comparison with specific questions in the literature, not a priority claim. [Classical Algorithms for Forrelation, Sections 1 and 6](https://arxiv.org/pdf/2102.06963) · [Average-Case Complexity Versus Approximate Simulation of Commuting Quantum Computations, Conjecture 3](https://arxiv.org/pdf/1504.07999)

## The project question and result

Keep the [previous path phase](zero_guard_chain_proof.md)
(f(a,x)=sum_{p=0}^{m-1}x_p a_pa_{p+1}).
Write U for vertex frequencies and V for private link frequencies. Take any fixed positive integer D. Each guard p may control a set Eₚ of at most D unordered pairs of arbitrary vertices. Loops, shared endpoints and a pair controlled by multiple guards are allowed. Repetitions within the same guard cancel modulo two. Define

    J(U,V) = Σₚ (1+Vₚ) Σ_{ij∈Eₚ} Uᵢ Uⱼ,       M = E[(−1)^J],       P = (1−M)/2.

As before, the two-phase layout realizes P with F=bd+f, measured shift e_b and derivative R=D_freq+J. D_freq denotes the frequency of d and is distinct from the fan-out bound D. Constants and final complements are allowed. The parser uses the original degree and clean-oracle restrictions.

**Theorem.** For each fixed D, there is a deterministic classical algorithm, polynomial in the gate input length L and 1/ε, that estimates P within additive ε for every placement of these pairs. In particular it decides the standard 1/3 versus 2/3 promise in polynomial time. Neither endpoint need touch its guard. Vertex degrees, crossing count and pair distances are unrestricted. The exponent can depend on D. The small-cover route uses additive approximation in general; the exact-on-promised property of the previous, more restrictive model is not asserted here.

The gate algorithm checks the isolated selector pair and path of overlapping cubic triples. It tries the path orientations and endpoint ambiguities as in the previous theorem. For each candidate coordinate chart it reads the monomials containing each private frequency and reconstructs the complete J, including cancellation of unguarded quadratic terms. It verifies the cap before accepting. No matching, hub set or arrangement of wires is supplied. [Gate solver](multiple_zero_guards.py)

## What was already possible with randomness

For this *particular first phase* there is an efficient randomized baseline for every efficiently evaluable readout, even with unlimited fan-out. Draw a uniformly and set v=g(a). Write Sᵥ={a:g(a)=v} and N=m+1. The exact conditional probability of a Fourier prefix u of length j is

    [1/(2^j |Sᵥ|)] Σ_{a,b∈Sᵥ : a_tail=b_tail} (−1)^[u·(a_prefix+b_prefix)].

Summing the unobserved Walsh characters gives this identity. A four-state path transfer on (aᵢ,bᵢ) computes the numerator using the two local product constraints on each edge, imposing equality on the unobserved suffix. A two-state count gives |Sᵥ|. All integers have O(m) bits. Ratios of successive prefix masses permit exact sequential sampling in expected polynomial time (or one can truncate the random-bit routine at a polynomial budget with arbitrarily small failure probability). Averaging independent samples estimates any bounded readout. This is also consistent with established simulation of low-bond-dimension tensors. The extra guarantee proved here is *deterministic* decision for bounded D. [Shi, Duan and Vidal](https://arxiv.org/abs/quant-ph/0511070)

## Small matching: a degree-seven uniform sign mean

Construct a greedy maximal matching of k non-loop readout edges, ignoring guard labels for this step. Its endpoints are a vertex cover C of size c≤2k. Remove redundant cover vertices if desired. For fixed U_C=z, the readout is affine in the other U coordinates. Write it as K(z,v)+U·H(z,v), with H zero on C. Each coefficient outside C is a sum of terms (1+vₚ)zⱼ or 1+vₚ, including loops. K is the sum of terms whose endpoints are fixed.

Put gₚ(a)=aₚaₚ₊₁. The path Fourier identity for any such affine sign says to take uniform a, put v=g(a), flip the input by its frequency coefficient vector, and retain the term only if the flipped input has the same products. This follows by expanding both amplitudes and summing the U characters. Expand the indicator U_C=z into characters λ supported on C, retaining its normalization 2^(−c). The exact result is

    M = Σ_{λ⊆C} E_{a,z} [(−1)^(λ·z+K(z,g(a))) 1{g(a)=g(b)}],
    b = a + λ + H(z,g(a)).

The variables a and z are independent uniform bits in this average. Replacing the indicator by the sign mean over fresh uniform t of t·(g(a)+g(b)) is exact. The resulting Boolean sign polynomial has degree at most seven: v has degree two, H after substitution has degree at most three, b has degree at most three, and t·g(b) at most seven. K after substitution has degree at most four. The bound is independent of the physical distance between a guard and either endpoint. Evaluation at one point is polynomial from the listed pairs.

For target sign error δ, use [Viola's fixed-degree generator, Theorem 2](https://www.cs.columbia.edu/~viola/papers/d.pdf) with sign error δ/2^c per λ. Enumerating seeds is deterministic and costs poly(L,2^c/δ) at this fixed degree. The sum of the errors is at most δ. The executable uses the [existing explicit small-bias construction](pinned_quadratic.py) and takes the cheaper exact uniform sum when available. If only r≤c+ceil(log₂(m+1)) distinct U coordinates occur, fixing all of them can be cheaper still. Each fixed frequency assignment and character then leaves a two-state signed path count because b=a+λ and K is a sum of local functions of gₚ(a). At most 4^r path counts suffice for an exact answer.

## Large matching: independently switch selected quadratic coefficients

The old induced-matching argument relied on one endpoint being the source. Here the guard sources can realize a complete bipartite graph on a small set of readout vertices. Its maximum induced matching has size one even as its ordinary matching grows. We allow arbitrary fixed interactions between the selected pairs and randomize their diagonal coefficients instead.

1. For each edge of the matching choose one guard controlling it, retaining only interior sources 3≤p≤m−2. At most 4D edges are lost because there are at most four boundary sources. Keep one representative pair per chosen guard. At least (k−4D)/D remain when k>4D.
2. A guard p can also switch other pairs in Eₚ. Draw a conflict to each other representative whose endpoint appears in one of these other non-loop pairs. Each representative emits at most 2(D−1) conflicts, so in every induced conflict subgraph the average undirected degree is at most 4(D−1). Greedily take a minimum-degree representative and discard it and its neighbors. At least a fraction 1/(4D−3) survive. Now the other pairs controlled by a surviving guard cannot affect the cross matrix on surviving endpoints. Interactions controlled by different, unselected guards can still be arbitrarily dense.
3. Around each surviving source p reserve sites p−3 through p+2. Prescribe their values as (1,1,0,s,1,1), with the switch s left uniform. For either endpoint of the representative pair outside this window, prescribe that vertex and one of its path neighbors to be one, choosing its predecessor or, at vertex zero, its successor. Any overlap with the window is at a boundary one. The support contains at most ten sites, of which at most nine are prescribed. Every site occurs in at most nine candidate supports: six from distinct source windows and at most three from the distinct endpoints and their chosen neighbors. Greedily retaining disjoint supports costs at most a factor of 90.

Thus the number h of independently reserved regions satisfies h≥(k−4D)/[90D(4D−3)] when k>4D. In region e the prescribed nonswitch pattern succeeds with probability θₑ≥1/512. These success events are independent.

**What the physical switch does.** Draw a uniformly, set v=g(a), and then draw U from its law conditional only on v. Conditional on v the pre-Walsh vertex state is the normalized uniform superposition of the full product fiber. All coordinates fixed on that fiber yield independent fair Fourier bits independent of the rest. In a successful window the adjacent 11 products pin the first two and last two sites. The zero product preceding p−1 then pins p−1 to zero. Since p+1 is pinned to one, the measured vₚ pins p to s for *either* switch value. Exterior endpoints are pinned by their chosen 11 pairs. Changing s flips only vₚ; the other product touching s remains zero. This holds before observing U. In particular, marginalizing over s is legitimate even though the distribution of the other frequencies can change with s.

Condition on the success pattern, the successful nonswitch inputs and all remaining input bits except the successful switch bits. For the t successful pairs keep one endpoint as a row vertex and one as a column vertex. The cross-coefficient matrix between these two sets has the form A+diag(s) for some fixed binary t×t matrix A. Constants from the zero guards are absorbed in A. Each successful switch toggles exactly its designated entry in this matrix. After fixing the other U values, the quadratic sign on the 2t fair frequencies has absolute mean at most 2^(−rank(A+diag(s))/2). Indeed, the full alternating polar matrix contains this cross submatrix. A uniform quadratic sign mean has magnitude zero or 2^(−rank(polar)/2), as follows by squaring it and averaging over translations. The bound is uniform in the linear terms and in the conditioned outside frequencies. It therefore survives their possibly switch-dependent law.

**Random-diagonal lemma.** For every binary t×t matrix A and independent fair s,

    E_s 2^(−rank(A+diag(s))) ≤ (3/4)^t.

For a vector x of weight j, the kernel equation fixes j of the fair diagonal bits, so its probability is at most 2^(−j). Sum over x to bound the expected kernel size by (3/2)^t and divide by 2^t. Cauchy–Schwarz gives E_s 2^(−rank/2) ≤ (√3/2)^t ≤ (7/8)^t. Averaging over the independent successes finally gives

    |M| ≤ ∏ₑ (1−θₑ/8) ≤ (1−1/4096)^h.

The independent switches are used in a counting identity. The implemented bound uses deterministic graph operations and rational arithmetic.

## Complexity and a limitation on increasing D

If the product bound is ≤δ, return the corresponding interval around P=1/2. Otherwise h=O(log(1/δ)) and hence k=O_D(1+log(1/δ)). The small-cover calculation now takes time polynomial in L and 1/δ, including discovery and its 2^c choices. Precision parameters and integer bit costs obey the same bound. A default δ=1/8 suffices for the decision promise. The proof has large constants and does not guarantee competitive runtimes on intermediate matchings.

A concrete obstruction shows why the large-matching conclusion does not automatically extend to unbounded fan-out. Give two adjacent guards the *same* matching of k remote pairs, where k can grow. The net coefficient on every pair is Vₚ+Vₚ₊₁=aₚ₊₁(aₚ+aₚ₊₂). It is one with probability 1/4 under the private-frequency law. The whole readout is zero otherwise. Thus P≤1/4 at every size despite a matching of size k. This is a counterexample to that cancellation criterion, not to polynomial-time simulation. A possible refinement is to condition on a few high-fan-out guards and control the fixed quadratic forms left in each case.

## Verification

Run `python multiple_zero_guards_checks.py` from this directory. Seventy-two small cases matched direct full conditional-fiber Walsh distributions, including many-to-one control, loops, and collisions. Twelve relabelled gate/statevector comparisons checked selector and output complements. The rank lemma was checked for all 530 binary square matrices of orders one through three, including dense off-diagonal matrices. Four small physical switch configurations were exhaustively checked for isolation of the changed private bit and pinning across the entire measured fiber.

On a 128-link gate circuit every guard controlled two endpoint pairs and the exact endpoint transfer gave 7/128. A separate three-parity marginal calculation verified this value; the example documents the gate route, not additional coverage over that older marginal method. A 7,041-link pattern with cross-coupled pairs produced 703 switches and a probability interval inside [0.46808,0.53192], certifying a gap input. That last run used the decoded terms. Full degree-seven seed enumeration was not benchmarked. [Checks](multiple_zero_guards_checks.py)
