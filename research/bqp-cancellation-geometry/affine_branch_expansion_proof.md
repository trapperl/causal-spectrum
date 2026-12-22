# Splitting a gate history without amplifying error

**Theorem.** Start with distinct fresh Hadamards generating independent fair seeds, followed by reversible X, CX and CCX gates and a measured output. Let L be the input description length. There is a deterministic algorithm that reads the gates and builds the graph below in polynomial time. If the graph has minimum vertex cover of size τ, the algorithm encloses the acceptance probability in an interval of width at most 1/D in time at most 4^τ poly(L,D), for any integer D≥2. In particular D=4 decides every promised input in any family with τ=O(log L). A stronger version allows the **largest cover within one independent component** to replace the cover of the whole circuit. Components may contribute to the same output guard. No cover, independence partition or conditioning is supplied to the algorithm. The implementation has an explicit branch budget so a call can also return unresolved before enumeration.

## Construct the graph

Use the [quadratic compiler](joint_pattern.py). It peels a final fresh-target conjunction and optional complement, then names nonlinear controls when needed. With N original fair bits, it returns quadratic guards and h equations of the form z_i = Q_i(x,z_1,…,z_{i−1}). For each original seed there is one consistent assignment to all h names. Counting on independent seeds and guessed names would give the consistency event probability 2^−h and multiply its absolute estimation error by 2^h.

First merge affine dependencies between names. Process their defining equations in gate order, substituting previously found affine expressions into the next right-hand side. Work in the Boolean polynomial ring, so repeated factors satisfy x²=x. Split off the quadratic part and eliminate against stored rows by largest quadratic monomial. Each row identifies a sum of quadratic terms with an affine expression on the consistent history. If the quadratic part vanishes, substitute the remaining affine expression for this name. Otherwise retain a new coordinate, with its reduced triangular defining equation, and store the new row. Use the resulting substitutions on the guards. Induction gives a bijection between consistent histories before and after this step for each seed, preserving all guard values. Quadratic polynomials have at most quadratically many monomials and every substitution is affine, so the entire elimination takes polynomial time.

Take one vertex per remaining coordinate and one edge for every quadratic monomial in a retained *definition*. The guards can still be arbitrary quadratics. Scan edges in increasing monomial-mask order, taking an edge if neither endpoint has yet been chosen. The b chosen endpoints cover every edge. Each edge of the resulting matching requires a distinct vertex of any cover, so b≤2τ.

## Price the branches

Pin the chosen endpoints in each of their 2^b configurations. Every definition now has degree at most one. Solve these equations together with the pins by binary Gaussian elimination. Discard inconsistent branches. If the solution is an affine space of dimension d, it contains exactly 2^d consistent histories, hence its physical probability is 2^(d−N). This reasoning remains valid when a pin is an intermediate name with a biased distribution. Different branches are disjoint and their weights sum to one.

Parameterize each solution by d independent fair bits. Every guard remains quadratic after this affine substitution. Use [translation reduction and the parity-moment interval](joint_pattern_proof.md) on the guards in these coordinates. Each selected parity is still quadratic and its mean is computed exactly by the quadratic Gauss routine. With r guards, the number of parity evaluations is O(min(2^r,(1+rD)²)). Translation reduction can also give exact factors or prove a branch impossible. This yields conditional bounds [l_j,u_j] of width at most 1/D. If w_j is the physical branch weight, the global interval has width

$$
\sum_j w_j(u_j-l_j)\ \le\ (1/D)\sum_j w_j=1/D.
$$

An optional output flip maps [l,u] to [1−u,1−l]. Each branch uses polynomial bit complexity. Exact rational accumulation has bit length bounded by the sum of the bit lengths of its terms. More specifically, local endpoints have power-of-two denominators times at most one factor from the polynomial-size range of small-bias field sizes and guard widths in the existing interval formula. Thus a common denominator across all leaves has polynomial bit length in L,D (use the product of the distinct possible odd factors and the maximum dyadic exponent). This gives the stated single enumeration factor, including recombination. The default budget is max(64, 2·gate_count+1). For the full parameterized bound, supply a budget of at least 2^b, or use a polynomial budget of suitable fixed degree on a class with known logarithmic cover bound. A budget miss yields [0,1].

## Sum independent components before recombination

A single guard can depend on many components. After merging names, join coordinates in the support of each defining equation and join the variables in each individual guard monomial. Compute the connected components. A guard may be an XOR of terms from many components, plus a constant. Every retained name belongs to the same component as all its dependencies, so different components use disjoint original fair seeds. Components with no guard terms integrate to mass one.

For a parity mask s on the guards, split its Boolean phase into its constant and its contributions from each component. Its exact sign mean is the constant sign times the product of the component sign means, by independence. Within component j, compute this local mean by summing its affine branches with physical weights. On each such branch the parity phase is quadratic and a single exact Gauss sum suffices. This puts an exact weighted sum *inside* each factor of the product. The number of configurations priced per parity is at most the sum of the local branch counts. Apply the parity-moment interval to these exact global means once; there is no accumulation of approximation error across components.

More formally, let τ_j be the minimum vertex cover of the quadratic definition edges in active component j. The restriction of the global greedy matching to each component is maximal there, so it chooses at most 2τ_j endpoints. The time is at most poly(L,D) times (1 + Σ_j 4^τ_j). If max_j τ_j=O(log L), a polynomial budget of appropriate degree suffices for deterministic promised decision even if the global cover is linear. The solver uses the whole-history calculation, which can take advantage of translation reduction, when its branch count fits the budget and is no larger than the combined local branch counts (or there are no branches to split). Otherwise it uses the component formula if each component fits the budget.

## Exact result for the nonlinear selectors

Use the [earlier circuit](weighted_conditioning_proof.md) with r≥2 guards. Its selectors are A=1+s₁s₂ and B=1+t₁t₂ from four independent fair bits. Guard i is 1+AB+A u_i+B v_i+(A x_i)w_i with private fair bits u_i,v_i,x_i,w_i. The compiler emits six definitions per guard. The merger keeps exactly r+2 names, one each for A,B and one for each A x_i. The remaining quadratic edges are two disjoint selector edges and a star from the name A to the r private x_i. The greedy matching therefore always chooses three edges, giving six pinned bits, 64 configurations and 32 nonempty affine spaces. Pinning four selector bits already determines the pinned value of A.

If A=B=0 all guards are one. Otherwise each guard has its own free u_i or v_i with coefficient one. These directions independently toggle every guard, so translation reduction computes the exact conditional probability 2^−r. The extra pinned x_i does not change that conclusion. The first event has probability 1/16, giving the exact unflipped answer on every size,

$$
p_r=\frac1{16}+\frac{15}{16\cdot 2^r}.
$$

The earlier [pairing certificate](pairing_evidence_proof.md) already decided this family using a rejection bound. Here the full probability is recovered by a bounded number of branches even as the number of named nonlinear updates grows.

### Arbitrarily many nonlinear blocks

Take k independent copies of the r-guard selector block and read the conjunction of all kr guards. This is a gate family of size Θ(kr). The exact acceptance probability is p_r^k by independence. The compiler and elimination act on disjoint variables in different copies. The global construction pins 6k bits; the component construction tests only 64 configurations in each of k components per parity. All guards share a connected set of selector dependencies *within* their block. Using the earlier component parity formula on the unmerged circuit would enumerate 2^(6r) assignments to names per block and parity; even after merging there are r+2 names per block. The combined algorithm handles arbitrary k,r≥2 in polynomial time with the default budget, including the complemented YES version. Its interval for large kr need only decide the promise; the exact expression above is an independent check.

## A limit that survives changing affine coordinates

Consider h independent named products z_i=a_i b_i on fair bit pairs. On any affine space contained in the consistent history, the projection to each (a_i,b_i) has dimension at most one. Otherwise there are two directions projecting to (1,0) and (0,1). On the parallelogram they generate, the four z_i values have odd parity by the product rule, while any affine coordinate has even parity on a parallelogram. Hence at most two distinct pairs occur per block. The projection to all original seed pairs is injective on the history and the entire chart contains at most 2^h of the 4^h seeds. Any cover of the full history by affine spaces requires at least 2^h charts, even with overlap and arbitrary affine changes of coordinates. Covering just a fixed positive fraction has the same exponential order. Additional unconstrained fair coordinates multiply both counts equally.

The [existing block circuits](suffix_relevance_checks.py) realize this obstruction with h=2m names, one further fair bit for each product, and two parity accumulators with a complemented AND readout. For m≥1 their acceptance probability is 1−((1−(3/4)^m)/2)²≥3/4. The graph from the gates has h disjoint edges. The existing [independent-component moment method](factored_moment_proof.md) can price these blocks separately. The lower bound rules out universal explicit enumeration of affine pieces of the full history; it leaves room to sum entire collections of pieces implicitly or to track only information the output uses.

The positive weighting theorem assumes a distribution on original fair seeds. General quantum interference does not supply that distribution on consistent gate paths. Extending the argument to arbitrary quantum circuits would require a further theorem.

[Solver](affine_branch_expansion.py) · [Reproducible checks](affine_branch_expansion_checks.py). Run `python affine_branch_expansion_checks.py` from this directory.
