# Finding the four states from the gates

The [previous separator solver](shared_value_messages_proof.md) left a 106-gate circuit unresolved. The updated [gate entry](shared_value_messages.py) recovers its exact acceptance probability, 284193/2097152, and handles every size of the dense family. Four is the maximum number of residual functions for its dense parity in any order of the product bits. These states are discovered by equality of polynomials. The solver receives neither the clique labels nor a modulus.

## Read independent sources and their actual weights

Use the existing [fair-seed compiler and affine name merging](affine_branch_expansion_proof.md). It returns quadratic readout guards and triangular quadratic equations defining intermediate names from original seeds. Construct components using the supports of the defining equations **only**. Include a singleton for each otherwise unused coordinate touched by a guard. Each component uses disjoint original fair seeds. Several components can still appear together in the same quadratic guard term. Only the coordinates used by the guards are exposed to the residual calculation.

For component i let n_i, h_i and t_i count its original seeds, retained definitions and exposed bits. Omit components with no exposed bits. There are two ways to compute the exact multiplicity of each reachable exposed pattern. Enumerate its 2^n_i seed assignments and evaluate the definitions in order, or compute its 2^t_i Walsh means using the [local parity routine](factored_moment_proof.md), each with at most 2^h_i quadratic Gauss sums. The inverse Walsh transform, scaled by 2^(n_i−t_i), gives the integer counts. The solver chooses the smaller exponent. The total multiplicity is 2^n_i. This preserves correlations within a component, as well as unequal and deterministic probabilities. A polynomial bound on the pricing work holds whenever min(n_i,h_i+t_i)=O(log L) per visible component. Here L is the gate description length. The default implementation checks the corresponding enumeration cost against its budget.

## Merge equal remaining functions

For any guard mask used by the [joint-pattern interval](joint_pattern_proof.md), let Q be the XOR of the selected guards. Process components in order of their least compiled coordinate. At a cut, all assignments to the processed prefix have the same untouched suffix-only monomials. A state stores the remaining difference as a squarefree Boolean polynomial, including its constant sign bit. Start with Q's constant. When reading a group, activate the monomials that first touch this group, substitute each reachable local assignment, and collect identical resulting polynomials. Multiply by local multiplicities before adding counts. The common untouched terms may be left out of every dictionary key.

Induction gives each key the total multiplicity of the histories that induce that residual. Independence of the groups makes their future laws identical. At the end only constant zero and one can remain. Their difference divided by their sum is the exact parity mean. Recombination uses integer counts with at most one bit more than the number of original seeds. The only approximation is the existing final interval over guard masks. At inverse precision D it uses O(min(2^r,(1+rD)²)) masks for r guards. D=4 always suffices for the promised decision. A small number of guards can give an exact probability.

The code monitors the actual number of keys and stops that attempt immediately if it exceeds budget. It then also tries a depth-first order on the group interaction graph of that parity. Both orders are obtained from gates. When independent components and reached widths fit a polynomial budget, each layer costs at most the number of previous keys times the local outcome count, times polynomial work for bounded-degree substitution and equality. Failed attempts and discovery have the same polynomial cap. This is an application of the residual-function principle familiar from ordered decision diagrams. The contributions here are the gate readout, physical multiplicities, cut criterion, and integration with the coherent compiler and promise solver. [Bryant, 1986](https://www.cs.cmu.edu/~emc/15414-s14/lecture/ieeetc86.pdf)

## A certificate one can calculate before expanding the states

At a fixed cut write x for past variables and y for future variables. Every monomial crossing the cut has a unique nonempty past part U and nonempty future part V. Build the binary matrix C with coefficient C[U,V] of x^U y^V. Its rows and columns only index terms present in the gate-derived polynomial. Binary Gaussian elimination gives its rank r_cut in polynomial time. For a fixed past the residual, apart from the common suffix Q(0,y), is

$$
c(x) + \sum_V \left(\sum_U x^U C[U,V]\right)y^V .
$$

The vector of nonconstant coefficients is in the row space of C and c(x) contributes at most one more bit. Thus the number of keys is at most 2^(r_cut+1). This remains valid for a correlated sparse local law and for cubic phases. The [gate-level rank profiler](residual_summaries.py), `parity_profile(gates, output, mask)`, returns every cut rank and peak state bounds for both orders without building residual tables. The mask selects a parity of the compiled guards. A bound on local input pricing still applies. The solver can also discover a smaller actual width when some formal vectors cannot occur.

**Polynomial-time theorem.** Suppose the local input pricing bound above holds. For each requested parity, suppose one of the two gate-derived orders has maximum cut rank O(log L). For fixed D, or D polynomial in L, a polynomial budget of sufficient degree lets the solver decide every promised input in this class in deterministic polynomial time. The number of groups, pair interactions and distinct neighborhoods can all grow. The default budget is max(64,2·gate_count+1); one can select a larger polynomial budget when the logarithmic bound has a larger constant.

For a *quadratic* guard parity on independent bits each having both values possible, the cross matrix is just the past-to-future pair-coefficient matrix. The coefficient vector is xC, and every vector in the row space is reached. Distinct vectors yield distinct Boolean functions of the future, regardless of the constant term, since all future strings are possible. Thus 2^r_cut ≤ width ≤ 2^(r_cut+1). For this model and a specified ordering, logarithmic maximum cut rank is both necessary and sufficient for a polynomial number of distinct exact residual functions. The rank test gives this answer without building an exponential layer. For several correlated bits exposed by one component the upper bound still holds. This is a statement about preserving the function on every completion; an algorithm seeking only its weighted average or a promise label has additional options.

## Why exactly four appear on the old example

The compiler recovers independent z_i=a_i b_i with weights three for zero and one for one. Its dense guard is the XOR of z_i z_j over all unordered pairs. At a cut let T be the number of ones already read and U the count still unread. The pair count decomposes as

$$
\binom{T+U}{2}=\binom{T}{2}+TU+\binom{U}{2}.
$$

The common suffix is the last term. The residual key therefore records the parity of completed pairs and, according to T mod 2, either zero or the XOR of all remaining bits. After at least three processed bits and with at least one product bit remaining, all four keys occur. Their meanings are T mod 4 equal to 0,1,2,3. Reading a zero leaves its key unchanged; reading a one moves to the next residue. The solver derives that transition by substitution. The crossing matrix is all ones, of rank one at every nontrivial product cut. The two private output mask bits add no pair interactions.

Starting with counts (1,0,0,0), an independent check updates C_j to 3C_j+C_(j−1 mod 4) per product. The bare parity is one in residues 2 and 3. The independent mask contributes weight 1/4. For twelve products the physical result is (C₂+C₃)/4¹³ = 284193/2097152. Complementing gives the exact YES probability. Both polarities through 96 products were checked from gates with a budget of four.

## A dense family beyond a single count

Give source i a binary label v_i of length d. Include its pair with j when v_i·v_j=1 over the binary field. At every cut the pair matrix factors as the past-label matrix times the transpose of the future-label matrix, so its rank is at most d in *every* ordering. For d=O(log L) this gives a deterministic polynomial bound. Arbitrarily many distinct neighborhoods and unequal independent source probabilities are allowed. Labels serve only to prove the class bound. The solver reads the pair coefficients from the gates and never needs a label factorization. For the nonzero d-bit labels with d=3,5,6 the regression compares exact probabilities with an independent signed count indexed by the XOR of active labels.

## The same rule with interference

The [doubled path compiler](bqp_experiment_v5.py) gives a cubic sign polynomial F with H Hadamards and free path bits. Use unit integer weights for both values of each path bit and the compiler's retirement order, with the interaction order as a second attempt. This counts positive and negative terms coherently. If the final signed difference is G, the probability is (1−G·2^(−H/2))/2. There is no independent-source pricing assumption on physical wires in this version. The cubic cross-monomial rank bound proves polynomial time when it is logarithmic across one chosen order. Previous exact Gauss and separator routes remain available. The coherent residual routine was checked directly on the earlier interfering family through 64 pairs and 80 small mixed gate lists against independent exact simulation.

## An order-independent limit

Put one independent product bit on each vertex of an even m×m grid and include just its grid edges in the parity. In any order of the m² product bits, take the cut after half of them. If at least m/4 rows are mixed, there are at least m/4 horizontal crossing edges. Otherwise there must be a wholly past row and a wholly future row (the mixed rows alone cannot hold half the vertices), giving a vertical crossing in every column.

In the bipartite graph of crossing edges, greedily choose an edge and remove edges incident to any neighbor of either endpoint. Maximum degree four removes at most 32 candidate edges per choice. The retained edges form an induced matching of size at least m/128. Their cross-matrix minor is a permutation matrix. Thus rank and log₂(width) are Ω(m) in *every* product-bit order. All product-bit strings have positive probability. A private two-bit AND mask gives promised NO inputs, or YES after complementing. For the queried bare edge parity, exact residual-function enumeration requires at least 2^Ω(m) states somewhere regardless of ordering. This does not lower-bound the work needed to decide the masked circuit, approximate its probability, change the variables or use a different gate representation.

The [promise-only grid result](promise_grid_proof.md) resolves this family from gates. It also uses high cut rank to bound the sign mean when guard variables are independent with probabilities in [1/4,3/4].

[Solver](residual_summaries.py) · [Gate entry](shared_value_messages.py) · [Reproducible checks](residual_summaries_checks.py). Run `python residual_summaries_checks.py` and `python shared_value_messages_checks.py` in this directory.
