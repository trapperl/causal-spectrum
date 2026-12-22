# Conditional independence: a uniform-bound obstruction and the cost of case weights

**Three results.** There are promised circuits where no choice of conditioning can make the full joint output a product in a fixed encoding and bound the target probability below 2/3 in every case. The same holds for a polynomial menu of encodings selected by the conditioning value. A weighted gate certificate decides an explicit subclass by computing the mass of a shared exceptional affine set. Even with just one conditioning bit supplied and both conditional laws known, universal weighted decision includes the entire original promised circuit problem.

## 1. Two known cases can contain the entire decision problem

Given any promised quantum circuit V with acceptance probability p, run three independent copies and write the majority of their three output bits into a fresh bit B. Keep the copies. Its probability of one is w=3p²−2p³. Prepare four new independent fair bits U_i and compute four guards B OR U_i, then measure their AND. This is a native gate construction of polynomial size. Computing the majority reversibly into zero takes the XOR of the three pair products. These classical computations on computational-basis labels leave the source outputs in place. Orthogonality of the retained labels gives the stated probabilities even when the source ends in a coherent state.

The conditioning wire B is marked explicitly. At B=1 all four guards equal one; at B=0 the guards are independent fair bits. These are both product laws. The target probability is w+(1−w)/16. If p≤1/3 then w≤7/27 and the new probability is at most 11/36. If p≥2/3 then w≥20/27 and the new probability is at least 109/144. Both labels are preserved including the original endpoints.

Thus an algorithm that decides all these circuits efficiently, even if given the wire and the two product laws as additional information, decides every original promised circuit efficiently. The only unknown scalar in this description is the weight w. A deterministic polynomial-time solution remains possible if the original problem has one. The reduction rules out treating weights as automatically cheap because the number of cases is small. The same argument applies to the classical randomized subclass; independent fair inputs for the whole construction may then be prepared up front. [Bounded-error quantum circuit model](https://jhwatrous.github.io/Watrous2009_complexity.pdf)

## 2. A distributional obstruction to a uniform bound

Let Y be an r-bit output vector, let t be the target and let p_t=Pr[Y=t]>0. Allow any discrete conditioning variable Z, even one provided for free. Suppose that, on each positive-mass case, the coordinates of Y are independent after a bijective recoding of the r-bit output labels. The encoding can be selected per case from a menu of M encodings. A fixed affine output basis is a special case with M=1. Let N be the union of labels that differ from the encoded target in exactly one position under at least one allowed recoding. Then |N|≤Mr, and t is excluded.

Write q_z=Pr[Y=t | Z=z]. If q_z>0, let a_i be the conditional probability of agreeing with the encoded target in coordinate i. Independence gives q_z=∏a_i. The mass in the r immediate neighbors under this encoding is

$$
q_z\sum_i (1-a_i)/a_i\;\ge\;q_z\sum_i(1-a_i)\;\ge\;q_z(1-q_z).
$$

For q_z=0 the same lower bound is zero. Consequently, if every conditional target probability is at most θ, averaging implies Pr[Y∈N] ≥ (1−θ)p_t. This bound permits biased and deterministic coordinates. It requires no restriction on which input facts may be used to condition.

Now give t mass α+(1−α)/2^r and each other label mass (1−α)/2^r, with constant 0<α<1/3. The preceding inequality yields

$$
\sup_z q_z \;\ge\; 1-\frac{Mr(1-\alpha)}{2^r p_t}.
$$

For any polynomial-size menu (in r, or in the length of the gate lists below) this approaches one even though the unconditional target mass is eventually below 1/3. Some positive-mass case therefore defeats a uniform upper bound strictly below 2/3, the cutoff that would suffice to certify NO under the promise. For example, α=1/16, r=10 and M=1 force a maximum of at least 889/1039. The bound concerns full-vector conditional products with a common numerical upper bound. It allows arbitrary conditioning but does not exclude dropping guards, proving other inequalities, pricing cases differently, or choosing from unrestricted case-specific recodings.

## 3. Realization in reversible fair-coin gates

Let A,B be independent selector bits computed from fair inputs. For each guard take four distinct private fair inputs u_i,v_i,x_i,w_i. All arithmetic in the guard is modulo two:

$$
G_i=1+AB+A u_i+B v_i+(A x_i) w_i.
$$

Use a fresh helper for A x_i and a fresh initially zero accumulator per guard. End with a fresh-target AND chain and optionally complement the output. The target is all ones. At A=B=0 every guard equals one. At any other selector setting, A u_i+B v_i supplies a fair mask, independent across i and independent of the remaining private terms. Thus the entire output vector has the distribution in section 2 with α=Pr[A=B=0]. The NAND label is the complement of the AND label.

**Affine selectors.** Compute A and B as parities of two separate sets of r fair bits. There are 15r−1 gates for AND. Here α=1/4, so for r≥4 AND is promised NO and NAND promised YES. The original [private parity certificate](connected_parity_barrier_proof.md) declines every guard because its expansion has a constant offset. Each nonlinear helper used in the last product introduces a distinct name y_i=A x_i. In the lifted guards, the quadratic pairs with u_i and v_i force constant-shift directions to leave A,B unchanged; the y_i,w_i pairs force those directions to be zero on y_i,w_i. The polar condition on y_i+A x_i then forces zero on x_i. Changes in original selector seeds preserving their two parities leave every check unchanged. Thus the image of constant shifts is zero. All name equations and guard rows are independent, and the AB term links the two selector sets in the component graph. All r names lie in one contributing component. At D=4 the previous joint-pattern procedure made 255, 1,023 and 4,095 Gauss calls at r=4,5,6, respectively.

**Nonlinear companion, still missed after the weighted improvement below.** Set A=1+s₁s₂ and B=1+t₁t₂ on four independent fair seeds. Now α=1/16. AND has probability 1/16+15/(16·2^r) ≤ 19/64 for all r≥2. NAND is promised YES. There are 11r+7 gates for AND. Both the uniform and new weighted gate certificates return [0,1] at every size. In this layout every nonconstant guard monomial contains a newly introduced name; no payload has a coefficient affine in just the original conditioning seeds.

The exact compiler introduces six names per guard: two for the product AB, one each for A u_i, B v_i and A x_i, and one for the resulting helper in its product with w_i. The guard becomes a constant plus four disjoint quadratic pairs. Its polar kernel forces both directions in each of those pairs to zero. The helper definition, whose quadratic term is the fifth name times x_i, forces those two directions to zero too. Selector definitions force zero directions on their two raw factors. Hence the common polar kernel is zero. Name rows are independent by their triangular definitions; no nonzero combination of guard rows can cancel their private monomials with those definitions. All 6r names form one component, through the shared selector definitions and the paired names for AB. The global route at D=4 enumerates 2^(7r) masks. If the local route is chosen, at least one nonempty guard mask occurs, its phase is nonzero, and the single component enumerates all 2^(6r) choices. This lower bound applies to the implementation at [52e5a11](joint_pattern.py). At r=2 it made exactly 16,383 Gauss calls. The family itself is easy once one observes that both pairs of selector inputs must be 11 to trigger the exception. The lower bound concerns these routines, including their choice to name repeated expressions separately.

## 4. Computing the weight of an exceptional set from gates

The updated [conditional certificate](conditional_parity_certificate.py) retains the original homogeneous test and adds a promise-decision entry point called decide. The new test selects original fair bits that occur in one guard only and in no name definition. It skips candidate bits that interact quadratically with another candidate or with a name. Relative to the selected bits every qualifying guard is affine. Its offset can be arbitrary. Each coefficient of a selected bit is an affine function of the other original seeds, read directly from the quadratic monomials.

For a guard, the event that all selected coefficients vanish is an affine system on original fair seeds. Gaussian elimination gives its canonical reduced equations and its exact probability δ: zero for an inconsistent system and 2^(−rank) otherwise. Group guards having the same exceptional set. For a group of s guards, away from that set each guard is fair on its own private bits, even after fixing all unselected original seeds. The uniquely consistent names depend only on unselected seeds. The guards in this group are therefore independent conditionally, and all s match with probability 2^(−s). On the exceptional set use the safe bound one. Requiring other guards can only lower the joint probability. The resulting unconditional upper bound for the conjunction is

$$
\delta+(1-\delta)2^{-s}.
$$

Take the smallest supplied bound and complement when needed. The compiler, coefficient discovery, linear solves and grouping all take deterministic polynomial time. An equality of exceptional sets is checked by their canonical equations, not inferred from equal ranks. This is a sufficient structural test and can abstain.

On the affine-selector family the coefficients of u_i,v_i are exactly A,B for every guard. All r guards share the same rank-two exception, of mass 1/4 even though it contains 2^(2r−2) assignments to the shared seeds. The bound equals the true AND probability. The certificate returns an interval with that upper endpoint, sufficient to decide both labels. The nonlinear companion falls outside this recognizer and has the same distributional obstruction to a uniform product bound.

## Reproduction

Run the [exact checks and gate generators](weighted_conditioning_checks.py) and the [previous certificate checks](connected_parity_barrier_checks.py) with Python 3. They compare small native gate lists against statevectors, count actual expensive calls on the specified small sizes, check the affine family through r=64 and the nonlinear family through r=32, test mixtures with different output encodings, and verify the two-case reduction on four source circuits. The large-size lower bounds are algebraic; the large exponential sums were not run.
