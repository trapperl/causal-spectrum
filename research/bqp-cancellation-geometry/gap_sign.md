# Deciding the side of the gap without computing an eigenvalue

**Research continuation · 11 December 2026**

[Decisive Pauli measurements](decisive_paulis.md) · [Universal proof audit](universal_audit.md) · [Preparation constraints and the spectral gap](preparation_constraints.md)

**Answer.** There is an exact sign test and a one-sided certificate using only the input, consecutive gates and the measured bit. Either avoids evaluating the largest eigenvalue. The second has a constant margin and a sparse matrix formulation. Its main limitation is structural. A universally successful constructor of the specified certificates would also yield approximations of arbitrary circuit states in the constructor's representation. A polynomial running time for finding certificates on all inputs has not been established.

## 1. The original matrix has at most one direction above the threshold

Keep all n wires, D = 2ⁿ, with zero input, H, X, CX and CCX gates and the promise that acceptance p is at most 1/3 or at least 2/3. At any cut let ρ be the prepared pure state projector and E the pulled-back projector for output one. The [previous filter](preparation_constraints.md) has

$$
K=\rho+R,\qquad 0\preceq R\preceq (I-\rho)/8.
$$

Set $A=EKE$. The top eigenvalue is at most $5/12$ for NO and at least $2/3$ for YES. Write $v=E|\psi\rangle$, with $\rho=|\psi\rangle\langle\psi|$. On the orthogonal complement of v the quadratic form of A is bounded above by $1/8$, because $A=vv^\dagger+ERE$. Thus at most one eigenvalue can exceed $1/8$. Consequently

$$
\det(I-2A)>0\ \Longleftrightarrow\ \text{NO},\qquad
\det(I-2A)<0\ \Longleftrightarrow\ \text{YES}
$$

on the promise. Testing positive definiteness by exact elimination or finding a vector with negative quadratic form also suffices. No root of a characteristic polynomial is needed. The same sign holds throughout the deformation $R\mapsto sR$ for $0\le s\le1$, since the bounds are uniform. At zero the determinant is $1-2p$. This explains why deleting the filter tail from the *sign question* is safe even though the filter need not approximate the prepared state in trace norm.

### A numerical trap for the direct determinant

For the particular field construction of K, the magnitude of the determinant can be extremely small for **every circuit**. Let Q be the field size used there. For $n\ge2$ the binary input label x satisfies at least one of $x_0=0$ and $\sum_j x_j=0$ modulo two on exactly $3D/4$ labels. These are the polynomial root tests at 0 and 1. Hence K is at least $1/Q$ on the span of those transported labels. Its intersection with the rank-$D/2$ accepting subspace has dimension at least $D/4$. At least $D/4$ eigenvalues of EKE are therefore at least $1/Q$. Except for at most one, all are also at most $1/8$. Since A is a positive contraction, every remaining determinant factor has absolute value at most one. We get

$$
|\det(I-2A)|\le(1-2/Q)^{D/4-1}.
$$

This rules out inferring a useful additive accuracy for the raw determinant merely from the constant spectral gap. It does not rule out inertia tests, scaled elimination or tracking signs and logarithms.

## 2. A certificate that uses the gates directly

For L ≥ 1 gates $U_1,\ldots,U_L$, propose a winning bit b. Let P project onto final output $1-b$, the **wrong** outcome for that proposal. Write $q_b$ for its actual probability, so $q_0=p$ and $q_1=1-p$. Start at the exact input $x_0=|0^n\rangle$. Propose arbitrary real trial vectors $x_1,\ldots,x_L$, with no normalization requirement. Define the score

$$
S_b(x)=4L\sum_{t=1}^L\|x_t-U_t x_{t-1}\|_2^2+
\frac43\|P x_L\|_2^2 .
$$

**Stop as soon as one proposed bit scores strictly below 1/2.** The test uses no eigenvalue, determinant or independently supplied probability. The vectors can be imperfect. With no gates, output zero is immediate.

**Soundness.** Write $r_t=x_t-U_t x_{t-1}$ and $V_t=U_L\cdots U_{t+1}$, with $V_L=I$. The true final state is $\psi_L=x_L-\sum_t V_t r_t$. Unitarity and projection give

$$
\sqrt{q_b}\le\|P x_L\|_2+\sum_t\|r_t\|_2.
$$

Weighted Cauchy–Schwarz squares the right side to at most $S_b$, since the inverse weights sum to $3/4+L/(4L)=1$. Thus $q_b\le S_b$. A score below 1/2 proves a strict majority for the candidate even without a promise. Under the promise, a wrong b has score at least 2/3.

**Existence and margin.** The exact forward trajectory scores $4q_b/3$, at most $4/9$ for the correct b. In fact the unrestricted minimum is exactly $q_b$. Let $w=P\psi_L$ and take

$$
x_t^*=\psi_t-\frac{t}{4L}V_t^\dagger w .
$$

Its residuals are $-V_t^\dagger w/(4L)$ and $P x_L^*=3w/4$. Substitution gives $q_b/4+3q_b/4=q_b$. This is an existence proof. The algorithm below does not assume it knows w.

The score is a local sum of squares in the spirit of [circuit history constructions](https://arxiv.org/abs/1609.08571). Here the initial vector is fixed and the final penalty is deliberately weighted. The identity for its minimum follows from the calculation above.

### Equivalent sparse sign test

For proposal b = 1 (so P projects onto zero), replace $x_0$ by $z|0^n\rangle$ for a free real scalar z and subtract $z^2/2$ from the score. Let H be the symmetric matrix of this new quadratic form with z last. It has dimension $LD+1$ and a constant number of entries per row, computable from consecutive gates. The diagonal vector blocks are scalar identities with the extra terminal penalty, since every gate is orthogonal. The off-diagonal blocks use only one gate.

The leading block J on the free vectors is positive definite. Vanishing propagation loss from zero initial data forces all vectors to vanish. For fixed z the minimum over vectors is $(1/2-p)z^2$ by scaling section 2. The final scalar pivot after eliminating J is exactly $1/2-p$. Hence H is positive definite on NO and has exactly one negative direction on YES. The determinant sign agrees with the first test.

More explicitly, $\det J=(4L)^{LD}(4/3)^{D/2}$. Change variables to the L residuals with zero initial data, a unit triangular transformation. In those coordinates the terminal projection acts through the row of blocks $[PV_1,\ldots,PV_L]$. The row times its transpose is $LP$, so the update to $4L I$ adds $4L/3$ on $D/2$ directions. The signed determinant divided by this known positive factor is just $1/2-p$.

**Conditioning.** For zero initial data, $\sum_t\|x_t\|^2\le L^2\sum_t\|r_t\|^2$, so $\|J^{-1}\|\le L/4$. Write u for the stack of minimizing vectors at $z=1$. Each has norm at most one, since it is the true vector contracted along a transported projector. Completing the square gives the block inverse

$$
H^{-1}=\operatorname{diag}(J^{-1},0)+
\frac{(u,1)(u,1)^T}{1/2-p}.
$$

On the promise this has norm at most $L/4+6(L+1)\le7(L+1)$. The bound $\|H\|\le16L+2$ follows from $\|a-b\|^2\le2\|a\|^2+2\|b\|^2$. The matrix is well conditioned to within a polynomial in L. Its dimension remains exponential in n. Efficient access to individual rows alone does not give polynomial classical elimination. For background on the distinction, see [Janzing and Wocjan on sparse matrix powers](https://theoryofcomputing.org/articles/v003a004/) and [Harrow, Hassidim and Lloyd on linear systems](https://arxiv.org/abs/0811.3171).

## 3. The limitation of full trajectory certificates

A successful trajectory must approximate the actual preparation throughout. For any t the same telescoping estimate on the prefix gives

$$
\|x_t-\psi_t\|_2^2\le t\sum_{j\le t}\|r_j\|_2^2
<\frac{t}{8L}.
$$

Two general consequences follow.

**What a universal constructor would imply.** Suppose a deterministic classical polynomial-time algorithm always returns a successful trajectory, with each original gate boundary accessible in its output format. Take an arbitrary T-gate preparation, with no promise on its output. Append a fresh untouched output zero, and enough cancelling pairs of X gates to make $L>T/(8\delta^2)$. The circuit is certainly NO. The certificate at the original boundary gives a vector within δ of the arbitrary prepared state tensored with the extra zero, in time polynomial in input length and $1/\delta$. Projection on the extra zero can only reduce the error, where the representation permits such a projection. This reduction requires an actual certificate at each original gate boundary. A procedure that simplifies the circuit and never supplies those vectors is outside the argument.

Conversely, suppose every prefix can be approximated in vector norm to δ by a polynomial-time constructor with polynomial-time evaluation of adjacent gate overlaps, norms and terminal projections to sufficient accuracy. Use $\delta=1/(100L)$ and the exact initial input. Each residual is at most $2\delta$, so for the correct bit the score is at most

$$
16L^2\delta^2+\tfrac43(1/\sqrt3+\delta)^2<0.47.
$$

A certified upper bound within 0.02 of the score suffices. Inverse-polynomial additive error in the constituent inner products is enough since the sum of their absolute weights is $O(L^2)$. This gives the converse under the stated arithmetic assumptions. Merely outputting a gate list as the description of a vector does not give those overlaps for free.

**Why changing Clifford bases cannot always rescue the method.** Insert the [audit's encoder and inverse](universal_audit.md) at any boundary. At their midpoint the exact state on $12m$ wires has every nonidentity Pauli mean bounded in magnitude by $\epsilon=2^{-m/2}$. In any Clifford basis each basis projector is the average of $2^{12m}$ signed stabilizer Paulis, including identity. Each basis probability is therefore at most $2^{-12m}+\epsilon$. A vector supported on s such basis elements has squared error at least $1-s(2^{-12m}+\epsilon)$ by orthogonal projection. Every successful trajectory must consequently have

$$
s>\frac{7/8}{2^{-12m}+2^{-m/2}}
$$

at this boundary. The bound permits an arbitrary choice of one Clifford basis at each gate, including choices made from the complete source. It applies to this full-trajectory certificate, including its inexact version. It does not cover skipping a segment, applying a more general change of basis, or proving a matrix inequality without storing trajectory vectors. The encoder can be cancelled directly here.

## 4. Implementation and checks

[Solver and verifier](gap_sign.py) · [Independent checks](gap_sign_checks.py) · [Run log](gap_sign_checks.log)

Run `OPENBLAS_NUM_THREADS=1 python gap_sign_checks.py` with NumPy installed. The solver itself uses the standard library and the project's [gate parser](bqp_experiment_v5.py). It compacts wire indices before allocating masks.

The trial pass propagates real amplitudes with a fixed cap on retained labels. It tries both candidate bits. If necessary and within a second budget, it optimizes over the selected basis supports by solving the positive definite normal equations. It verifies the proposed solution separately, including all missing amplitudes in each one-step residual. No eigenvalue is computed by the solver. An inconclusive run returns `None`.

After h Hadamards store the vector multiplied by $\sqrt{2^h}$. The unnormalized Hadamard has integer entries and every squared residual receives the exact rational factor $2^{-h}$. With cap C and M optimization variables, the trial and verifier take polynomial time in L, n, C and the coefficient bit lengths. The trial produces integers of $O(L+1)$ bits. The restricted normal equations have dimension at most $M\le LC$ and dyadic entries times rational weights. Clearing denominators requires $O(L+\log(L+1))$ bits per entry up to constants. Elimination uses $O(M^3)$ rational operations, and minors of the cleared matrix have polynomial bit length by the determinant bound. Polynomial budgets give polynomial time with possible abstention.

The checks compare 100 unrestricted minima with exact probabilities on 50 small circuits and independently check the original determinant sign, the sparse matrix determinant and the inverse norm bound on the promised inputs. On 200 seeded small circuits with limited supports, 70 trials certified a majority and 130 abstained. This panel includes unpromised circuits. Two further checks omitted one of 64 labels and required the optimization pass. The verified scores were $81431/196570$ for bit zero and $842864/1893717$ for bit one, both below 1/2. These are checks of the implementation, with no universal coverage claim.

**Conclusion.** We can decide the sign without finding the eigenvalue. Demanding a short full trajectory at every gate imposes a substantial extra obligation. The compactness of the equations and the constant margin do not, by themselves, make the decision efficient.
