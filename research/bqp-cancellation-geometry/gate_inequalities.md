# A negative-direction test from the gate equations

**Direct test.** On a promised circuit, it is enough to add valid gate equations and inequalities until they exclude one output. The proof can be checked without calculating a state vector, an eigenvalue, or a determinant. The program solves for the coefficients of the proof. It abstains if it cannot prove either side.

**General limit.** In a model that keeps only Pauli means, even arbitrary nonlinear reasoning about short stretches of gates is insufficient in the worst case. Section 4 gives a tradeoff between the number of means used and the number of Toffolis an individual relation must span. It applies to the whole proof method on an unchanged gate list. It does not limit all classical algorithms.

[Implementation](gate_inequalities.py) · [Checks](gate_inequalities_checks.py) · [Executed log](gate_inequalities_checks.log) · [Previous sign test](gap_sign.md)

## 1. The decision as a short proof

The circuit starts at zero, uses H, X, CX and CCX and measures one output. Write p for the probability of one. The promise is $p\le 1/3$ or $p\ge 2/3$. Let z be the mean of Z on the output, so $z=1-2p$. For both matrices in the [sign test](gap_sign.md), a negative direction exists exactly on the YES side. This follows for $I-2EKE$ from the spectral gap, and for the sparse quadratic form with proposal one from its last pivot $1/2-p$.

A proof can do less work than determining the sign of z on arbitrary inputs. For a proposed answer b, let $c_b^T y$ stand for $-z$ when b is zero and $+z$ when b is one. Then

$$
\Pr[\text{output}\ne b]=\frac{1+c_b^T y}{2}.
$$

An upper bound **strictly below 1/3** on $c_b^T y$ excludes the opposite promised answer. Equivalently the wrong-event probability must be strictly below 2/3. The proof need not put the wrong event below 1/2. For instance, bounding the probability of zero by 5/8 certifies a negative direction on the promise, since the NO case would require at least 2/3 probability of zero. The conclusion is conditional on the input promise.

### What the gates supply

Introduce names y for selected means of real symmetric Pauli words at selected times. These are formal variables. In the convention $P=X^x Z^z$ a symmetric word has an even number of sites with both masks set. Every such P is a reflection with mean between −1 and 1. This section uses z also as the binary mask when indexing a word.

* Input means are exactly one for Z-only words and zero if any X displacement is present.
* If a gate G has $G^\dagger P G=\sum_j d_j P_j$, write the equality $y_{\rm after}(P)=\sum_j d_j y_{\rm before}(P_j)$. Conjugation acts only on the gate's wires. A Pauli on disjoint wires is unchanged and keeps its name. H, X and CX give one term. CCX gives at most four, verified by all 64 three-wire words in the checks.
* For each gate, before and after it, pick either X or Z on each participating wire. Their signs commute across distinct wires. For every choice of signs $s_i=\pm1$ the operator $\prod_i(I+s_i P_i)$ is positive semidefinite. Expanding its expectation gives a linear inequality among means. No joint probability is assumed for noncommuting tests on the same wire.

For example, if A and B are signs on separate wires, $1-\langle A\rangle-\langle B\rangle+\langle AB\rangle\ge0$. Combined with $\langle A\rangle=1$ and the opposite sign on B, this forces $\langle AB\rangle=\langle B\rangle$. It can replace a joint unknown without calculating either of the two remaining means. Adding the gate equalities before applying such an inequality also works when individual terms cancel only in the sum.

### How the proof is checked

Write all the rows as $Ay\le d$, allowing marked equality rows. Assign a multiplier $w_i\ge0$ to each inequality and a freely signed multiplier to each equality. Set $r=c_b-A^Tw$. Every physical execution satisfies

$$
c_b^T y\le d^Tw+\|r\|_1 .
$$

Indeed, after summing rows the remaining term is $r^Ty$ and each unknown is between −1 and 1. The verifier recomputes the rows from the gates and checks this formula in rational arithmetic. It never substitutes computed means for the unknowns. Rejected numerical proposals, missing terms and rounding errors cannot silently improve the bound. Unavailable relations simply contribute no row.

With exact cancellation $r=0$, the search is a linear program minimizing $d^Tw$ subject to $A^Tw=c_b$ and the multiplier signs. Linear programming duality shows it finds the best possible bound implied by these rows. The corresponding maximization over y is feasible because the physical means are feasible, and is bounded by the explicit sign bounds. Residual payment can also be represented by adding multiples of the sign bounds already in the system.

This gives a precise completeness statement **for the chosen rows**. If their numerical assignments exclude an opposite promised label, some weighted sum proves that exclusion. If both labels are feasible, no reasoning that relies only on the listed rows as constraints on real numbers can distinguish them. Such assignments need not be physical states.

## 2. Discovery and cost

The solver first compacts labels. By default it removes equal self-inverse gates separated solely by disjoint gates. This rewrite can be disabled. Each remaining gate supplies all local products of I, X and Z, except the identity, plus any nonlocal questions reached by a capped backward pass from the readout. This pass combines signed terms before retaining the largest absolute coefficients. The cap controls the choice of additional equations only. Discarded terms are never assigned a guessed mean. Every included equation uses its full local expansion.

A mean's key contains its masks and the last gate touching any wire in its support. An intervening gate disjoint from the support cannot change that mean. For L gates and cap C the system uses $O(1+L(C+1))$ names and rows of constant length, since the gate arity is at most three. Masks and times use polynomially many bits after compaction. The heuristic pass uses dyadic coefficients with polynomial bit length. Sorting, merging, last-touch lookup, inverse cancellation and both choices of label all take polynomial construction work for polynomial C. The sparse constraint table is distinct from the $2^n$-dimensional operator in the spectral test.

In the exact model, rational linear programming takes polynomial bit time in the table size. A basic optimal certificate has polynomial bit length by the determinant bound on the associated linear system. The implementation uses SciPy/HiGHS to propose coefficients, converts them to bounded-denominator rationals and rebuilds the rigorous bound. There is no worst-case polynomial or completeness guarantee for that numerical backend. A failed proposal is an abstention. Checking a supplied rational proof requires only the standard library and the project's gate parser and rotation routines.

**An all-input inclusion.** Whenever the exact backward Pauli expansion of Z fits the cap after merging at every cut, the argument can recover its exact mean. In that case the menu pass has made no truncations. Multiply each selected conjugation equation by its coefficient in the backward expansion and add. The intermediate terms cancel, leaving only known input means. The exact row system can go further by combining positivity inequalities even when exact propagation does not fit. This is a sufficient condition, with no universal sparsity assumption.

## 3. What was tested

Run `OPENBLAS_NUM_THREADS=1 python gate_inequalities_checks.py` with NumPy and SciPy in this directory. The regression panel uses the earlier [decisive Pauli](decisive_paulis_checks.py) seed 42997, three through seven wires and 8 through 29 gates. Each side was checked separately with backward cap four.

| Quantity | Count |
|---|---:|
| Generated circuits | 200 |
| Outside the promise, excluded from the decision count | 117 |
| Promised | 83 |
| Certified with an exact interval | 63 |
| Certified with a nonzero-width interval | 14 |
| Both labels feasible in the selected rows | 6 |
| Among the 77 decisions, those requiring the additional joint inequalities at this cap | 8 |

Each reported bound was checked exactly against a separate statevector reference. For the six abstentions the tests found two rational assignments satisfying the same rows, one in each promise range. They checked every row exactly on both assignments. With joint inequalities removed, the same check proved ambiguity in eight additional cases. These are limits of the particular systems, independent of the numerical optimizer's success in searching for a certificate. The panel is small and many decisions are simple. No claim about typical performance follows.

There were 31,806 further row checks against dense trajectories in 30 small circuits. The two parity replays bounded the opposite event by 5/8 using 58 and 57 nonzero multipliers, respectively. The independent values were 1/8 and 7/8. The solver and proof verifier do not use the test states.

## 4. How far must a relation reach?

Here is a general limitation on repairing local proofs by considering ever longer windows. It includes systems much stronger than this implementation. The result is for a fixed, unchanged timeline and a specified class of evidence.

### Model

A proof names q distinct pairs (time, Pauli word), including the output Z. A fact can impose **any** relation on any subset of the names, including nonlinear relations. It must be valid for every pure state entering the interval of gates it uses, propagated by those gates. The entering state may be restricted to the specified zero input for facts starting at the actual input. Facts can use arbitrary reasoning internally. The conclusion has to follow from their joint constraints on the named numbers and the final promise. It is not permissible in this model to assume the existence of one common unlisted state trajectory in addition to those constraints. That would reintroduce the entire circuit problem.

Choose a boundary c. A time is near c if at most k Toffoli gates separate it from c, with **no restriction** on the number of H, X or CX gates. Call the remaining times far left or far right according to their location. Treat a fact using the initialized input as also referring to time zero, even if it does not explicitly name an input mean. Assume that time zero and the output are far from c. Suppose no individual fact uses both a far-left and a far-right time. Such facts may still overlap arbitrarily, and any number of them may be combined.

### Tradeoff theorem

Use the [universal audit, section 3](universal_audit.md), which takes an arbitrary source and inserts a real encoder and its inverse, with c at their midpoint. For a power of two $m\ge\max(2n,8)$, where n counts the original wires, this takes $12m$ wires and polynomially many gates, and leaves the answer unchanged. Use k with fewer Toffolis than either half of the insertion. The audit proves that the actual midpoint state has this property. For **any** list of at most $2^{m/2}/16$ nonidentity Pauli means there exists another pure state matching that list exactly, whose subsequent output is promised on the opposite side.

Under the conditions above, the collection of facts cannot prove the answer if

$$
q\,4^k\le 2^{m/2}/16 .
$$

**Proof.** Transport every named near-time observable to c. For a gate product V from an earlier time to c, use $VPV^\dagger$ for an earlier word P. For V from c to a later time, use $V^\dagger PV$ for a later word P. This is an operator identity independent of the state. Each Clifford gate preserves a single Pauli up to sign, and each Toffoli contributes at most four terms per word. Thus the union of the transported supports has size at most $q4^k$. Apply the audit result to this union.

Consider two full trajectories. The first is the actual one from zero. The second is obtained by evolving the alternative midpoint state both forward and backward by the listed gates. The second need not start at zero. The two trajectories agree exactly on every named near-time quantity. Make one assignment of the named numbers by taking the first trajectory on the far left, either in the near region, and the second on the far right.

Each fact with no far-right reference sees only values of the first trajectory. Each fact with a far-right reference has no far-left reference and cannot invoke the actual initialization. It sees only values of the second trajectory, which is a valid pure evolution on that interval. Therefore every fact holds on this combined assignment. Its output is the opposite promised answer. The actual assignment also satisfies all the facts. This proves ambiguity even if the choice of names and facts used full knowledge of the gates. ∎

For the solver's last-touch convention, an unchanged quantity used at different times can be spelled out at its different occurrences and linked by one-gate equalities. These can increase q by at most a polynomial factor. The theorem counts occurrences at distinct times, even when an implementation shares storage.

**Consequence.** With q polynomial in m, choose $k=\lfloor m/4-(\log_2 q)/2-2\rfloor$ for sufficiently large m. Each half of the specified encoder has at least m Toffolis in its displayed implementation, since the trilinear phase contains at least one monomial for each first-register coordinate. Unless a proof changes the timeline or the kind of evidence it keeps, some single fact must reach beyond k Toffolis on **both** sides of c. Merely combining arbitrarily many shorter facts cannot replace it. A sharper sufficient condition for ambiguity counts the actual union after transport and cancellation in place of $q4^k$.

**Scope.** In this construction the inserted encoder and inverse can be cancelled. The default simplifier is allowed to do so. The theorem is about the information surviving on the given timeline, not a failure claim for every solver with preprocessing. It does not rule out symbolic equations for entire gate segments, other representations, or proofs that keep exact preparation constraints alongside the means. It supplies no lower bound for general classical computation.

## 5. What this establishes

The search for a negative direction can be replaced by a directly checkable proof of which output is impossible under the promise. For a selected set of linear gate facts, proof discovery has a polynomial-time formulation. A proof using the full trajectory vectors from the [preceding note](gap_sign.md) is unnecessary on the inputs certified this way. The tradeoff identifies why universally short local Pauli proofs, even with nonlinear processing, cannot be assumed. It leaves open a general polynomial method for constructing and exploiting relationships that span the circuit.

Related work includes [Lagrangian dual bounds for depolarized circuits](https://doi.org/10.1103/PRXQuantum.5.020317), [linear programming complexity](https://courses.csail.mit.edu/6.854/20/Notes/n14-LP_algorithms.html), and [Pauli manipulation detection](https://arxiv.org/abs/2304.06269). The proof here concerns the project's noiseless gate set and the stated evidence model. No novelty claim is made.
