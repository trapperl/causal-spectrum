# Can the current approach prove P = NP?

[Proof status](proof_status.md) · [Joint audit](../joint_proof_audit.md) · [Encoding](../joint_counting_proof.md) · [Boundary checks](strategy_checks.py)

**Decision.** Close the current universal proof attempt as incomplete. Keep the exact-one representation, the reductions, and the restricted algorithms. Stop using a succession of newly solved families as evidence for a worst-case bound. A new rule deserves consideration for this proof when there is a specific argument for how it changes the analysis on arbitrary inputs.

There are three separate findings.

* The [frozen classifier](frozen_strip_cost.md) has a superpolynomial worst case on the project target. The [combined lower-bound draft](combined_bound.md) also rules out polynomial refutations within its precise rules if the argument withstands independent review. It allows certain exchanges of exclusions on existing variables. It does not cover arbitrary new variables or all algorithms in this repository.
* The short parity refutation outside those rules works for two reasons. Only the first survives replacing the inner problem by an arbitrary input. Section 1 proves exactly what survives.
* Even when a component's exact set of possible outputs can be described by **at most one clause**, determining which description is correct can decide SAT. Section 2 gives a direct reduction. It also rules out a specific way of combining components, independently of the combined lower-bound draft.

These are arguments about strategies. They leave P versus NP open.

## 1. What perfect recovery of the parity groups buys

Take **any** positive Boolean exact-one system $J$ with $n$ occurring variables. Use just the [outer construction](combined_construction.md#2-the-outer-system-over-the-binary-field), with $L=40m+1$ binary shares per variable, $m\ge 1$ polynomially bounded in the input length. Keep repeated terms and use the deterministic gate and [one-to-one strip encoding](strip_theorem.md) with outside clues. Call the result $W_m(J)$. Give the decoder the entire wiring map. Each of the four equations per triple has a separate connected graph $G$.

**Claim.** Reading the parity of each share group maps completions onto exactly the solutions of $J$. Every solution has the same number of preimages,

$$
2^{(L-1)n+\sum_G (|E(G)|-|V(G)|+1)}.
$$

**Proof.** Sum the vertex equations of each graph in the binary field. Every edge cancels. Factoring the surviving terms gives $X+Y+Z=1$ and $XY=XZ=YZ=0$ on the decoded bits. These say exactly one position is true, even for repeated variables.

Conversely, fix any solution of $J$. Choose the first $L-1$ shares of each bit freely and fix its last share by parity. Each graph now has balanced demands. Choose every edge outside a fixed spanning tree freely. The equation at a leaf determines its remaining edge. Remove that leaf, update its neighbor and repeat. Balance ensures the last equation holds. These choices are independent across graphs. Every remaining gate, tuple flag and strip wire is determined. This proves the formula and gives a polynomial-time lift by setting the free choices to zero. There are $O(L^2)$ vertices per graph and the construction uses polynomially many gates and explicit cells.

Thus even with a free decoding map, the residual problem can be **any** $J$. In the [short refutation](combined_bound.md#4-a-short-proof-outside-the-rules) there is a second fact. For either switch value, one network has total demand one and total divergence zero. This second fact uses the chosen inner equations. Wrapping an arbitrary input and undoing the wrapping leaves the original decision unchanged. This argument says nothing against discovering a different simplification directly in $J$.

## 2. A missing assignment can contain the entire decision

A component is a Boolean constraint system with $r$ marked bits $y$. Its boundary relation is the set of words on those bits that extend to a full solution. Joining another component that pins a word $b$ asks whether $b$ belongs to this relation.

**Theorem.** For any Boolean circuit $F$ on $n$ bits and any $r\ge2$, in time polynomial in $|F|+r$ one can build an always solvable component with a known solution and a known odd-parity word $b=(1,0,\ldots,0)$. Its boundary relation is

$$
R_F=
\begin{cases}
\{0,1\}^r & \text{if }F\text{ is satisfiable},\\
\{0,1\}^r\setminus\{b\} & \text{otherwise}.
\end{cases}
$$

For fixed $n,r$ all these components have the same total number of solutions, the same exact extension counts on **every proper subset** of marked bits, and the same polynomial equalities of total degree below $r$ on those bits over any field. This includes all affine parity equations. The statement also holds on the project's three-symbol strips with the marked bits read on the source edges.

**Construction.** Use free inputs $w\in\{0,1\}^n$, bits $u,t$, and $r-1$ bits $z$. Compute the marked outputs deterministically.

* If $u=0$, output $y=(z,\operatorname{parity}(z)\oplus(t\land F(w)))$.
* If $u=1$, form $v=(z,t)$. Output $v$ unless $v=b$, in which case output the zero word.

All inputs are allowed. The all-zero input gives a known solution. Compile the circuit with its outputs free to take their computed values. Keep even unused input wires via complement equations. The [gate and strip construction](../joint_counting_proof.md#1-a-verifier-can-be-represented-without-changing-its-count) gives exactly one completion per free input. One can pin a marked bit by its source value, or impose the pins before compiling.

**Proof of support.** The second branch realizes every word except $b$. The first branch always realizes every even word. It realizes odd words precisely when some $w$ satisfies $F$, by taking $t=1$. Then it realizes every odd word. This gives the claimed alternatives.

**Proof of counts.** There are $2^{n+r+1}$ free inputs. In the first branch, for fixed $w,t$, the words run once through a parity class. Fix any $k<r$ marked positions to any values. Exactly $2^{r-k-1}$ words in either class agree, since one unpinned position can enforce parity. The second branch is independent of $F$. Thus all proper counts agree. In fact they are computable directly from $n,r$ and the pins, without evaluating $F$.

**Proof of equalities.** Subtract the two sides of any proposed equality and multilinearize using $y_i^2=y_i$. This preserves Boolean evaluations and never raises degree. A polynomial function vanishing everywhere except possibly at $b$ is a scalar multiple of the point indicator

$$
y_1\prod_{i=2}^r(1-y_i).
$$

Multilinear representations on the Boolean cube are unique over every field, by successively evaluating each variable at zero and one. A nonzero multiple has degree $r$. Hence every equality of lower degree valid on the cube minus $b$ also holds on the full cube.

### What this rules out

1. **Loss of information.** A procedure that discards the component and keeps only those counts and equalities on the marked bits cannot always answer even the single join that pins $b$. The summaries coincide for a false and a true circuit of the same input arity. The answers differ. This conclusion is unconditional, even with unlimited processing of the summaries.
2. **Cost of discovery.** Both exact relations have tiny descriptions. One is unrestricted and the other uses just $\neg y_1\lor y_2\lor\cdots\lor y_r$. A deterministic polynomial-time method that always produces an exact, polynomial-time queryable description under this promise would decide Circuit SAT by querying $b$. Even the missing word is supplied as the only candidate. The reduction works already for $r=2$. Conversely, if P = NP, one can test $b$ for extendibility in polynomial time and select the right description under this promise.
3. **Scope.** The count argument concerns subsets of the marked bits only. Internal equations, additional coordinates, inequalities, or further queries to the component may convey more. The proof does not rule out efficient algorithms reading those equations. It shows why easy representation alone gives no cost bound for finding it.

Dropping the second branch gives a related test of the parity proposal. The outputs then form either the even class or the full cube, with identical proper counts. Deciding whether *any* nontrivial affine parity holds on the marked bits would decide unsatisfiability. An incomplete deduction procedure may abstain and avoids this requirement. The [earlier marked-cell argument](../marked_cell.md) addresses a different set of summaries, including isolation scores.

The [finite check](strategy_checks.py) enumerates all 16 predicates on two input bits for each width from 2 through 7. It checks both supports, total counts and all proper projections before compilation. It does not test the asymptotic claim or materialize grids.

## 3. A stopping rule for the universal proof

Choose **one** input problem, arbitrary positive exact-one triples. The [verifier encoding](../joint_counting_proof.md) establishes sufficiency. No quantum simulation, counting algorithm, isolation theorem or solution reconstruction is needed for this decision goal.

For a proof by refutation, use a deterministic procedure that only reports impossibility when sound. It suffices to prove that on **every impossible input** of length $N$ it reports impossibility within one explicit polynomial $p(N)$, including discovery, verification and bit costs. Run it for that long. If it has not reported impossibility, the input is satisfiable by the bound. This avoids proving fast witness discovery on satisfiable inputs.

A guarantee of short, efficiently verifiable refutations alone would put unsatisfiability in NP and imply NP = coNP. It gives no search algorithm by itself. See the [Cook–Reckhow theorem](https://plato.stanford.edu/archives/sum2025/entries/computational-complexity/) for the general distinction. The idealized free tests in the combined draft are not assumed to have polynomial-time verifiers.

For a proposed branching procedure, one sufficient proof would assign a nonnegative integer budget $B$ to the work on impossible states. Require polynomial work per state, an initial budget at most $N^c$ for fixed $c$ (or a polynomial with a constant term), sound terminal contradictions, and for **every** nonterminal impossible state, a deterministic expansion into impossible children satisfying

$$
1+\sum_i B(S_i)\le B(S),\qquad B(\text{leaf})\ge1.
$$

Induction bounds the entire tree. Merely reducing the number of variables on each path allows two children of size $N-1$ at every step. If states are reused, prove a bound on the number of distinct states and all work to find, compare and process them instead. The budget is a proof format. Defining it as the as-yet-unknown running time earns no bound.

**Apply this test now.** The [strip pass](strip_theorem.md) supplies a $3^p\operatorname{poly}(N)$ estimate. To finish from this estimate alone would require a universal logarithmic bound on the residual packing $p$ after polynomial preprocessing. The same note already gives disjoint four-variable blocks contributing one packed triple each and forcing all $3^p$ attempts in the uncapped routine. This rules out the needed bound for that pass as written. The [composition argument](proof_status.md#the-combined-result) has no such guarantee or alternative universal work bound. The combined draft blocks the specified refutation rules, and sections 1 and 2 above show why decoding and small descriptions do not supply the missing argument. There is currently no candidate in these results with a supported all-input cost proof.

Reopen the universal claim when a proposal identifies the actual operations, the mathematical quantity bounding their **total** cost, and a reason the bound holds for arbitrary original inputs. A family-specific success can remain a useful separate result. It does not discharge this obligation.
