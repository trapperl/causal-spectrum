# A universal proof attempt and the missing bound

[Previous cubic proof model](cubic_proofs.md) · [Earlier strategy verdict](strategy_verdict.md) · [Proof status](proof_status.md)

**Verdict.** This attempt does not prove P = NP. We can charge for a countably infinite collection of proposed methods in a single calculation. The gap is a worst-case bound on when that calculation succeeds. The algebraic approach makes an additional demand. Section 3 identifies its proof strength, and Section 4 checks the step where I tried to remove the search over auxiliary definitions. These are mathematical arguments for review. No solver was changed.

## 1. Quantify over all algorithms once

Let $I$ be an arbitrary list of positive Boolean exact-one triples, with variables renumbered by occurrence and encoded length $N\ge 2$. Write $V(I,x)$ for direct checking of all the triples on an assignment $x$. The [verifier encoding](../joint_counting_proof.md#1-a-verifier-can-be-represented-without-changing-its-count) makes this decision problem NP-complete.

The switch argument in the previous discussion has a limited scope. If each of finitely many sound refutation systems misses some impossible formula and each admits restriction of a refutation to either branch, a switched disjunction of their missed formulas defeats them all individually. One must check restriction in the actual representation. This argument gives no such result for interacting methods or an infinite collection. If a proof merely takes a long time, a separate quantitative argument is needed as well.

Instead consider all deterministic programs on a fixed ordinary machine, with a polynomial-overhead interpreter. Use time measured in bit operations including output. For satisfiable $I$ define

$$
B_+(I)=\min_{p:\ V(I,p(I))=1}
        \max\{2^{|p|},\,t_p(I)\}.
$$

Only halting programs printing assignments count. A program may depend on the instance. It need not be a correct SAT solver on any other input.

**Search calculation.** At budget $B=1,2,4,\ldots$, simulate every binary program of at most $\lfloor\log_2 B\rfloor$ bits for $B$ steps on $I$. Discard malformed outputs and verify all candidate assignments. This is a simple version of [Levin universal search](https://www.scholarpedia.org/article/Universal_search). There are fewer than $2B$ program strings. Even starting over at every stage, the sum of simulated steps through budget $B$ is below $3B^2$. Interpretation and checking take $\operatorname{poly}(N+B)$ total bit operations. A valid witness appears by the first budget at least $B_+(I)$.

**Exact criterion.** The following statement is equivalent to P = NP.

$$
\exists c\quad\forall I\text{ satisfiable}\quad B_+(I)\le N^c. \tag{A}
$$

If (A) holds, stop the calculation at the first budget at least $N^c$. Failure then certifies impossibility by the theorem assumed in (A). Conversely a polynomial decision algorithm constructs an assignment by fixing each bit to a value leaving a solution. Pinned extension is in NP. This gives a single fixed program of polynomial running time, so a larger fixed exponent absorbs its constant code length.

This equivalence is an accounting tool. It supplies no evidence for (A). Ordinary description length is already bounded by a constant, since a fixed exhaustive program eventually prints a solution. The time bound cannot be dropped. Conversely a program can print a hardwired witness quickly but pay an exponential description charge. Taking the best of these two bounds **separately** does not bound the minimum of the maximum.

In particular, even allowing a *different* program on every satisfiable input, a proof needs only logarithmic code length and polynomial time **together**. There is no need to nominate a best special case or to trust arbitrary solver outputs.

## 2. Apply the same accounting to our proposed refutations

Represent each triple by $1+x+y+z=0,xy=0$ over the Boolean binary ring. A dictionary is a finite sequence of fresh bits defined by quadratic or lower-degree polynomials in original and earlier bits. Its size is its explicit bit length. For a given dictionary run the [degree-three closure](cubic_proofs.md#1-the-rule-that-finds-the-explanation). This is a deterministic polynomial-time check of whether the dictionary works. Each assignment has one extension, so success is sound.

At each budget we may also collect **all** syntactically valid dictionaries printed by the programs, rename their private bits disjointly and run cubic closure once on the union. There are at most $2B^2$ output bits before renaming. Renaming, checking the definitions and running closure remain polynomial in $N+B$. Any proof valid in one dictionary is available in the union. The union may also prove more by combining discoveries.

Call the first successful budget on an impossible input $B_-(I)$, or infinity if there is none. Unrestricted completeness also follows from Section 3 and exhaustive resolution. No blanket assumption that a solver reporting NO is trustworthy is used.

**Claim under examination.**

$$
\exists c\quad\forall I\text{ impossible}\quad B_-(I)\le N^c. \tag{B}
$$

This would prove P = NP. Run the combined dictionary search through that budget, answering SAT if no contradiction appears. Conversely (B) holds if even one polynomial-time program always generates a successful dictionary on impossible inputs. The budgeted union itself is such a generator if (B) holds. It may return an unsuccessful dictionary on a satisfiable input.

This accounts for an infinite collection without claiming that infinitely many methods must fail together. The outstanding question is whether (B) follows from the structure of exact-one equations. To test this, first remove the entire computational cost of *choosing* a dictionary.

## 3. What even free choice of the auxiliary variables demands

**Proposition.** On the standard clause encoding of positive exact-one triples, the following two resources are polynomially related, in both directions, including the input length.

1. The minimum bit length of a dictionary enabling the cubic closure to refute the system.
2. The minimum length of an Extended Frege refutation of its clauses.

Here the clauses for a triple assert at least one position true and forbid each pair of true positions. Repeated positions are permitted. Extended Frege is a propositional proof system with names for intermediate formulas. We use its standard polynomial equivalence with extended resolution, for example [Beame, *Proof Complexity and Its Applications*, Theorem 1.18](https://courses.cs.washington.edu/courses/cse599s/20au/notes/Proof_Complexity_Notes.pdf#page=19). The two translations for the particular cubic convention follow below. No novelty claim is intended.

### From the dictionary to a propositional proof

A successful closure on $v$ bits retains at most $\sum_{i=0}^3\binom vi$ independent pivots. Record each initial row or multiplication and its XOR reductions by earlier rows. One insertion has at most that many pivot eliminations, giving a polynomial trace. Translate a monomial to a conjunction and a polynomial to the parity of its monomials. Define the auxiliary bits by Boolean circuits for the given polynomials. The triple equations follow from their clauses by constant-size truth tables.

Each addition is parity cancellation. A multiplication distributes a single bit over a parity and reduces repeated factors by idempotence. These manipulations have polynomial-length Extended Frege proofs. Explicitly, name the subexpressions, distribute one gate at a time, sort the at most polynomially many summands by adjacent swaps using associativity and commutativity, then cancel equal adjacent entries. Each local identity has a fixed propositional proof on a constant number of placeholders. This yields a polynomial translation ending at the false constant.

### From extended resolution to a dictionary

Use binary OR extension gates on literals, with negation represented by $1+u$. Give $y=u\lor v$ the definition $y=u+v+uv$. This yields the zero rows $u(1+y),v(1+y)$ by multiplication. For the third defining clause multiply the definition first by $1+u$, giving $y(1+u)+v(1+u)$ after cancellation, then by $1+v$ to obtain $y(1+u)(1+v)$. The degree cap is respected.

Represent each clause by the product of its literals' falsity bits, asserted to be zero. Use fresh binary product gates to name long products. For the initial clauses $xy=0$ is given, and multiplying $1+x+y+z$ by $x$ and $y$ yields the other pair exclusions by addition. The expansion of $(1+x)(1+y)(1+z)$ now vanishes by those rows, the linear row and a multiple of $xy$. All these deductions fit degree three.

The following details ensure that the use of names does not assume unproved identities.

* Reassociate products by naming $p=ab,q=bc$. The row $pc+aq$ follows by adding $c(p+ab)$ and $a(q+bc)$. Equality propagates through a parent by multiplying the equality by its sibling and adding the two parent definitions. Commuting two children, deleting a repeated adjacent factor and removing a unit use the corresponding Boolean identities.
* Thus one may regroup and sort a product by a polynomial number of tree rotations and adjacent swaps. Name the intermediate trees too. A list of length $k$ can be put into a chain by $O(k^2)$ rotations, and each adjacent swap uses $O(k)$ local changes including propagation to the root. Complementary literals give the zero product.
* For resolution, regroup the parents as $A(1+x)=0$ and $Bx=0$, where $A,B$ name the remaining falsity products. Multiply the first by $B$ and the second by $A$, then add. The cubic terms cancel to give $AB=0$. This is the resolvent after sorting and deleting repeats. Weakening multiplies a zero product by one more falsity bit. The empty clause gives 1.

All named gates depend only on earlier gates. Collect them in creation order before running the closure. The construction has polynomial size in the supplied proof. It does not discover the proof from the input. This proves the proposition.

### Consequence for the desired uniform bound

Write $E$ for the assertion that all impossible positive exact-one instances have polynomial-size Extended Frege refutations of the clauses just specified, with one polynomial for all instances. Then

$$
\boxed{\text{(B)}\quad\Longleftrightarrow\quad
             (\mathrm P=\mathrm{NP}\ \text{and}\ E).}
$$

The forward implication follows from the budgeted search and the first translation. In reverse, $E$ and the second translation give some polynomial length bound $q(N)$ on working dictionaries. The question whether a prescribed prefix has a successful dictionary completion of length at most $q(N)$ belongs to NP. Guess the remaining bits and run the cubic closure. With P = NP this prefix test is polynomial, so one can recover a dictionary bit by bit, using padding or a length field. Its generator is included in the schedule.

This identifies exactly what the proposed proof route would establish. No inference from P = NP alone to $E$ is used. A polynomial bound on dictionary **size alone** would already put the complement of an NP-complete problem in NP, hence imply NP = coNP. It would leave dictionary search unaccounted for.

## 4. Direct proof on every impossible input

Here is a constructive universal upper bound, followed by the two attempted polynomial savings. It is useful to keep the number of auxiliary bits separate from the running time of closure.

Split the $n$ assignment bits as evenly as possible into two fixed blocks. For each block independently name every prefix indicator, starting with 1. If $p$ is an indicator and $x$ is the next bit, the child definitions are $p_0=p(1+x)$ and $p_1=px$. Use distinct names for the nodes of each tree. This costs fewer than $4\cdot 2^{\lceil n/2\rceil}$ fresh bits in total. The descriptions use only polynomially many bits per name. The construction is independent of the triples.

Two properties follow at cubic degree.

* The sum of the final indicators in each block is 1, since each pair of children sums to the parent.
* For a final indicator $a$ and a variable $x$ in its block, $ax=\epsilon a$ where $\epsilon$ is the designated value. This holds at the defining split by Boolean reduction. For a child $u=p\ell$, inherit $px=\epsilon p$ by multiplying that relation by its literal $\ell$ and adding $(x+\epsilon)(u+p\ell)$. The result is again quadratic.

Take any pair of final indicators $a,b$. They specify a complete assignment. On an impossible input at least one triple fails there. Thus either $1+x+y+z$ evaluates to one or $xy$ evaluates to one for one of the input equations. Here and below the triple is ordered as in the binary encoding.

For a linear row, multiply by $a$ and use the second property to evaluate all variables of its block. The resulting row is still of degree at most two. Multiply by $b$ and use the corresponding evaluations multiplied by $a$. This derives $ab=0$ when the row evaluates to one.

For $xy$, if both variables lie in one block, multiply by its indicator and use the two evaluations in succession, obtaining that the indicator is zero when both bits equal one. Then multiply by the other indicator. If they lie in different blocks, assume $x$ belongs to $a$. Multiply $xy$ by $a$ and add $y(ax+a)$ to get $ay$. Multiply by $b$ and add $a(by+b)$ to get $ab$. No multiplication of a cubic parent is required.

Thus $ab=0$ for every pair. For each $a$ multiply the second block's normalization by $a$ and use these rows to obtain $a=0$. Sum over $a$ to obtain 1. Empty blocks use the single constant indicator 1. All gates are conservative definitions. The proof is complete for arbitrary impossible inputs.

**Cost.** There are $2^n$ pairs and a polynomial cost per pair, plus the cost of the trees. A fixed program generates the dictionary alone in $2^{\lceil n/2\rceil}\operatorname{poly}(N)$ time. The earlier generic closure also verifies it in exponential time. This proves an upper bound on (B)'s budget but the exponent is in $n$, not in $\log N$.

### Failed saving 1 — replace the indicators by a small shared basis

Suppose an arbitrary dictionary with $v$ total original and named bits lets us represent all complete assignment indicators as degree-at-most-two polynomials of those bits. The definitions are deterministic on every original word. Pulling the polynomials back along their evaluation map is linear on polynomial coefficients. Its image dimension is at most $1+v+\binom v2$. But the $2^n$ point indicators are linearly independent as functions on the original cube. Consequently

$$
1+v+\binom v2\ \ge\ 2^n.
$$

So the preceding construction has optimal order of growth in **total coordinates for this representation**, namely $\Theta(2^{n/2})$. Raising the representation degree to three still gives $v=\Omega(2^{n/3})$. These counts concern the representation of every indicator before imposing the input equations. They do not lower-bound a proof that avoids representing most indicators, or prove that the final constant intrinsically has high dimension. Independence of the intermediate functions does not imply independence of the conclusions on solutions.

### Failed saving 2 — one programmable dictionary for all choices

Try to encode a potentially successful list of $s$ quadratic definitions by free instruction bits in a universal circuit. For each new bit, compute the XOR of selected constant, linear and pairwise-product terms on earlier bits. This takes polynomially many gates in $s+n$. One can arrange each product as $(c x)y$ with independent control bit $c$, so setting all controls to zero makes every auxiliary value constant zero. This circuit includes every dictionary of size $s$ after suitable settings. Fixed settings can be enforced by pins.

**Specialization lemma.** If a cubic derivation with free program bits proves 1, fixing *any* values of those bits preserves the proof. If a setting turns all auxiliary values into affine functions of the original variables, substitute those functions too. Definition equations become identities. Substitution cannot raise degree, and a multiplication by a substituted affine form is a linear combination of allowed multiplications and the old row. Thus an original cubic proof exists.

For this universal circuit the zero setting is such a specialization. Conversely every original cubic proof is still available. Therefore the programmable construction gives **exactly the original cubic test** when its controls are left free. Having one useful setting does not justify an inference that must survive every setting. Pinning a useful program would avoid this problem but would require selecting it. This proof also covers other proposed constructions admitting an affine specialization. It makes no claim about all possible ways of sharing information.

## 5. What has and has not been proved

* The infinite-method scheduling issue has a polynomial overhead in the successful budget. No bound on that budget follows from scheduling.
* There is an explicit all-input cubic proof with a fixed dictionary of exponential size. The intermediate point indicators force this size if all are to remain quadratically representable.
* Arbitrary successful dictionaries have the proof strength in Section 3. A single interpreter with free controls and a trivial setting cannot supply the missing existential choice.

The first unproved inference in the polynomial argument is that a polynomial-size set of intermediate functions can always suffice **without preserving all the point indicators**. In the present proof model that existence claim alone amounts to the polynomial bound $E$. Effective discovery would require the additional uniform argument in Section 3. The general P versus NP question does not require this particular proof model. Criterion (A) makes that distinction explicit and remains unproved.

No inference here resolves P versus NP or P versus BQP. The translations and the cost calculation are given for independent review. This note does not treat an equivalent formulation as progress toward proving the missing inequality.
