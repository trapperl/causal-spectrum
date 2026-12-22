# Audit of the factored projection lower bound

[Original derivation](factored_lower_bound.md) · [Algorithm](factored_projection.md) · [Additional checks](factored_audit_checks.py)

**Verdict.** I found no gap in the transfer to positive exact-one triples. This is an internal audit, and the lower bound remains a research draft. Sections 2–4 below give a shorter argument that also covers any fixed number of premises per step. It uses the earlier torus construction but can be read without accepting the external simulation theorem. No other solver or P versus NP conclusion follows.

**What this changes.** The relevant limitation is expressing every intermediate conclusion as an affine clause on the original variables, with only a bounded number of premises used at once. Changing the elimination order, reusing clauses or joining three, ten or any other fixed number of them still fits the bound. A procedure that can derive a relation from the whole input at once needs a separate analysis of the work inside that inference.

## 1. Source and scope

The [original argument](factored_lower_bound.md#1-the-external-implication-used) used the generic criterion in [Braun, arXiv:2609.23015, Theorem 9.1, page 31](https://arxiv.org/pdf/2609.23015#page=31). The checked text was version 2. Setting the covering family equal to the input gives the displayed binomial bound there, with $3S+M$ slots and degree $k(\max(2h+w,4h+1)+1)$. Its two-premise convention permits semantic consequences. That reference concerns the general implication. The proposed application to this ternary network is our responsibility.

The alternative below uses the idea of one polynomial vanishing on many high-rank failure sets from that paper. It acts on failure indicators directly. There are no extension blocks or simulated polynomial-calculus proof lines. The two arguments **share** the separation estimate and the affine substitution, so agreement between them is not independent verification of those steps.

## 2. A direct implication for any number of premises

Work with functions on $v$ Boolean variables over a field of characteristic two, allowing the four-element field. Degree means the degree of the unique multilinear representative. Replacing $x^2$ by $x$ never raises it. Products in this argument are for analysis only. They need not be computed by the search algorithm.

For an affine clause $C$, its failure set is an affine flat or the empty set. Write $I_C$ for its zero-one failure indicator. A nonempty flat of codimension $a$ has an indicator of degree at most $a$, by multiplying indicators of $a$ independent affine equations. A tautology has indicator zero, and the false clause has indicator one.

Suppose a linear map $P$ on functions of degree at most $B$ has the following properties.

* It kills every initial failure indicator. Their codimensions are at most $w$, ignoring tautologies.
* If $P(g)=0$ and $\deg g\le B-1$, then $P(x_i g)=0$ for every variable. By linearity this implies $P(qg)=0$ whenever $\deg q+\deg g\le B$.
* There is a subspace $U$ of degree at most $k$ on which $P$ is injective.

Consider a proof with $S$ affine clauses, using any sound inferences with at most $b$ premises per line. Reuse is free. Take $w\le t<v$ and $B\ge k+(b+1)t$. Then

$$
\boxed{\displaystyle
\dim U\le S\sum_{j=0}^{\min(k,v-t-1)}\binom{v-t-1}{j}.}
$$

**Proof.** Call a clause high if its nonempty failure flat has codimension greater than $t$. Restricting degree-$k$ functions to such a flat gives at most the displayed sum of dimensions, because substituting an affine parameterization uses at most $v-t-1$ free bits and does not increase degree. If the bound failed, simultaneous restriction of $U$ to all high failure flats would have a nonzero kernel. Fix a nonzero $f$ in it. Then $f I_C=0$ as a function for every high clause.

Prove $P(f I_C)=0$ for every remaining line. On initial lines multiply the known zero image by $f$, within the degree allowance. For a later low line $C$, list only its low parents $A_1,\ldots,A_s$, where $s\le b$. We have the following pointwise identity.

$$
f I_C =
\sum_{j=1}^{s} (f I_{A_j})\, I_C
                \prod_{\ell<j}(1-I_{A_\ell}).
$$

Where $f I_C$ is nonzero, soundness forces at least one parent to fail. A high parent cannot fail there because $f$ vanishes on its failure set. The first failing low parent contributes exactly once. Elsewhere both sides vanish. If all parents are high, this says $f I_C=0$. The claim also handles tautological lines.

The $j$th term starts with a function already killed by $P$ and has total degree bounded before reduction by $k+t+t+(j-1)t\le B$. Multiplication closure therefore kills the whole right side. This uses one common $f$ for the entire proof, so proof depth does not enter the degree budget. At the final false clause we obtain $P(f)=0$, contradicting injectivity. This proves the bound.

## 3. Checking exactly what the torus supplies

Here are the dependencies on [sections 2–4 of the original construction](factored_lower_bound.md#2-a-coordinate-system-without-redundant-local-flags). The notation $m$ is the side length of the three-dimensional torus. The coordinates are binary, edge values ternary, and the characters take values in the four-element field.

1. **The map is well-defined on Boolean functions.** Each trace bit is actually zero or one on every edge assignment, including illegal stars. Equal functions on the Boolean cube therefore remain equal after evaluation on edges. Character expansion is unique on the unrestricted edge space. For degree $B\le m^2/36$ every term has a cover of at most $B$ vertices. The normalized ratios in the earlier construction compose because deleting three covers still deletes fewer than $m^2/6$ vertices.
2. **Multiplication works in this degree convention.** For a multilinear $g$ of degree at most $B-1$, choose covers from that small representative, regardless of earlier proof history. Multiplying by a trace adds two translated sums of characters, with scalar coefficients. Within each translation the pairwise differences are unchanged. Enlarging both covers by the owner of the trace preserves the potential normalization because the majority component shrinks. Thus each earlier cancellation persists. The initial failure indicators vanish under $P$ by the local star argument of [section 3](factored_lower_bound.md#3-a-map-killing-all-low-degree-consequences).
3. **Independence is global.** The square circulations of a label are visible only on squares touching its center. A nonconstant label affects at least two such squares. Centers in one selection are five or more steps apart. If selections agree in all circulations, each center has a unique partner within distance two on the other side. Diagonal partners can share only one square, and adjacent partners would need a single-edge class owned by both endpoints. Both possibilities are excluded. This argument uses the implication from a gradient to zero circulation. It never requires the converse on a torus.
4. **Coefficient field.** The products of the selected character expressions in the trace variables have degree at most $k$. Their images under $P$ are independent because they lie in distinct gradient cosets. Take their span over the four-element field as $U$. The restriction count uses dimensions over that same field. Every affine flat is still parameterized by binary bits. This version needs no change of rank back to the binary field.

Consequently $v=236m^3$, $L=236\cdot9^3$ and $\dim U\ge \prod_{i=0}^{k-1}(v-Li)/k!$. The count comes from discarding at most $L$ nearby labels after each choice. The only starting clauses needed have width at most two.

## 4. Quantitative consequence

Set $a=2L+4$, $t=ak$, $k=\lfloor m^2/[36(1+(b+1)a)]\rfloor$, and $B=k+(b+1)t$. For $1\le b\le\sqrt m$ and sufficiently large $m$ these choices satisfy $k\ge1$, $2\le t<v$ and $B\le m^2/36$. The sum in section 2 is at most $\binom{v-t-1+k}{k}$ by counting ordinary monomials up to degree $k$. Hence

$$
S\ge
\frac{\prod_{i=0}^{k-1}(v-Li)}{k!\binom{v-t-1+k}{k}}
\ge
\left(\frac{v-Lk}{v-(a-1)k}\right)^k
\ge
\left(1+\frac{(a-1-L)k}{v}\right)^k.
$$

Since $k=\Theta(m^2/(b+1))$ and $v=236m^3$, this gives

$$
\log S=\Omega\!\left(\frac{m}{(b+1)^2}\right).
$$

All hidden constants are independent of $b$ in the stated range. In particular any fixed number of premises still requires $\exp(\Omega(m))$ lines. For a polynomial number of lines the maximum number of premises must be at least $\Omega(\sqrt{m/\log m})$ on this family, with larger $b$ already satisfying this necessary condition. Increasing the number of premises does not itself provide an efficient inference rule.

## 5. Checking the transfer and the implementation

The [positive-triple substitution](factored_lower_bound.md#6-transfer-to-the-actual-exact-one-input) is defined on every assignment of the $v$ bits. In particular, the two endpoint formulas naming a shared edge value must be the **same affine form everywhere**. Agreement only on globally legal flows would be vacuous because there are none. Locally the constant and the 242 independent binary traces are a basis on the 243 legal words. An affine identity on this list therefore holds on the full binary coordinate cube. The local sum naming a symbol equals its two-bit shared formula on the list and hence everywhere. Complement and private sum wires are then affine on the full cube as well. Substitution preserves semantic inference from any number of parents and never increases the number of lines. This is why section 4 applies to the positive-triple inputs themselves.

In [the code](factored_projection.py), row reduction and deduplication are equivalences. Each output of a pair join is implied by just its two input clauses. On a negative run the empty clause occurs, so the kept deductions form a proof of the type above. The finite checks below supplement the earlier tests. They do not settle asymptotic soundness.

Run both checks from the parent research directory.

~~~sh
python -B -m sudoku.factored_projection_checks
python -B -m sudoku.factored_audit_checks
~~~

The [additional checks](factored_audit_checks.py) exercised 514,013 sound inferences on three variables with one to three distinct parents, including 53,104 mixed cases, and 1,535 restriction ranks on four bits. They also compared signed square circulations for all 236 owned labels at the origin against the 24 nonzero neighboring offsets of distance at most two in a side-seven torus, and checked 222,784 two-center choices for four separated offsets.

**Research decision.** Do not add larger fixed groups of clauses as a proposed universal fix. The next independent task is to review the multiplication and separation claims in section 3. A proof technique that leaves this model needs its own end-to-end cost analysis. The result does not imply a lower bound on all ways of deciding exact-one satisfiability.
