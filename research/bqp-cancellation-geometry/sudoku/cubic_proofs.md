# Why a short explanation survives the selector width lower bound

[Universal proof attempt, discovery cost and the missing bound](universal_attempt.md)

[Code](cubic_proofs.py) · [Checks](cubic_proofs_checks.py) · [Selector width](selector_width.md) · [Proof status](proof_status.md)

**Research draft for independent review.** The same inputs that force large selector width have binary proofs of **exactly degree three**, discoverable in polynomial time from the equations alone. The key operation is reusing a relation after its high-degree terms cancel. We also give a way to name intermediate functions automatically when the input is positive exact-one triples whose linear sum equations contradict each other modulo three. Both results have explicit limits.

## 1. The rule that finds the explanation

Use the [existing Sudoku proof convention](uniqueness.md#2-the-binary-proof-system-used-here). A row is a multilinear polynomial over $\mathbb F_2$ asserted to be zero. Products use $x^2=x$. At degree limit $D$ take XORs of known rows and multiply any known row of degree at most $D-1$ by any one variable. Deriving 1 proves impossibility. A degree bound refers to the most expensive **line**, even if the line is subsequently simplified. No degree above the limit is discarded.

The earlier [global elimination test](global_elimination.md) also permits a single sum of polynomial multiples of the **input** rows. Its multiplier degree can grow when a reusable proof is flattened. Section 3 quantifies this difference.

**Discovery.** Maintain an echelon basis with higher degree pivots first. Enqueue each new independent pivot row of degree below $D$ once. Multiply it by each variable and insert the results, repeating to exhaustion or until 1 appears. The low-degree pivot rows span the entire low-degree part of the stored space, since the highest pivot in a nonempty combination survives. When the queue is empty the space is closed under both rules. Every insertion is a derivation, so the procedure finds 1 exactly when a proof within the budget exists.

With $B_j=\sum_{t\le j}\binom nt$, there are at most $B_D$ pivots and $n B_{D-1}$ attempted multiplications, plus reading and reducing the input. Even dense elimination takes polynomial time for fixed $D$. The [implementation](cubic_proofs.py) can record the derivation and replay it separately. An unsuccessful search is inconclusive. No gate inventory, selector order, wiring diagram or original factorization is needed. Invertible affine changes of variables and invertible XOR mixing of the input equations preserve this result, by translating each multiplication into multiplication by an affine form.

## 2. The exact degree of the routed systems

Let $d(I)$ be the least refutation degree for an impossible affine-pair system $I$, with the input degree included. For the [slot construction](selector_width.md#3-one-input-that-works-against-every-order) with $S\ge\max(2,\#\text{checks})$,

$$
\boxed{d(\operatorname{route}(I))=\max(3,d(I)).}
$$

**Eliminate the routing.** For one original failure $AB$, write $p,q$ for a slot and $d$ for its activation bit. The three available rows are $pq,d(p+A),d(q+B)$. The following expression uses only affine multipliers.

$$
B\,d(p+A)+p\,d(q+B)+d\,pq=dAB .
$$

Sum over the slots for this check. Their activation bits XOR to one, so the resulting row is $AB$. All intermediate degrees are at most three. Now reuse that row as an axiom in the original proof.

**Lower bound.** Fix an injective placement and its flags and substitute the assigned forms into the slots as in the width proof. The slot rows become original rows or zero and all guard rows vanish. Every proof pulls back without degree increase. In addition, the quadratic parts of the routed rows are independent. Each $p_jq_j$ occurs in its slot alone. For each guard $d_{ij}(p_j+A_i)$ choose a free flag bit occurring in $d_{ij}$. Its product with $p_j$ occurs in this guard alone, since flags are private to $i$ and the slot determines $j$. Use $q_j$ for the second guard. This also works with the telescoping flag version. Thus no nonzero affine row is available by linear combinations, and degree two cannot start a multiplication.

**Rank reduction preserves the degree** for these inputs. More generally, at any budget $D\ge2$, the [core](rank_selection.md#2-a-polynomial-reduction-before-any-search) has a refutation precisely when the original system does. In one direction, express the core variables as linear combinations of the retained original masks by inverting the retained row basis on the pivot columns. This recovers each retained form. In the other direction, prescribe those row basis values from the core variables and impose the chosen outside equations. The combined rows are independent. A fixed linear right inverse gives an affine substitution, valid on the whole core cube, preserving the retained factors and killing the outside products. Substitution by affine forms preserves both proof rules. These arguments also work for a single sum of input multiples with a fixed multiplier degree bound.

### A short calculation for the split circuit

Write $u\preceq U$ for the row $u(1+U)=0$. The Boolean meaning is that a true left wire forces a true right wire. This relation propagates through arbitrarily many gates.

* From $u\preceq v$ and $v\preceq w$, add $(1+w)u(1+v)$ and $u v(1+w)$ to obtain $u(1+w)$. This eliminates the shared link bit at each input.
* The two AND gate rows add to $t+pq$. Multiply by $1+p$ or $1+q$ to get $t\preceq p$ and $t\preceq q$. For matching gates $t=pq$ and $T=PQ$, transitivity with $p\preceq P$ and $q\preceq Q$ gives $t\preceq P,Q$. Add $t(T+PQ)$, $t(1+P)$ and $P t(1+Q)$ to obtain $t(1+T)$.
* The OR rows add to $t+p+q+pq$. Complement both inputs and the output and interchange left and right. This is exactly the AND relation and the order reverses, giving the same desired output implication.
* At the last gate the pins give $1+t$ and $T$. Add $t(1+T)$, $tT$ and $1+t$ to get 1.

The degree never exceeds three. The number of uses of affine multipliers and additions is linear in the number of guards and gates when their descriptions are supplied. The generic elimination algorithm can spend more but remains polynomial without that description. The selector rule in the previous note must supply a linear contradiction for **each complete choice of factors**. This proof reasons directly about their products and retains the derived implications. No extraction of a small selector rule follows.

## 3. Why doing all the multiplication up front can cost more

There are inputs simultaneously exhibiting the previous selector lower bound, degree-three reusable proofs, and **unbounded multiplier degree** for the single-sum calculation.

Start with a nonconstant monotone function $f$ from [the width proof](selector_width.md#1-model-and-external-input). On $2^h$ disjoint copies, compute the AND of the outputs by a full binary tree of height $h$. Choose $2^h$ polynomial in the input size of $f$, for example the largest power of two no greater than its number of inputs. The resulting function still requires large monotone span programs. Fixing all but one copy to ones recovers $f$. In a span program quotient by the span of always available vectors and discard the fixed labels. Thus the [Pitassi–Robere separation](https://eccc.weizmann.ac.il/report/2017/165/download/) used previously still applies with a polynomial change of parameters. Build the split and routed system for this larger circuit.

Suppose $1=\sum_i Q_i g_i$ with $\deg Q_i\le d$ for the original input rows $g_i$. Remove routing by substitution. Fix the left circuit, the shared links and both input words to ones. On the right fix every wire within each copy to one except its output, leaving the final AND tree free. The last gate of each copy now enforces that its output is one. We may append a redundant AND with identical inputs to ensure each copy ends in a gate. We are left with leaves pinned one, a root pinned zero, and internal equations $pq+pt=0,\ t+pt=0$ for children $p,q$ and parent $t$. The multipliers still have degree at most $d$.

Expand the multipliers into monomials. Regard a monomial as a set of tree nodes. Each binomial multiple joins two sets, adjoining the same multiplier set to both endpoints of one of the following moves.

$$
\varnothing\leftrightarrow\{\text{leaf}\},\qquad
\{p,q\}\leftrightarrow\{p,t\},\qquad
\{t\}\leftrightarrow\{p,t\}.
$$

A root-pin multiple is a single set containing the root. In the connected component of the empty set every edge contributes even parity. To make the constant coefficient one and every other coefficient zero, that component must therefore contain a set with the root. Every set on the resulting path has size at most $d+2$.

**Path bound.** From empty to a set containing the root of a height-$h$ tree requires at least $h+1$ simultaneous nodes somewhere. A leaf needs one. Immediately before the first appearance of an internal root both its children must be present. Up to that moment moves take place inside one or the other child subtree. Choose the child subtree whose last empty time before this moment is later. From that empty time until its child root is reached, the other subtree stays occupied. Projecting onto the chosen subtree gives the induction hypothesis with one additional occupied node outside it. A tie of last empty times is impossible since just one subtree can change at a step. Overlapping multipliers can retain nodes, which does not change the argument.

Hence $d\ge h-1$. This excludes a constant multiplier budget for the single sum. It does not lower-bound the length of every representation of that sum. The reusable proof remains at degree three on the very same instances.

## 4. Automatically naming a global relation

Degree three on the original variables is insufficient in general. The [earlier modulo-three work](uniqueness.md) suggests a precise way to introduce useful new bits. A definition is a fresh bit equated to a quadratic polynomial of older bits. Such definitions extend every assignment uniquely, so a refutation using them is sound.

**Compilation theorem.** Given positive Boolean exact-one triples whose ordinary sum equations are inconsistent modulo three, one can deterministically generate a polynomial number of definitions of logarithmic depth such that binary degree-three elimination proves impossibility. The generator receives just the triples. It does not need a graph, a circuit layout or an assignment. The modular inconsistency itself already decides these inputs. The additional result is its translation into the binary proof language.

Take the matrix $A$ of triple occurrence counts, including repetitions. Gaussian elimination modulo three gives row weights $\lambda$ such that $\lambda A=0$ and $\sum_i\lambda_i=1$. Encode the original triples by $1+x+y+z=0$ and $xy=0$ in the binary calculus. Multiplying the linear row by $x$ and $y$ gives the other two pair exclusions by addition.

Use $\mathbb F_4=\mathbb F_2[\omega]/(\omega^2+\omega+1)$ as notation for two binary coordinates. Put

$$
F_e(x)=1+(1+\omega^e)x,\qquad
C_{ij}=F_{\lambda_i A_{ij}}(x_j).
$$

For a bit $x$ the value is $\omega^{ex}$, so $F_e(x)F_f(x)=F_{e+f}(x)$ as Boolean polynomials. The product in each column is one. The product in row $i$ must be $\omega^{\lambda_i}$ since exactly one position is true. The total product would be both one and $\omega$.

Here is how to perform that comparison while keeping every proof line cubic.

1. Build balanced interval trees of the rows and columns. For every rectangle formed by one node of each tree name its product by two bits. A cell already has affine coordinates. Otherwise define the product by splitting the rows when possible and the columns when necessary. A product of $a+b\omega$ and $c+d\omega$ uses the quadratic coordinates $(ac+bd,ad+bc+bd)$. Identity subproducts may be omitted. There are $O(rc)$ names and depth at most $\lceil\log_2 r\rceil+\lceil\log_2 c\rceil$ for $r$ active rows and $c$ used columns.
2. Prove each rectangle factors in **both** directions. For four smaller quadrants $A,B,C,D$, let $E=AB,F=CD,G=AC,H=BD$ be the child identities, already available by induction. Derive $EC+GB$ by adding $C(E+AB)$ and $B(G+AC)$. Then add $D(EC+GB)$, $E(F+CD)$ and $G(H+BD)$ to get $EF+GH$. The two cubic terms in the first step cancel before the next multiplication. All these operations split into binary additions and multiplications by affine forms.
3. A column interval product equals the affine phase for its summed exponent. Prove this from the children using the single-bit identity above. In a row there are at most three nonidentity cells. A product of two named factors can be replaced by their quadratic definition even when multiplied by the third affine factor. Thus the row expands through degree three. With $c'=1+\omega^{\lambda_i}$, the ungrouped product is $1+c'(x+y+z)+(c')^2(xy+xz+yz)+(c')^3xyz$. Pair exclusions, one further multiplication and the linear row yield the claimed constant. Repeated positions group by the same single-bit identity.
4. Combine the known row products up one tree and the column products up the other, using the two factorizations. The same two root bits represent two different constants. A coordinate gives 1 as a derived zero row.

The definitions in `compile_mod3` use the fixed input order. Other balanced orders also work. The proof shows why the ordinary cubic search on the extended equations suffices, even without supplying the order of deductions.

### How much information can a name carry?

Suppose the original system requires degree $D$ and every named value, expressed as a Boolean function of original variables by expanding definitions, has degree at most $b\ge1$. Any cubic proof with these names gives an original proof of degree at most $3b$. Substitute all definitions. Definition axioms become zero. A multiplication has a parent of degree at most $2b$ after substitution. Expand the multiplier into monomials of degree at most $b$ and multiply one bit at a time. This proves the claim regardless of how many terms the expansion takes. In particular, quadratic definitions of depth $k$ give $D\le3\cdot2^k$.

Apply this to the [project's ternary flow triples](factored_lower_bound.md#6-transfer-to-the-actual-exact-one-input). Their sum equations contradict each other modulo three. The disjoint-sum and complement triples imply that the flags for local words sum to one and their incident symbol sums agree across each edge. Weighting each local word by its divergence gives the prescribed charge, and the edge contributions cancel when summed, contradicting total charge one. The compiler therefore applies without having to recover the flow labels.

Subject to the [earlier character-map argument](factored_lower_bound.md#3-a-map-killing-all-low-degree-consequences), on the side-$m$ torus the original binary degree exceeds $\lfloor m^2/36\rfloor$. The affine substitution there preserves degree and the character map respects Boolean reduction. Thus some named function in **any** such cubic proof needs original degree $\Omega(m^2)$, and logarithmic definition depth is necessary. The compiler attains logarithmic depth since the input size is polynomial in $m$. This claim relies on that earlier internal proof, independently of the routing calculation.

## 5. A universal limit already in the project

The natural proposal to run unextended cubic closure and add the definitions above whenever the modulo-three equations contradict is **incomplete**. The [two-network construction](combined_construction.md#1-the-inner-system) already supplies the reason. Here is a direct version using the two-dimensional torus in the [earlier degree argument](uniqueness.md).

Take binary and ternary flows with demands $(1-s)b$ and $sb$ respectively, where $s$ is a shared bit and $b$ has charge one at the origin. Use exactly-one flags for each edge symbol and each legal tuple at a vertex. Equate the sums for each incident symbol with the edge flags. At the origin include the switch as a tuple coordinate with corresponding sums $s$ and $1-s$. Encode these sums by the same positive triples as above. No setting of the switch works, since one network has nonzero total demand.

* For the **linear** test modulo three set $s=0$, freeze the ternary network to zero flow, and on the active binary network put weight $1/8$ on each of the eight legal tuples of each four-edge star. Each incident symbol has marginal $1/2$. These denominators are invertible modulo three. Assign every auxiliary sum and complement by its linear definition. This solves the linear equations modulo three. The test allows field values that are not Boolean.
* For the **binary** degree test set $s=1$ and freeze the binary network to zero flow. This restriction leaves the charged ternary flow. The [short-character proof](uniqueness.md) rules out degree $d$ for side length greater than $3d$ with $d\ge2$. Each flag or internal sum is a function of one star, each shared edge flag reads the edge, and each local axiom holds whenever its star obeys its demand. Those are precisely the hypotheses used by the character proof. A low-degree proof before restriction would give one afterward.

The tests can thus be inconclusive on the same impossible instance for opposite reasons. Pinning this visible switch and testing both branches would expose the contradiction. This is a limit on the two specified tests, with no claim about all procedures that exchange deductions, introduce other names or branch.

**Consequence for the universal proof.** We now know how to discover the short explanations behind the width example and how to construct some genuinely high-degree names from the input. Neither a fixed degree in the original variables nor this particular rule for generating names suffices universally. A general proposal for naming intermediate functions must account for both their construction cost and their ability to express relations of high original degree. The proofs here establish neither P = NP nor P = BQP.

## 6. Reproduction

From `research/bqp-cancellation-geometry` run the following commands with assertions enabled.

```sh
python -B -m sudoku.cubic_proofs_checks
python -B -m sudoku.selector_width_checks
python -B -m sudoku.global_elimination_checks
python -B -m sudoku.rank_selection_checks
```

The new checks replay cubic derivations on the routed pin, AND and OR examples with 981, 40,769 and 42,412 retained lines. These are search traces, not minimum lengths. They also test a mixed coordinate system, a multi-gate circuit, support paths through tree height four and 240 comparisons with independent batch elimination. Of 1,024 three-bit systems, 1,001 are impossible and 993 admit the modulo-three translation. Unextended cubic closure already handles all 1,001 small contradictions. The checks separately verify the rectangle identity with unconstrained field inputs, the local row identities and the root on two larger grids. The finite runs are implementation checks. The asymptotic arguments require independent review.
