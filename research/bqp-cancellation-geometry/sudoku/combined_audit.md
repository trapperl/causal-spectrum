# Audit of the combined lower bound

13 December 2026 · [Claim under review](combined_bound.md) · [Construction](combined_construction.md) · [Algebra](combined_algebra.md) · [Targeted checks](combined_audit_checks.py)

**Verdict.** The lower-bound argument survives this internal audit with a repair to how it tracks shared inputs. I found no counterexample to the theorem for the stated rules. It remains a research draft. This is a recheck of the original argument (source revision `c8c88752da`), without independent peer review or formal verification.

The conclusion concerns a proof system on existing placement coordinates. There is no simulation here of all the programs in the project. In particular the [short parity proof](combined_bound.md#4-a-short-proof-outside-the-rules) still works when supplied with the construction map and permission to introduce the required variables and pass their relations between fields.

## 1. A missing justification and its repair

A shared bit can have the right numerical value while the star chosen to read it violates its own equation. The previous argument observed that only one inner bit determines a raw share, then relied on an entire legal owner view. The first fact alone does not guarantee the second.

**Small diagnostic.** The four terms in $(a_0+a_1)(b_0+b_1)$ are the demands of a binary four-vertex clique. Use shares $(0,1)$ for each input, root the residual tree at the last term and set every edge to zero. The first three stars are legal. The last star has demand one and divergence zero. Its shared input $a_1=1$ agrees perfectly with the other occurrence. This refutes the inference from the correctness of the share to legality of this chosen completion of its star. It does not refute support of the share by a different view.

**Repair.** Fix an owner for every placement. If it reads a share, choose an occurrence that actually reads it. For support proofs keep the entire inner triple of that occurrence, even if two of its three arguments are irrelevant to the placement value. A triple's three bit owners and its relation vertex occupy at most four torus vertices. Choose one fixed outer refinement $V$ and one deterministic completion convention for the whole formula. Under that convention a placement is a Boolean function of the ordered three bits of its owner triple.

Wherever the proof identifies variables, use the pair consisting of the **triple identity and its three-input truth table**. This gives at most $256|J|+2$ variable names for $|J|$ inner triples and two constant values. Two equal functions at different triples need not be identified. Even after deleting a duplicate literal, the surviving name still certifies the same triple. Its validity supplies the local equations for *every* original occurrence with that name. See [the revised algebra argument](combined_algebra.md#1-a-substitution-with-few-different-functions).

## 2. Does a selected view have enough room?

Let $P$ record the positive branch assumptions and provisional test pins. Let $Q$ be a further assignment requested by the signed-table test. These are two different stages of conditioning.

| Check | Maximum scope needed | Budget |
|---|---:|---:|
| Branch choices plus provisional tuple | $m+m=2m$ | $2m$ |
| Real table after conditioning on $P$ | $2m+6m=8m$ | $12m$ |
| One factor in a conditioned Gram matrix, including $P$ and any additional event | $2m+3m=5m$ | $6m$ |
| Three character covers in the unconditioned Gram argument | $18m$ | Each clique has at least $40m+1$ vertices |
| Complete view $V$ for $P,Q$ | $3m$ owners, reading at most $6m$ shares per secret | $40m+1$ shares |
| A signed-table entry together with $V$ | $3m+3m=6m$ stars | $12m$ |
| Inner sites for $3m$ requested placements | $12m$ | Strictly below $m^2/6$ for $m>72$ |
| One original clause in the algebra argument together with its refinement of $P$ | $m+2m=3m$ stars | $12m$ |

The Gram construction needs a short anchor in each **represented** coset. An arbitrary long anchor would not justify the three-cover estimate. The revised notes make that choice explicit. The overlap of three covers leaves an exterior vertex in each outer clique. For the inner character argument the three-cover union has size at most $3ad\le m^2/12$ for $a=4$ and $d=\lfloor m^2/(36a)\rfloor$, so the torus majority argument applies. We need $d\ge m$ as well, which holds for all sufficiently large $m$.

For the power-of-two denominator, conditioning on a coarse event may change the denominator. The argument conditions instead on a complete positive view of the relevant stars. Its fixed edges and shares satisfy those rows, and each newly observed row has its own free edge to the remaining exterior. For the power-of-three denominator, select a single spare share per secret once for the refinement and solve the fixed residual trees. Validity of every *requested owner triple* guarantees that the roots for the observed cliques hold. Unobserved cliques need only keep the rows fixed in $V$. Shared values agree, so every nonzero entry of this second family has positive conditional support. Clearing denominators and using the same Bézout coefficients on all scopes preserves zero entries and marginalization.

## 3. Does feedback invalidate the witness?

Consider a ban already known to have violation probability zero conditional on the current retained assignment. On any further positive restriction within the budget, the numerator of the new violation probability is still zero by nonnegativity and marginalization. This is checked one ban at a time. It never requires forming the union of the supports of all earlier bans or a distribution on full grids.

If the next proposed ban excluded a positive tuple, pinning it would still admit the tables in section 2. For the PCR call under those same pins, fix one refinement $V$ for the entire call. Each earlier clause has width at most $m$ so its own observed owners can be joined to this fixed $V$. The same interpretation therefore works for arbitrarily many clauses simultaneously, although the local probability witnesses for them can live on different scopes. Neither test can make the first positive exclusion cheaply. This justifies the induction with adaptive tests and with arbitrarily many probability-one path units.

The branching argument counts leaves of a tree. It does not count distinct nodes of an arbitrary shared search graph. The latter would need a separate proof. The plain exact-cover cache has such a separate argument by conversion to resolution.

## 4. Does identification preserve a short proof?

Renaming applies a homomorphism between formal polynomial rings. It sends each formal literal variable to one variable and its mate to the mate. Products remain monomials before collecting like terms. A multiplication step remains multiplication by a single variable. The truth tables are used to choose names and later to evaluate the degree obstruction. Substituting expanded truth-table polynomials into a large proof at this stage would be unjustified.

We only need the renamed images of the input axioms actually used. A repeated factor can be restored from a shortened clause by variable multiplication. A tautological clause product follows from $x\bar x=x(x+\bar x-1)-(x^2-x)$ and further variable multiplications. Both repairs cost $O(m+1)$ monomial occurrences per used input clause. Thus the renamed proof has size $S'\le O((m+1)(S+1))$ and the renamed input has width at most $m$ on $O(m^3)$ variables.

In the degree argument the proof field can have characteristic two. The ternary network is then active and the required cube root of unity may lie in an extension field. A proof over the smaller field still works over the extension. In every other characteristic the binary network suffices. For a nonzero premiss, formal multiplication by one variable increases ordinary degree by one. For each Fourier character of that variable the labels of the premiss shift by the same amount. Label differences are unchanged, and enlarging their covers preserves normalization on the smaller remaining majority component. Cancellation therefore persists in each translated coset. This check uses the stated formal PCR rules.

## 5. Direct size check with field-independent constants

The [published PCR statement, pp. 2 and 4](https://jakobnordstrom.se/docs/publications/TradeoffsSizeDegreePC_ITCS20.pdf) uses the same expanded monomial count and inference rules. Here is a direct restriction argument sufficient for our parameters. It makes the dependence on clause width and the choice of field explicit.

Take a PCR proof of size $S'\ge1$ over $n$ Boolean variables, with input width $k$. Fix $1\le b\le n$. Count occurrences of monomials mentioning at least $b$ distinct Boolean variables, identifying a literal and its mate for this count only. Call this number $T$. A Boolean restriction cannot increase $T$.

* If $T=0$, reduce each monomial to a product of distinct nonopposite literals, or to zero if opposite literals occur. One can simulate the reduced lines at degree at most $\max(k,b+1,2)$. Linear combinations commute with this reduction. In a multiplication step multiply the reduced premiss by the literal, then remove a repeated factor by a Boolean axiom or a complementary pair by the identity in section 4, multiplied by the remaining factors. Each intermediate product has degree at most $b+1$. This simulation has no required size bound.
* If $T>0$, some formal literal occurs in at least $bT/(2n)$ counted monomials. Set that formal variable to zero and its mate to one. This kills those occurrences. Setting it to one and its mate to zero need not make similar progress. Both restrictions give PCR proofs of the restricted inputs after dropping trivial zero lines, since multiplication restricts to multiplication, identity or zero.
* Process the zero branch first. From its degree-$D_0$ refutation derive that the mate is zero by multiplying every line by the mate. A restricted clause used there came from a clause containing the mate or from an unaffected clause. These give exactly the needed lifted axioms, directly or with one multiplication. The lifted Boolean axioms use degree at most three. The final line is the mate. The complement equation now gives the chosen variable equal to one. Recover the other branch's restricted input clauses by multiplying this unit equation by their remaining factors and subtracting from the originals. This costs degree at most $\max(k,2)$. Run the second proof unchanged. Thus the combined degree is at most $\max(D_0+1,D_1,k,3)$.

Each recursion path loses a variable on either branch. Only zero branches charge one extra degree. Using the original $n$ throughout, each charged step reduces $T$ by a factor at most $1-b/(2n)$. After more than $(2n/b)\log S'$ charged steps the count is below one. This gives the bound

$$
D\le \max(k,b+1,3)+1+\left\lfloor \frac{2n}{b}\log S'\right\rfloor .
$$

Apply this to the renamed formula with $k\le m$ and degree lower bound $D>d=\lfloor m^2/(36a)\rfloor$. If $n<\lfloor d/2\rfloor$, no monomial can have that many distinct variables and the base case already contradicts the degree bound. Otherwise take $b=\lfloor d/2\rfloor$. The required gap above the base case is $\Omega(m^2)$, and $2n/b=O(m)$. Therefore $\log S'=\Omega(m)$ and the polynomial overhead in section 4 gives $\log(S+1)=\Omega(m)$. This derivation uses no bound on the number of available unused clauses and no coefficient-size assumption.

## 6. Reproducible checks and limits

From the parent research folder, run the following with assertions enabled.

~~~sh
python -m sudoku.combined_audit_checks
python -m sudoku.combined_checks
python -m sudoku.masked_checks
python -m sudoku.shared_family_checks
python -m sudoku.frozen_cost_checks
~~~

The new replay found 128 small assignments with consistent shared data and only the left residual owner defective. It checked 3,200 choices satisfying the observed owner conditions, 468 renaming identities and repairs involving 18 duplicate and 18 tautological clauses across three fields. On one six-edge star, the Fourier test annihilated all 32 invalid binary points and 486 invalid ternary points while retaining all 32 and 243 valid points, respectively. These local tests check signs and cancellations, not the large-torus degree theorem.

The [earlier checks](combined_bound.md#what-was-checked) also passed. The optional padding argument uses the six orderings and affine suffix pruning in [trellis.py](trellis.py) and the default dispatch and first-minimum tie rule in [complete.py](complete.py). The frozen replay matched the 57 source hashes and all 16 predicted search counts. Its compact control for the size-26 array reached 4,096 keys and returned unknown. The control uses the earlier small impossible suffix. The replacement suffix in the combined proof works because its integer singleton moments give an odd subset per group after reduction modulo two. Those parities suffice for the affine pruning test even though no grid exists. No full padded asymptotic board was run. The finite tests do not prove the asymptotic lower bound or independently validate the entire composition. The weakest inference to avoid is transferring the conclusion to a solver that is allowed to invent new parity coordinates or share arbitrarily large relations. Those operations are specifically excluded.
