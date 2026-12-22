# Discovering groups that become equations

[Discovery and checker](tight.py) · [Modular certificates](divisor.py) · [Generator](tight_family.py) · [Tests](tight_checks.py) · [Results](tight_checks.log) · [Saved certificate](tight_proof.json)

**Proof draft.** When a solver stalls, the useful information may be that every place in a group must be used. For instance, nine requests that each consume three distinct resources need at least 27 uses. If only 27 mutually exclusive groups supply them, **every group must supply one**. Each upper bound becomes an equality. Those equalities can contradict each other even though the total count fits perfectly.

The new pass discovers candidate groups from pair conflicts and uses a matching calculation to find which requests must be considered together. It then hands the resulting equations to modular elimination. We prove a discovery guarantee for a specified class of groups, a family of ordinary Sudoku instances on which this works, and a limit of the rule. The statements concern these particular methods. We make no claim of priority or universal progress.

## 1. Returning to the earlier obstruction

The [previous 39-port example](path_laws.md#3-what-exchange-can-and-cannot-guarantee) encoded an off switch or a three-coloring of four mutually adjacent vertices. The stored count factors do not identify vertices, colors or the switch. The same mathematical obstruction occurred earlier with [four requests for three resources](capacity.md). Once the long rows are recovered, the earlier whole-list counting rule already solves this case.

Here is how the new pass gets there automatically.

1. After count propagation and integer projection reach a fixed point, take [representative paths](path_laws.py) through each count calculation. Ignore positions with only one permitted label. For a factor with binary remaining positions, propose a signed exactly-one equation. In a complete one-hot relation on three or more bits, the winning label is the rarer value in each column. For a two-bit relation use opposite tests on one row.
2. Check the proposed sum on every representative. The [integer affine identity](path_laws.md#1-representative-paths) extends it to every accepted path. For a complete one-hot table every distinct winning row must appear among the representatives, since omitting one would make its indicator identically zero. For other tables the proposal may fail. Neither sign conventions nor label frequencies are trusted without the sum check.
3. Contract signed two-choice equations and [join complementary single-use literals](capacity.py). The sum equations $A+x=1$ and $B+(1-x)=1$ imply $A+B=1$. Retain the originals for propagation. Try repeated literals in rows of length at least four as an off switch. Removing a proposed switch leaves the corresponding lists of choices.

The earlier exchange fixed zero of the 39 ports on the first shuffled instance. The revised procedure fixed all 39 on ten permutations of unnamed columns and factors. This is a connection between two earlier tools. The larger examples below require a different argument.

## 2. Which subsets have to be considered together?

Let $R_i$ be disjoint lists of literals. In the active case exactly one item in each list is true. This follows either from mandatory rows or from equations $o+\sum_{x\in R_i}x=1$ with the same off literal $o$. A negative literal denotes a complement. Let $\mathcal C$ be any verified collection of groups of pairwise incompatible choices, possibly overlapping. Each group has capacity one.

For each choice $x$ let $h_x$ count the groups containing it. Define the demand of a list and the resources touching a subset of lists by

$$
d_i=\min_{x\in R_i} h_x,\qquad
N(S)=\{C\in\mathcal C:C\cap\bigcup_{i\in S}R_i\ne\varnothing\}.
$$

In any active solution,

$$
\sum_{i\in S}d_i
\ \le\ \sum_{i\in S}\sum_{x\in R_i}h_x x
\ \le\ |N(S)|.
$$

If the first quantity exceeds the last, activation is impossible. If they agree, every touching group contains exactly one true **selected-list** member. For each such group learn the equation

$$
o+\sum_{x\in C\cap\bigcup_{i\in S}R_i}x=1
$$

with the off term omitted for mandatory lists. Also discard any choice in a selected list whose $h_x>d_i$. In the off case every alternative is already false. This justifies both deductions. A verifier only needs the selected rows, the restricted groups with multiplicity, and the original pair exclusions. It recomputes both sides of the inequality.

### Matching theorem

**For a fixed list family and a fixed verified resource collection**, one polynomial matching computation finds a deficient subset if one exists. Otherwise it finds the union of all tight subsets among positive-demand lists. The algorithm does not enumerate subsets.

Make $d_i$ identical copies of list $i$ on the left. Connect each copy to all the resources meeting $R_i$ on the right. Use augmenting paths as in the [earlier band solver](bands.py), allowing unequal side sizes and missing edges.

* If augmentation fails, the reached left vertices have fewer neighbors than their number. Every reached right vertex was matched to another reached left vertex, and the search also contains the unmatched root. Adding any omitted copies of a reached list cannot raise the neighbor count. This gives a deficient set of whole lists.
* If all left vertices are matched, every left subset has enough neighbors. Starting at unused right vertices, mark each adjacent left vertex and then its matched right vertex, until stable. The unmarked left vertices see exactly their own matched resources. Otherwise a spare resource or the match of a marked vertex would have marked them. They are tight.
* Any tight left set uses all its neighbors under that matching. No marking path can enter it, by induction from the unused resources. Thus the unmarked set contains every tight subset. Copies of a list have identical neighbors and stay together.

The matching is a relaxation. It may give different resources to copies in a way no single option realizes. Only the inequality or equality certificate is used to infer facts. The guarantee covers all subsets for the supplied resource collection, not every possible way of inventing resources. The implementation skips lists with zero demand and can return no useful equation.

**Example with a hidden subset.** Five lists each offer the same four resources. Three additional lists each offer six, sharing one of the original four. In total there are eight requests and nine resources. Counting the entire collection misses the shortage. Matching selects five requests and four resources. On the scrambled compressed Sudoku, the resulting single deduction and propagation filled all 6,334 blanks.

## 3. Where the resource groups come from

On the list choices build the graph of verified conflicts **between different lists**. For each edge take its endpoints and all common neighbors. Try this set and the subset of vertices having at least $r-1$ neighbors inside it, where $r$ is the number of lists. Check pairwise exclusion explicitly before admitting either set. Try the resulting collections filtered by every distinct minimum size. These are search heuristics outside the following guarantee.

**Recovery lemma.** Suppose the graph is the union of size-$r$ cliques, distinct cliques meet in at most one vertex, and each vertex belongs to at most $d$ cliques. If

$$
r>(d-1)^2+d,
$$

the procedure recovers exactly the generating cliques.

An edge has one generating clique $C$. Its common-neighbor set with endpoints includes all of $C$. Every outsider there meets the two endpoints through two other cliques, so there are at most $(d-1)^2$ outsiders. Each outsider touches at most $d$ members of $C$, since none of its cliques can meet $C$ twice. Its internal degree is therefore at most $(d-1)^2-1+d<r-1$. Every member of $C$ has at least $r-1$ neighbors. The degree filter returns $C$ exactly. A set containing an outsider cannot itself be a clique. Every generating clique occurs on some edge.

Only polynomially many candidate groups, copies and thresholds arise. The checker accepts no suggestion merely because a neighborhood looks similar. A missed group can cost a deduction.

## 4. A family with no shortage and a hidden modulus

For any prime $p$ and $a\ge2$ take $n=p^a$. Index the $n$ requests by $i$ modulo $n$. Each has $n$ possible choices $j$. Choice $(i,j)$ uses one resource in each of $p$ directions, with labels

$$
(c,j+ci\bmod n),\qquad 0\le c<p.
$$

The input contains one guarded exactly-one row per request and one private-slack exactly-one triple for each pair of choices in distinct requests sharing a resource. The [generator](tight_family.py) splits long rows into triples using uniquely forced carries. It then uses the [standard Sudoku compiler](uniqueness.md#4-from-exactly-one-groups-to-a-sudoku) with the known off assignment to make clues. The solving pass receives no $p$, slopes, resource labels or solution. In the compressed strip the [same binary wiring and joins](capacity.md) recover the original signed lists and conflict triples. The off literal occurs in every list. Every choice occurs in enough conflict triples to prevent its being mistaken for a single-use carry. The auxiliary coloring is unique given the choices.

Two different slopes differ by a unit modulo $n$, so their resource cliques meet in exactly one event. Cliques of the same slope are disjoint. Each clique has one choice in every request. The recovery lemma applies with $r=n,d=p$ since $p^2>(p-1)^2+p$. There are $pn$ recovered cliques and each choice meets $p$ of them. Even one list touches all $pn$ cliques. Every proper nonempty subset has a surplus, and the full set is tight.

Write $t=1-o$ and let $x_{ij}$ be choice indicators. Tightness gives the following **new equations** in addition to the request sums.

$$
\sum_j x_{ij}=t,\qquad
\sum_{j+ci=k\bmod n} x_{ij}=t\quad(0\le c<p,\ 0\le k<n).
$$

The original linear equations with the switch active admit an integer solution by choosing arbitrary options independently and allowing negative slacks. Even after learning the new equations the fractional setting $x_{ij}=1/n$ works at $t=1$. The obstruction requires using integrality with the new equations.

### Exact integer projection

**Claim.** The possible values of $t$ in the signed integer system are precisely $p\mathbb Z$.

Take the weighted sum of the resource equations of slope $c$ with label weights $k^{p-1}$ modulo $n$. The result

$$
\sum_{ij}(j+ci)^{p-1}x_{ij}\equiv t\sum_{k=0}^{n-1}k^{p-1}\pmod n
$$

has a right side independent of $c$. Take the $(p-1)$st forward difference in $c$ using the $p$ available slopes. Each difference reduces a polynomial's degree by one and multiplies its leading coefficient by the old degree. Using the request sums gives

$$
0\equiv (p-1)!\ t\sum_{i=0}^{n-1}i^{p-1}\pmod n.
$$

The power sum is divisible by $p^{a-1}$ but not $p^a$. For $p=2$ it is $n(n-1)/2$. For odd $p$ the sum modulo $p$ is $-1$, since multiplying all nonzero residues by a nonzero residue permutes them, so each nonzero residue has $(p-1)$st power one. Lifting from $p^{b-1}$ to $p^b$ for $b\ge2$, expand $(i+up^{b-1})^{p-1}$ for $0\le u<p$. Terms of degree at least two in the shift vanish modulo $p^b$, and the linear terms sum to zero there since $p$ divides $\sum u$. Thus the sum at each lift is $p$ times its predecessor modulo $p^b$. The factorial is a unit, forcing $p\mid t$.

For the reverse inclusion take all $p$ choices $j=pi+u$ in each row for $0\le u<p$. In slope zero every label occurs $p$ times. At other slopes $p+c$ is invertible, so each shift hits every label once. This realizes $t=p$. Scale by any integer and set $o=1-t$. Private slacks and split carries extend by their defining equations. This proves the exact projection. Only zero survives the Boolean domain of $t$. The off assignment therefore gives the unique completion.

### Why every smaller modulus misses the contradiction

The integer period is $p$, yet testing these linear equations at $t=1$ modulo $p$ alone misses it. In fact, for $m\ge2$ the request and learned resource equations at $t=1$ are inconsistent modulo $m$ **if and only if $n\mid m$**. This statement concerns simultaneous solvability of these linear equalities with arbitrary residue values. It does not give a lower bound on algorithms that reason about Boolean values or add other equations.

The forward-difference proof refutes activation modulo $n$, hence also modulo any multiple. For the other direction it suffices to solve modulo each prime power dividing $m$ and combine the entries by the Chinese remainder theorem. For primes other than $p$, divide the $t=p$ witness by the unit $p$. It remains to treat $p^b$ with $1\le b<a$.

Over residues modulo $p^b$, a system $Ax=\mathbf1$ has a solution if every linear combination of its rows annihilating the left side also annihilates the right side. To see sufficiency, use a nonzero matrix entry of least $p$-adic valuation as pivot, scale by a unit to a power of $p$, and clear its row and column since it divides every entry. Iterate on the remaining submatrix. A zero row with nonzero right side or a diagonal equation $p^e z=r$ with $p^e\nmid r$ yields a contradictory row combination, in the latter case by multiplying by $p^{b-e}$. Otherwise solve the diagonal system. The invertible row and column operations preserve this criterion.

A row combination annihilating the left side is a collection of weight functions on labels satisfying

$$
f_\infty(i)+\sum_{c=0}^{p-1} f_c(j+ci)=0
$$

at every $(i,j)$, with values modulo $p^b$. Arguments are still labels modulo $n$. Fix any one label map $L$ from $i,j+ci$. For each of the $p$ other maps $M$ choose a translation vector $v$ satisfying $M(v)=0$ and $L(v)=1$ modulo $n$. This is possible by the same invertible determinants used in the clique proof. Apply the $p$ commuting differences along these vectors. Each other term vanishes and the chosen function satisfies $\Delta^p f_L=0$ with unit steps in its label.

Writing the shift as $1+\Delta$ and expanding its $k$th power gives

$$
f_L(k)=\sum_{u=0}^{p-1}\binom{k}{u}\Delta^u f_L(0).
$$

Summing over labels replaces $\binom{k}{u}$ by $\binom n{u+1}$. Every one of these coefficients is divisible by $p^{a-1}$, using $v\binom nv=n\binom{n-1}{v-1}$ for $1\le v\le p$. Thus each function sums to zero modulo $p^b$. The combination annihilates the right side too. This proves the claim.

### Choosing and checking the modulus

The implementation tries the number of selected demand rows as its modulus. It needs no primality test, factorization, dimension or known slopes. That choice is guaranteed on the family above. On other systems a miss is inconclusive.

[The checker](divisor.py) treats a signed exactly-one row as a linear polynomial with the constant moved to the left. Eliminate variables in order, recording how to write every new row as a combination of the inputs. In a column with current pivot $h$ and new coefficient $u$, clear $u$ directly if $h\mid u$. Otherwise use Bézout coefficients $sh+tu=d=\gcd(h,u)$ to replace the two rows by the combinations with coefficients $(s,t)$ and $(-u/d,h/d)$. This matrix has determinant one. An unused pivot starts as the modulus times the unit vector, a zero row modulo that modulus. All coefficients are reduced modulo the modulus after each operation.

A zero variable part and a nonzero constant give a checkable contradiction. For completeness of this elimination test, every stored pivot $h$ divides the modulus $m$. After processing a row the multiple $m/h$ of each pivot is generated by later rows, including the implicit zero rows. Initially this is trivial. At a pivot change to $d$ the old pivot equals $h/d$ times the new pivot minus $t$ times the cleared row. Multiplying by $m/h$ proves the invariant for the new pivot. Thus any row combination with vanishing variable part can be cleared from left to right by moving these multiples to later columns. If no nonzero constant appears, no contradictory combination exists. In particular the algorithm will find the contradiction proved above. Each new row passes through at most the number of variables in pivot steps. Coefficients stay bounded modulo $m$, and elementary integer operations cost polynomial bit time. This avoids the large intermediate integers encountered when trying the project's unbounded integer parameterization on the order-25 example.

The matching and modular witnesses are checked separately. The [stored example](tight_proof.json) uses indices after the fixed scramble and sign contraction. Replay reconstructs the conflicts and demands and verifies a nonzero constant directly, without rerunning matching or modular search.

## 5. A genuine stopping point

Take a five-cycle with original vertices $v_i$, add copies $u_i$ adjacent to the two original neighbors of $v_i$, then add an apex adjacent to all copies. There are 11 vertices and 20 edges. The graph has no triangles. It cannot be colored with three colors. In such a coloring name the apex color blue. The copies cannot be blue. Replace each blue original's color by its copy's color. No two changed originals are adjacent, and each new color avoids the original's neighbors. That would two-color a five-cycle, impossible by alternation.

Give each vertex a guarded request for one of three colors, forbidding the same color at both ends of each edge by private-slack triples. The off solution is unique. After restoring the request lists, the cross-list conflict graph consists of three copies of the triangle-free graph. Its only nontrivial cliques are edges. In the collection of all edges, a list's minimum demand equals the degree of its vertex. For a nonempty subset with $I$ internal and $B$ boundary edges in the original graph, demand is $2I+B$, whereas $3(I+B)$ groups touch the subset. The inequality is always strict. This rule learns nothing. The checker confirms the stall and verifies the coloring obstruction by enumeration. This is a limit of the specific grouping procedure, not a claim about all methods in the repository.

The recoloring argument suggests the next question. Can a solver discover which choices can replace other choices while preserving conflicts with their neighbors, and use those replacements to reduce the number of available colors? That would connect the grouping method with [earlier transformations](transforms.md).

## 6. Scope and reproduction

The [log](tight_checks.log) includes the following checks.

* All subsets were used as an oracle for 8,192 small matching inputs. Residues were enumerated on 300 small modular systems. At orders 4, 8, 9 and 16 the checker also tests every modulus from 2 through twice the order plus one against the predicted cutoff. The signed list tests retained all 1,516 active witnesses and all 160 off witnesses.
* At order nine with three directions the previous count exchange fixed zero of 1,180 Boolean ports. Enabling the new fallback fixed them all. An order-five control with two directions retained all 156 undecided ports. At the signed equation level the order-25 test found 125 groups and recovered all 39,276 Boolean values. These sizes are not counts of grid cells.
* A separate end-to-end order-nine trial recovered all 61,087 missing digits in a compressed Sudoku strip after independent permutations of rows, columns and symbols. The old whole-list shortage check found no deduction. The full padded grid was never materialized.
* The optional ordinary-grid pass uses closed pair conflicts and also tries packs of cell lists sharing a requirement. It repeats while placements or pairs disappear. It preserved every completion on 400 small tests. On the 57 archived 9×9 puzzles pair closure solved 56. The new pass made no additional deletion there.

Run from the parent research directory with assertions enabled. Use the optional flag --write on the first command only to regenerate the certificate.

~~~sh
python -S -m sudoku.tight_checks
python -S -m sudoku.conditional --tight < grid.json
~~~

In Python use census.exchange(factors, domains, tight=True) for the count fallback and balance.strip(*args, deduce=tight.deductions) for the signed strip. The earlier solver defaults are unchanged.
