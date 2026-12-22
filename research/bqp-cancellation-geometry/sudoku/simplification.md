# Which kinds of simplification can be universal?

[Construction and solver](matching_projection.py) · [Independent checks](matching_projection_checks.py) · [Results](matching_projection_checks.log) · [Earlier progress criterion](conditional.md)

We can rule out a whole approach without testing another succession of puzzle types. On generalized Sudoku, polynomially many positive Boolean deductions cannot guarantee even **one fresh safe deletion whenever an impossible option remains**, if the rules must work on all feasible candidate lists. This holds even if the rules are redesigned for each board size. The proof uses a lower bound for matching and a direct encoding into ordinary clues.

The restriction to positive Boolean computation matters. On the same examples our existing matching algorithm solves the entire puzzle in polynomial time. There is no lower bound here on general Sudoku algorithms.

## 1. The common mathematical operation

Let $S$ be the set of completions of the current state. Choose a question $p$ about a completion, such as the colors used by a group, a vector of counts, or the placements of one digit. Denote by $p(S)$ the answers that actually occur. Try to compute two sets satisfying

$$
L \subseteq p(S) \subseteq U.
$$

* A proof of necessity gives an upper bound $U$. If an answer is outside $U$, it can be discarded. If $U$ is empty, the state is impossible.
* A construction gives a lower bound $L$. For each answer used from $L$, we need a way to build a valid completion. For a region of a puzzle the construction must respect its specified exterior.
* If every answer in $U$ has a verified extension, we can replace the original problem by $U$ exactly. A map $r$ with $p(r(y))=y$ for every $y\in U$ proves this. The operation $r p$ on completions is idempotent because $r p r p=r p$. It can merge exponentially many solutions.

The same statements apply to a relation between original and reduced witnesses if a unique forward map is inconvenient. For finding one solution, even the right inverse condition can be weakened. It suffices to send every original witness to some reduced witness and lift every reduced witness to some original witness. The two translations need not undo each other.

| Existing operation | Information it provides | What must still be checked |
|---|---|---|
| [Nonlinear products](solving.md) and [integer laws](path_laws.md) | A solution obeys lifted equations and congruences | A projected integer point may have no Boolean realization |
| [Counts](global_counts.md) and [sets](relations.md) | Capacity bounds and necessary relations | Simultaneous attainment or a verified construction |
| [Coordinate changes](rotation.md) and [shared states](complete.md) | Exact representations where the inverse or sufficiency of the recorded state is proved | The representation and computation must stay small |
| [Regional transformations](phases.md) | Extension from retained boundary values | Every retained interaction with the exterior |
| [Conditional repairs](conditional.md) | A witness using a deleted option can be replaced by a surviving witness | The repair can depend on which alternatives remain |

**Composition.** Upper bounds compose by sound implication. Witness translations compose forward and lift in reverse order. For exact changes $p_1,p_2$ with sections $r_1,r_2$, the section is $r_1 r_2$. This follows directly from $p_2 p_1 r_1 r_2=I$. A chain of upper bounds alone gives no lift.

This is a common specification of the tools. It does not supply an efficient way to find a useful $p$. The identity always works and saves nothing. A constant map on a solvable puzzle has a one-element image, but computing its section already requires finding a solution. A progress measure must charge discovery, the reduced solver and reconstruction.

## 2. One fixed cell is a sufficient target

Call a candidate **supported** if some completion uses it. Suppose a polynomial-time procedure answers this one question on every *solvable* puzzle of each side $N$, for a predetermined cell and digit. The procedure is allowed arbitrary answers on impossible puzzles but must run within the time bound.

This would solve generalized Sudoku. Row permutations inside bands and permutations of bands can move any row to the designated row. The same holds for columns and stacks. Rename symbols to move any desired digit to the designated digit. At each blank, ask about its possible digits and commit to the first supported one. On solvable inputs feasibility is preserved inductively. After at most $N^3$ calls, verify the completed grid against all original clues. Reject on failure. No impossible input can pass verification. Conversely an ordinary decision algorithm can answer support by adding a clue.

This provides a sufficient mathematical target. It does **not** say that a solver looking for one witness needs to compute all supports simultaneously.

## 3. A limit on accumulating positive deductions

Use input bits for present clues, or for placements already forbidden. By **positive** we mean circuits using AND, OR and constants on those bits. A rule may depend on any number of distant facts. Polynomially many explicitly grounded positive rules on polynomially many facts can be unrolled into polynomial-size circuits. Each round that changes the closure adds a fact. This includes shared intermediate facts, cyclic implications and size-dependent wiring. An arbitrary subroutine called by a rule must be counted too.

**Theorem A.** For sides $N=4(n+1)^2$, a positive circuit correctly identifying that one designated placement is unsupported on every solvable ordinary Sudoku requires

$$
\exp(\Omega(N^{1/4}))
$$

gates. The designated placement can be fixed in advance by the symmetries above. Even the solvable boards in the construction below suffice. They all have multiple completions, since entirely blank bands allow row swaps.

**Theorem B.** On feasible candidate lists, consider a positive circuit which outputs an updated set of forbidden placements. It must retain existing bans and leave at least one completion. Whenever at least one currently listed placement is unsupported it must add at least one new ban, of its own choosing. No polynomial-size family of such circuits exists.

**Proof of B from A.** First, every supported placement survives. Take any completion $w$ and tighten the lists to its singleton entries. The resulting puzzle has only $w$. No placement in $w$ can be banned there. Since the circuit is monotone in bans, it could not have banned that placement on the original, less restricted puzzle either. Apply this to every $w$.

Now iterate the circuit $N^3$ times. The original solutions are unchanged at every step. If an unsupported option remains, some new ban must occur. After the iterations all unsupported options and only those have been excluded. Ordinary clues initialize the bans by forbidding all alternative digits in their cells, a positive operation. Reading the designated output contradicts A for polynomial-size circuits. Even dividing the lower bound by this polynomial number of iterations leaves the same asymptotic exponential form.

This distinguishes two properties. A solver can make irreversible choices during a run while answering **differently** on a more restricted input. Monotonicity here compares the answers on different inputs. For instance, a repair may discard a supported option only while its alternative remains available. Such a repair need not satisfy the monotonicity assumption. Also, a monotone input-output function may have an efficient algorithm using internally nonmonotone calculations.

## 4. Encoding matching with ordinary clues

Here is a direct proof of A. A balanced bipartite graph $H$ has $m$ vertices on each side, indexed from zero. Set $q=2m$, $N=q^2$ and use ordinary $q$ by $q$ boxes. Only the first band has clues. Write its row as $r$ and column as $jq+c$ with $0\le r,j,c<q$.

1. For $c>0$ fill the cell with $cq+1+((r+j)\bmod q)$.
2. At $c=0$, for $r,j<m$, put $2+((r+j)\bmod m)$ whenever edge $(r,j)$ is **absent**. Leave it blank for a present edge.
3. At $c=0$, put digit 1 at $r=j$ for $m\le r<q$. Leave all other cells blank.

Each missing edge adds one fixed clue. Every resulting clue pattern is locally consistent. At offset zero the first band must form a Latin square of order $q$ on symbols $1,\ldots,q$. The fixed columns already consume the other symbols in every row and box. For the Latin square, each physical row is a row and each stack is a column. The last $m$ rows already place their ones in the last $m$ stacks. The first $m$ rows must therefore place their ones in distinct first-half stacks using edges of $H$. These positions give a perfect matching.

**Every perfect matching lifts.** Write it as a permutation $\pi$ of $0,\ldots,m-1$. Let $A_{ij}=2+((i+j)\bmod m)$ and let $B_{ij}$ depend on $d=(\pi^{-1}(j)-i)\bmod m$, taking value 1 at zero and $m+1+d$ otherwise. These are Latin squares on disjoint alphabets. Start with

$$
\begin{pmatrix} A & B \\ B & A \end{pmatrix}.
$$

For each $j=\pi(i)$ swap the two symbols in the two-by-two subarray on rows $i,m+i$ and columns $j,m+j$. Each affected row and column keeps both symbols. These subarrays are disjoint. This places the ones in the upper left and lower right. Move bottom row $m+i$ to $m+\pi(i)$ to put the lower ones on the prescribed diagonal. Only present edges were changed in the upper left, so all missing-edge clues remain correct.

This fills the band. In band $h$ copy the first band with each stack cyclically shifted by $h$ columns. Each row and box remains legal. Each full column now sees every entry of one first-band box exactly once. This proves the lift with ordinary clues alone.

Thus the positions of a single digit in part of the board have **exactly** the set of perfect matchings as their projection. Our [implementation](matching_projection.py) recognizes this layout, uses the existing [augmenting-path routine](bands.py), and lifts a single matching. It also decides support at any graph position by requiring the corresponding edge. With $H$ complete there are at least $m!$ distinct completions, and the algorithm needs only one matching. Recognition here assumes the displayed layout. Finding arbitrary hidden copies is a separate issue.

## 5. Why the promise of solvability does not remove the lower bound

Start with an arbitrary balanced bipartite graph $G$ on $n+n$ vertices. Add one new vertex on each side and all edges incident to either of them, including their common edge $e$. This gives $H$ with $m=n+1$. Ask whether digit 1 at the position of $e$ is unsupported. That cell is always blank.

* If $G$ has a perfect matching, it extends using $e$. The board is solvable and the queried placement is supported.
* If the maximum matching size is $n-1$, match the two old unmatched vertices to the two new ones. The board is solvable. Using $e$ would require a perfect matching of $G$, so the placement is unsupported.
* If the matching size is smaller, add old edges one at a time until the maximum matching size first reaches $n-1$. This must happen because one new edge increases the maximum by at most one. The larger graph gives a solvable board on which the circuit must report unsupported. Returning to the original graph only **adds** clues. Positivity forces the same output there even though correctness on such an impossible board was never required.

This last step uses the existence of an intermediate graph. The circuit does not have to find it. Substituting constants and missing-edge input bits for the clue bits therefore yields a positive circuit for absence of perfect matching on all graphs. Dualizing the circuit, exchanging AND with OR and swapping constants, gives a positive circuit of the same size for perfect matching on present-edge bits.

[Anup Rao, *Monotone circuit lower bounds from spread matchings*, revision 5, Theorem 1 and Corollary 2](https://eccc.weizmann.ac.il/report/2026/129/revision/5/download/) gives an $\exp(\Omega(\sqrt n))$ gate lower bound even for distinguishing perfect matchings from graphs with no matching of half that size. Perfect matching detection suffices for this distinction. Even if the bipartition is unspecified, take a copy of each vertex on each side and use the symmetric adjacency matrix as the edge bits. For a bipartite input this graph consists of two disjoint copies of the input, so perfect matching is equivalent. One can pad the two sides with a fixed isolated pair joined by an edge to accommodate rounding. Substituting $N=4(n+1)^2$ proves A. The earlier superpolynomial lower bound would suffice for the qualitative conclusion.

The relationship between positive propagation and monotone circuits, including an obstruction for AllDifferent, is established in [Bessiere, Katsirelos, Narodytska and Walsh, *Circuit Complexity and Decompositions of Global Constraints*](https://arxiv.org/abs/0905.3757). The argument here spells out the transfer to ordinary Sudoku clues, the solvability promise, and the one-deletion criterion. No claim of priority is intended.

## 6. A decision about the research direction

The examples separate two strategies on the very same input. For a reusable rule system restricted to positive Boolean deductions, expanding the rule catalogue cannot give polynomial universal progress under Theorem B. The augmenting-path algorithm, on the other hand, changes provisional pairings as it computes. It uses information about both available and occupied choices. Its internal computation lies outside the restricted model even though the final unsupported-placement predicate is monotone in the clues.

A more useful criterion for future work is whether a proposed operation gives a **uniform way to discover and solve a smaller representation and restore a witness**. For each proposal, identify the answer being retained, prove extension or supply a repair, and bound the cost to find the representation. Include the size of any intermediate tables, the number of residual problems and the cost of all lifts. The earlier [progress lemma](conditional.md) supplies a bound when each successful step removes a candidate at polynomial cost. Reversible changes of coordinates alone do not provide that decrease.

The unresolved part is discovery with a worst-case bound. The construction above is an explicit example of an exact projection and of a barrier for one restricted approach to finding consequences. It supplies neither a universal discovery procedure nor a disproof of one.

## Reproduction

Run from the parent directory with assertions enabled.

~~~sh
python -S -m sudoku.matching_projection_checks
~~~

The [log](matching_projection_checks.log) covers all 576 Latin squares of order four, all 873 permutation lifts for graph sides one through six, and all 530 labeled original graphs on sides one through three. The checks compare the matching routine to permutation enumeration, verify every constructed grid against the clues and all units, and check the inclusion argument for the 35 cases outside the promise. Three 484 by 484 boards separately exercise a supported query, an unsupported query on a solvable puzzle and an infeasible puzzle. These checks test the construction. The circuit bound depends on the proof above.
