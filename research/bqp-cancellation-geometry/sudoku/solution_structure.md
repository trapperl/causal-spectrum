# When do all completions reduce to independent binary choices?

[Decision under a promise](hidden_support.md) · [Strip bijection](strip_theorem.md) · [Universal proof status](proof_status.md)

13 December 2026. Mathematical proof draft. The algebraic starting point is standard. The point here is to identify exactly what follows for the **whole solution set of an individual input**, including the cost of recognizing that structure. No priority claim is made.

## Result

A number written in the candidate list and a number that actually occurs in a completed grid are different things. On any completable generalized Sudoku there are exactly two possibilities in the Boolean placement representation.

* Every cell takes at most two values over **all** completions. Then the entire set of completions consists of a fixed part and independent binary choices on disjoint sets of coordinates. There are exactly $2^d$ completions for some integer $d\ge0$.
* Some cell takes at least three values. Every Boolean function of any positive arity that preserves the solution set when applied uniformly at every placement coordinate simply copies one of its input grids.

The first case is easy to use given the actual supports. Deciding whether the first case holds is coNP-complete, even with a completed grid supplied and exponentially many completions in both cases. In fact there is a gap between one binary description and exponentially many that is hard to recognize. Sections 1–4 give proofs. [The companion note](hidden_support.md) distinguishes recognizing this property from solving instances promised to have it.

## 1. Framework

Let $I$ consist of positive Boolean exactly-one groups, with optional fixed bit values. A solution chooses exactly one position in each group. An occurrence repeated in a group counts twice, so a repeated variable in that group cannot be true. Write $S$ for the full solution set. Assume $S$ is nonempty until stated otherwise.

For Sudoku take one bit for every cell-digit pair. The groups concern cells, row-digit pairs, column-digit pairs and box-digit pairs. Fix the given entries. This is an exact representation of all grids. For $T\subseteq S$, a position is supported in $T$ if some member selects it. Write $U(T)$ for the set of supported bit indices.

For $k\ge1$, a Boolean operation $f$ takes $k$ bits and returns one. Apply the **same** $f$ separately in every bit position of $k$ solutions, allowing repeated input solutions. If the output always belongs to $T$ when all inputs belong to $T$, $f$ is called a polymorphism of $T$. A projection has the form $f(x_1,\ldots,x_k)=x_j$ for one fixed $j$ on every input. This is a particular model of combining solutions. The [earlier operation learner](operations.md) tests a different condition on a conflict graph.

## 2. Structural theorem

**Lemma 1.** If $T$ supports at least three positions in any one group, the only polymorphisms of $T$ are projections.

Choose three members $a,b,c$ realizing different winners there. For a subset $A$ of the $k$ input indices put $g(A)=f(\mathbf 1_A)$. Feed $a$ into every slot. At least two positions in the group receive all zeros. Exactly one winner therefore requires $g(\varnothing)=0$ and $g([k])=1$.

Now partition the slots into any three disjoint sets $A,B,C$ covering $[k]$, allowing empty parts. Feed them copies of $a,b,c$ respectively. Every other position in the group receives zeros. Over the ordinary integers,

$$g(A)+g(B)+g(C)=1.$$

Using $A\cup B,\varnothing,C$ as the second partition shows $g(A\cup B)=g(A)+g(B)$ for disjoint sets. Additivity and total mass one imply exactly one singleton $\{j\}$ has value one. Hence $g(A)=1$ precisely when $j\in A$. This determines the value of $f$ on every possible bit pattern, proving the claim.

This is the familiar projection argument for one-in-three SAT. The restriction to three completed witnesses is why it applies to an arbitrary single instance even when its other constraints are complicated.

**Lemma 2.** If at most two positions per group are supported in $S$, then $S$ is described exactly by fixed bits and equations $x_i\oplus x_j=1$.

Set every unsupported bit to zero. This discards no solution. A group with one remaining position forces it to one. A group with two is a complement equation. Conversely satisfying all these reduced equations satisfies every original group. Thus the only operation needed to obtain the equations was removal of the unsupported bits.

In the graph of complement equations each connected component is fixed, or one root bit determines the component and either root value works. An odd cycle or conflicting fixed values would contradict nonemptiness. Unconstrained bits count as single-vertex components. Components share no variables. If $d$ are free, there are $2^d$ solutions. Every original bit is a constant, a free bit or its complement. Given the supported bits, graph traversal constructs this description and a witness in polynomial time.

**Theorem 1.** For a nonempty solution set of the stated exact-one system the following conditions are equivalent.

1. Some Boolean operation other than a projection preserves the set.
2. Every group has at most two supported positions.
3. The solution set has the independent binary description of Lemma 2.
4. The set is closed under ternary majority.
5. The set is closed under ternary XOR.

Lemma 1 gives 1 implies 2. Lemma 2 gives 2 implies 3. Both majority and ternary XOR preserve constants and commute with bit complementation, so 3 gives 4 and 5. Either operation witnesses 1.

**Why checking cells alone suffices in Sudoku.** If each cell uses at most two digits over $S$, the placement-wise majority of any three completed grids chooses one digit per cell. If two cells in a unit chose the same digit, each choice would occur in at least two of the three inputs. Some input would repeat the digit. Thus majority is a legal completion and condition 4 applies. The converse follows because each cell is a group. In particular no extra hypothesis about row or box supports is needed.

A power-of-two count by itself does not imply this structure. Take the four unit vectors of one four-position exact-one group. They have the right count but all four positions are supported.

## 3. Does splitting into many easy descriptions escape Lemma 1?

Call a set of bit indices $U$ admissible if it leaves at most two positions in each group and the solutions $S_U$ obtained by setting every bit outside $U$ to zero are nonempty. We can require $U=U(S_U)$ without changing $S_U$. Call this the canonical support. Given a proposed $U$, deciding admissibility, finding its canonical support and counting $S_U$ take polynomial time by the graph calculation in Lemma 2. None of these checks needs the unknown full support.

**Theorem 2.** The following minimum numbers of pieces needed to cover $S$ exactly are equal.

* The minimum using the families $S_U$ for admissible $U$.
* The minimum using arbitrary subsets each preserved by some nonprojection Boolean operation. The operation and its arity may differ across pieces.
* The minimum using projections onto the original bits of Boolean 2-CNF, affine, Horn or dual-Horn systems, even when different pieces use different languages and auxiliary bits.

Discard any empty pieces. For the second description, Lemma 1 implies every piece $T$ is contained in $S_{U(T)}$ with $U(T)$ admissible. Enlarging each piece that way still covers exactly $S$. Conversely every $S_U$ has a binary description. For the third description the preserving operations are respectively majority, ternary XOR, AND and OR. To see that projection preserves closure, lift each input tuple to a full witness, combine the full witnesses and forget the auxiliaries. Each $S_U$ itself is both affine and 2-CNF, since $x\ne y$ is $(x\lor y)\land(\neg x\lor\neg y)$. This proves equality.

The restriction to the original bit coordinates matters. These are exact unions. An arbitrary nonlinear decoder, a representation allowing false positives followed by another computation, or an algorithm retaining just one witness need not satisfy the hypotheses. A count of pieces is not a lower bound on all factored representations.

For $r$ independent exact-one triples there are $3^r$ winner strings. Each permitted piece realizes at most $2^r$ of them. Therefore even overlapping covers require at least $(3/2)^r$ pieces. A direct product can of course be solved immediately. The bound applies to an explicit union in the stated representation.

## 4. A gap that is hard to recognize even with solutions supplied

**Theorem 3.** For the project's three-symbol strips, deciding whether some cell has three distinct attainable values is NP-complete. Equivalently, the property that every cell has at most two globally supported digits is coNP-complete. Hardness holds with a valid completed grid included. There is a reduction in which the two possibilities are one admissible description or at least $(3/2)^r$ pieces in Theorem 2, with at least $2^r$ completed grids in either case.

**Construction.** Take a Boolean SAT circuit $F(w)$ and a positive integer $r$, for example the number of inputs and gates plus one. The following positive exact-one construction is then polynomial in $F$.

1. Add a switch $s$ and enforce the Boolean predicate $(\neg s\land w=0)\lor(s\land F(w))$. Use the [deterministic gate encoding](../joint_counting_proof.md) with one tuple flag per permitted gate row. Each accepted $(s,w)$ has a unique internal extension. No variables added below enter this circuit.
2. Write $E$ for one-in-three and force $Z=0,T=1$ with $E(Z,Z,T)$. For each $j=1,\ldots,r$ impose the following groups.

   $$E(a_j,b_j,c_j),\qquad E(a_j,\bar a_j,Z),\qquad E(\bar s,\bar a_j,u_j),\qquad E(s,\bar s,Z).$$

   Share the last complement equation across all $j$. Now $s=0$ forces $\bar a_j=u_j=0$, hence $a_j=1$. When $s=1$ every one of the three winners is possible with $u_j=a_j$.
3. Add $r$ independent free pairs $E(v_j,\bar v_j,Z)$, used nowhere else. They ensure many solutions even when the switch is forced off.

The off setting with all $v_j=0$ gives a known witness. If $F$ has $q$ satisfying inputs, the exact number of solutions is $2^r(1+q\,3^r)$, since the only choices on the active branch are the input, the $r$ winners and the $r$ free bits. If $F$ is unsatisfiable, only the independent pairs vary. Every group has at most two supported positions. There are exactly $2^r$ solutions. If $F$ is satisfiable, fix a satisfying $w$, turn the switch on and fix the free pairs. All $3^r$ combinations of winners in step 2 are attained. Theorem 2 needs at least $(3/2)^r$ pieces to cover even this subset.

Apply the [one-to-one strip construction](strip_theorem.md) with the exterior clues intact. A legal filling of each ternary clause cell records exactly its winning position. Binary wire cells have at most two choices already. Thus the off case retains the two-value property throughout the board, and the on case exhibits all $3^r$ patterns on designated cells. The off witness extends by the explicit paths and clause table, giving a completion in polynomial time. The number of holes is linear in the number of bounded-fan-in gates, inputs and added groups, hence $\Theta(r)$ for the choice above. The exponential cover bound is in $r$, or equivalently in the hole count. The explicit padded board has polynomially more entries.

Three completions exhibiting three different digits at one cell are a polynomial certificate of the negative case for the two-value property. Thus existence of a cell with three supported digits is in NP. The circuit reduction proves NP-hardness and gives the complementary coNP classification. The reduction uses known, solvable inputs throughout. Hardness does not arise merely because the empty solution relation satisfies every closure condition.

**Consequence.** An always-sound procedure that retains all completions and reduces every instance with the two-value property to visible lists of at most two digits would give P = NP, provided it has a polynomial clock. Run it on the constructed board. In the off case it must succeed. In the on case it cannot succeed while retaining all completions. Conversely under P = NP all support bits can be obtained by individual decision queries. A procedure guaranteed correct only on promised inputs obeys a different contract, analyzed in [the next proof](hidden_support.md).

**Even allowing a list.** Suppose a polynomial-time procedure can abstain or output an explicit list of candidate masks, each leaving at most two positions per group. Require every list it returns to retain all completions in its union. Require a list whenever the full support already has at most two positions per group. The reduction again gives P = NP. Its off-only inputs must receive a list. On the active inputs any such list has length at least $(3/2)^r$, eventually exceeding any polynomial in the explicit board size. One can hardwire the finitely many smaller input lengths. The same reasoning applies to lists of the projected formulas of Theorem 2. It does not apply to shared expressions that avoid explicitly listing the pieces.

## Literature and limits

* [Schaefer's dichotomy](https://doi.org/10.1145/800133.804350) concerns constraint languages. [Kolaitis on constraint satisfaction and logic](https://ijcai.org/proceedings/2003/277) discusses closure for the four Boolean classes used here. The argument above is about one instance's full solution relation.
* The one-in-three projection fact is standard. See [Example 10 in the ICALP paper on linearly ordered hypergraph colouring](https://drops.dagstuhl.de/storage/00lipics/lipics-vol374-icalp2026/html/LIPIcs.ICALP.2026.184/LIPIcs.ICALP.2026.184.html). Lemma 1 gives the short proof for the precise coordinates used here.
* This analysis concerns exact combination and lossless covers. It does not assert that every polynomial-time decision algorithm has such a cover. The project's [reports on safe moves](joint_proof.md) and [monotone deductions](simplification.md) have different assumptions. Nothing here implies a quantum complexity-class equality or separation.
