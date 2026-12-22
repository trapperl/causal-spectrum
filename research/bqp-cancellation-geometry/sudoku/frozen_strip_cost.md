# The same solver also fails on the three-symbol target

[General worst case and freeze](frozen_cost.md) · [Original strip construction](strip_theorem.md) · [Frozen classifier](complete.py) · [Actual counter](trellis.py) · [Checks](frozen_cost_checks.py)

The general worst-case proof uses many symbols. That alone leaves open whether this exact solver might establish P = NP by handling just the NP-complete restricted inputs in the project. This note closes that narrower route too.

## Claim

Let $b$ be the box side and $n=b^2$ the Sudoku side. Over the [three-symbol strips](strip_theorem.md) the worst-case time of the frozen default classifier is $2^{\Theta(b)}$. In the explicit input length $L=\Theta(b^4\log b)$ this is superpolynomial and subexponential. These bounds concern the Python classifier, including its optional cell counter. The [separate strip-specific decision pass](strip_decision.py) is never called by this classifier.

## 1. Build a strip in three parts

Use the exact compiler [compile_triples](sparse_strip.py). Write $E$ for positive Boolean exactly-one. Supply the following clauses in this order with separate variables in each part.

1. For $i=1,\ldots,r$ give one clause $E(a_i,b_i,c_i)$ on three fresh variables each time. Every clause has three solutions.
2. For $m=26$ include the $m^2$ clauses $E(x_i,y_j,z_{ij})$ for every $1\le i,j\le m$, with a private $z_{ij}$ in each. This is the array used in [section 3 of the strip theorem](strip_theorem.md). Setting all $y$ to zero permits arbitrary $x$, and conversely.
3. Give one clause $E(t,t,t)$ with a fresh variable. There is no Boolean solution to $3t=1$. Repeated occurrences have distinct wires and vertices in the construction. This is a legal Sudoku without a repeated clue.

All three parts use disjoint row, column and box requirements for their holes. They are independent even though they use the same three symbols. All holes have two or three candidates, with exactly two ternary cells per clause. Every nontrivial unit has two or three holes as in the strip theorem. The number of holes is $O(r+m^2)$ and the required box side is $\Theta(r+m^2)$, since every separate clause adds a fixed number of vertices and the array is fixed. All outside positions are clues.

For the **upper bound**, any board in this class has at most $3b$ holes. Large sides use polynomial preprocessing, including the counter with its fixed state budget, and at most three children per branch down to depth $3b$. The finitely many sides through 25 have no effect on the asymptotic bound.

For the **lower bound**, there are no blank bands or stacks and the number of holes is below $4n$. Hence the classifier tries the sparse cell counter. A proof only about the final search would be insufficient.

## 2. Why the counter cannot reject early

The implementation assigns a bit to each row-digit, column-digit and box-digit requirement. A cell contributes one option mask. XOR of the chosen masks must be all ones. For genuine choices this is exact, since $n$ occurrences meeting $n$ odd requirements must use each once. The known clues are fixed translations. Eliminating binary cells projects by the span of their option differences, which exactly represents all choices in those binary cells.

After projection only ternary cells remain. A prefix key is its XOR in the quotient, up to a common offset at that layer. The counter discards a key if the residual lies outside the **linear span** of the remaining difference vectors. It does not test whether each future ternary cell can realize the needed combination by just one choice. With masks $u,v,w$ and reference $u$, the affine possibilities include

$$u+(v+u)+(w+u)=u+v+w$$

over the binary field. This is the formal choice of all three options.

For the final impossible clause, set the source true. Use its actual binary wires and this formal all-three choice on both ternary cells. At a clause vertex the two true input ports use the same color. It occurs three times including the ternary cell, and the two other colors each occur once. All parities are correct. The same is true for the duplicated box constraints. Thus the untouched final clause is feasible for the affine suffix test. Its inconsistency only matters when genuine choices are required.

## 3. Why every ordering overflows

The following ordering fact is specific to the frozen code. The compiler first allocates two full-palette nodes per clause. For zero-based clause number $j$ the ternary cells have strip coordinates $(2j,2j+1)$ and $(2j+1,2j)$. A strip coordinate $(u,v)$ appears at physical cell $(u,bv)$. The last clause therefore comes after the entire array for row, column and box order, and in the stable sort by option count since all remaining menus have size three.

The other two orders group cells by connected supports of the projected XOR masks. No support connects the last clause to an earlier part. Indeed its unresolved requirements have disjoint physical coordinates and binary elimination cannot mix disjoint supports. In [components](trellis.py) the key of each component is its minimum original cell index, even when the input was first sorted by box. Thus both remaining orders also place the last clause after the array. Choosing the order of least estimated width among the six cannot avoid this fact.

Consider the cut with exactly $m^2$ of the array's $2m^2$ ternary cells processed. Other early clauses can be interspersed. A row index $i$ is split if cells using $x_i$ occur on both sides. Similarly for a column index $j$ and $y_j$.

* If at least 13 row indices split, keep all $y$ zero and vary those 13 independent $x$ bits.
* Otherwise at most 12 split rows account for at most $2m\cdot12<m^2$ cells. Each side contains a whole row. Then every column index splits. Keep all $x$ zero and vary any 13 of the $y$ bits.

Fix a genuine solution of every independent early clause. Every one of these $2^{13}$ variations gives genuine choices on the array, including the $z$ variables. Each such prefix and each of its ancestors survives linear suffix pruning by appending the actual remaining choices and the formal last clause from section 2.

**The keys are distinct.** If two array prefixes had equal projected key, append the second array suffix to the first. Their difference would be supplied by binary-cell changes. Restrict to the array's independent requirement coordinates, where all ternary choices are genuine. This would be a legal filling there, by exactness of the odd counts. But some split source bit would then be true on one occurrence and false on another. Each ternary color identifies the winning position and therefore all three bits of its clause. The [wiring identities](strip_theorem.md) forbid that mismatch. This argument uses only the array component, so it does not mistake the final clause's formal solution for a real one.

The current implementation merges exactly equal keys at a layer and retains up to two witnesses per key. All prefixes just described remain reachable even after such merging because future transitions depend only on the key. So if no earlier layer overflowed, the indicated layer would require at least $2^{13}=8192$ keys. [count_options](trellis.py) stops when a 4,097th different key would be stored. It returns an unknown count. There is no retry with a larger limit.

The proof uses only an inequality between the fixed cap and $2^{13}$. Any larger **fixed** positive cap $K$ could be handled by taking $m=2(\lfloor\log_2 K\rfloor+1)$ instead. This observation does not analyze a cap growing with the input.

## 4. Why the fallback must do exponential work

After that exit the large-board path calls cell search. Each untouched early clause has a two-choice input port in its first physical row. This row precedes the first rows of the array and the final clause. Each of its two values is achievable in a genuine filling of that clause. All untouched holes elsewhere have at least two options. No clue or choice in a different component affects this port.

Consider paths consistent with genuine fillings of the early clauses. Forced moves cannot destroy such a path. Whenever some early clause has not yet been touched, its first two-choice port, or an even earlier two-choice cell in the early parts, takes precedence over every cell of the later parts. The solver scans row-major and changes the best cell only on strict improvement. If it first encounters a forced cell, that cell must be in a partially filled early part.

For each early clause choose two genuine fillings that differ at its first binary port. The two values are possible because this signal names a position in a free triple. Follow each of the $2^r$ combinations until all first ports have been decided. The first touch of each new clause branches on that port. Different combinations diverge into different stack entries. The solver cannot stop at a complete board because the last clause is impossible. It has no mechanism for merging these histories. Thus it pops at least $2^r$ entries.

Since $m$ is fixed and $b=\Theta(r)$ asymptotically, this gives the lower bound $2^{\Omega(b)}$. To cover every sufficiently large box side choose the largest $r$ fitting it and pad the remaining constant number of vertices on each shore with empty palettes before the Latin matching step. This preserves all holes, the ordering and the proof. Even the unpadded infinite subsequence rules out a polynomial bound.

## 5. Verification and scope

[The script](frozen_cost_checks.py) constructs the actual incidence graph for $r=4$ at $m=3$ and $m=26$, contracts the binary groups, verifies the ternary locations and source aliases, and checks odd coverage including the formal final clause. It then supplies the archived trellis with a compact description. Each ternary cell contributes its three flags. For each variable, XOR equalities link all its flags to its first occurrence. These express the same shared-variable condition because the binary groups identify wires by copies and complements, and all remaining unit triples are copies of the clause. Polarities are checked against source edges. The affine version allows any odd choice within each ternary cell.

The compact test uses the existing profile selection entry to exercise the capped trellis on these equality coordinates. It is a check of the obstruction. It does not reproduce every physical bit index or assert that the estimated order is the same. The proof above handles the six actual orders. The $m=3$ control returned count zero. The $m=26$ graph had 40,041 holes and 1,362 ternary cells, and the compact test reached 4,096 retained keys and returned count unknown. The enormous explicit board was not run. All end-to-end replays in the [log](frozen_cost_checks.log) are the separate general-board controls.

This is a particularly simple impossible formula once the source is exposed. Its purpose is to price the unmodified classifier. It is no evidence that all algorithms for this NP-complete class require superpolynomial time.
