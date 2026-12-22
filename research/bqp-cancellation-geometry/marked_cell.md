# What survives the changes of representation?

13 December 2026 · [Earlier audit](joint_proof_audit.md) · [Counting identities](joint_counting_proof.md) · [Isolation proof](sudoku/isolation_estimator.md) · [Finite check](marked_cell_check.py)

**Conclusion.** The project can preserve the value of an arbitrary predicate on every input word all the way to one cell of a three-symbol Sudoku strip. The number of completions, the maximum dimension, the number of maximum descriptions, their entire initial score distribution and the ability to isolate any specified input word can all be made independent of the predicate, after subtracting a known score offset. The answers to the original questions can still depend on the predicate. The information that matters is *which words have which output* and *how the decision uses those outputs*.

This is a reduction and a limitation of particular summaries. It is not a lower bound on running time for algorithms allowed to use the equations. The construction combines the earlier reductions in a new way for this audit. It does not assert that every earlier transformation preserves counts, or that NP and BQP are equivalent.

## 1. One theorem for the full predicate

Let $P$ be a Boolean circuit on $m\ge1$ bits. Let $s$ be the number of inputs with $P(x)=1$. Compile in polynomial time an explicit generalized Sudoku strip, mark one three-candidate cell and call its three possible symbols $+, -, 0$. These are labels for actual Sudoku digits. Supply the construction map and an ordinary completed grid.

Use [canonical support masks](sudoku/hidden_support.md) on the candidate placements of the blanks. A mask retains at most two positions per exact-one group and admits at least one completion. It equals the union of the placements of those completions. Their count is $2^d$ by binary propagation. A maximum mask has the greatest such $d$. Clues can be left out of the coordinates or included at constant cost.

**Theorem.** The following guarantees hold simultaneously.

* All $2^{6m}$ completions partition into $2^{2m}$ maximum masks $U_z$, indexed by words $z=(x,y)$ of length $2m$. Each mask represents $2^{4m}$ completions. The partition refers to sets of completions. Different support masks can share placements.
* Given any index $z$, we can construct $U_z$ and a completion in polynomial time. We can also read the index from a completion or from a maximum mask.
* On all completions of $U_{x,y}$, the marked cell has the same value

$$
L(x,y)=
\begin{cases}
+ & y=\bar x,\ P(x)=1,\\
- & y=\bar x,\ P(x)=0,\\
0 & y\ne\bar x .
\end{cases}
$$

Here $\bar x$ is bitwise complementation. In particular the two nonneutral counts of maximum masks are $s$ and $2^m-s$. For counts of completed grids multiply both by $2^{4m}$.

* For any chosen target $z_*$ we can assign weights in $\{1,2\}$ to the Sudoku placements so that the sum over a maximum mask is

$$
W_{z_*}(U_z)=C+\operatorname{dist}_{\rm Ham}(z,z_*).
$$

The computable constant $C$ depends on the compiled board. In particular one can produce the weights, the winner and its score. For $z_*=0^{2m}$ all nonneutral outputs occur at exactly the middle score $C+m$. The numbers of maxima at the successive scores are $\binom{2m}{j}$ for $0\le j\le 2m$.

### Proof of the representation

Put $n=2m$. Calculate the test $y=\bar x$ and the three mutually exclusive flags $p_+,p_-,p_0$ for $L$ by a deterministic circuit. Apply [the gate encoding](joint_counting_proof.md#1-a-verifier-can-be-represented-without-changing-its-count) with truth-table flags, complement bits and binary sums. **Leave the output unpinned.** This retains exactly one computation per word. Use a separate exact-one triple $E(p_+,p_-,p_0)$, which is already implied. Supply complements for every input, including unused bits. Use distinct output wires, inserting copies if needed.

For each input bit $z_i$ attach two independent copies, $j=1,2$, of

$$
E(z_i,a_{ij},b_{ij}),\qquad E(\bar z_i,c_{ij},d_{ij}).
$$

The four fresh variables in a copy occur nowhere else. For a fixed input bit, one of the two triples forces both of its fresh variables to zero and the other leaves a complementary pair free. Thus every fixed word has exactly $2n$ independent binary choices. Every other value is determined. Its full family is admissible because the computation is fixed and each attachment has at most two attainable winners. The union of its supports forces the input word via the input and complement bits. Hence the union is canonical. The counts are $2^{2n}$ per word and $2^{3n}$ overall.

**Why no other maximum is hiding among mixed families.** Suppose a mask allows $h\ge1$ of the input bits to vary. At most $2^h$ input words occur. At each varying bit, both the input and its complement are supported. Each attached triple has room for at most one additional supported position. Once a word is fixed, no attached choice remains at that bit. Each nonvarying bit contributes at most two free choices of binary values, one per copy. The gate extension is unique. The family has size at most

$$
2^h 2^{2(n-h)}=2^{2n-h}<2^{2n}.
$$

A family at a single word reaches $2^{2n}$ only by taking its full set of completions. Canonicity then determines its mask. This proves the partition and maximum claims. Two copies per bit supply the strict inequality.

### Transfer to the strip and the marked cell

Use the [strip construction](sudoku/strip_theorem.md) with the outside clues retained. The two three-way cells for the output triple both record its winning position. Mark one. In the archived wiring, order the triple as $(p_+,p_-,p_0)$ and the three colors for $+,-,0$ are respectively $1,2,0$ before conversion to Sudoku symbols.

Each source assignment extends to one grid. In a grid family obeying the support limit, each clause cell displays at most two winning positions. Decoding therefore gives the same upper bound on mixed families as above. Conversely, in a fixed-word family, all wire groups are binary or copies of source equations, so the placement union obeys the limit. The source cells force the fixed word, ruling out extra grids. This is the [maximum-mask transfer argument](sudoku/isolation_reduction.md#3-why-the-sudoku-translation-preserves-the-optimization). The preserving facts about the wires and clause cells are required in addition to the bijection of solutions.

To compute a mask, encode the grid with one baseline choice of all free pairs and the $2n$ grids obtained by flipping one pair at a time. Their union suffices. Each wire cell is controlled by one source bit, and each variable clause cell in this family depends on just one free pair. Reading the source cells gives the reverse map.

### Why the weights can be so small

Give each candidate placement unit weight. The resulting mask score is one per blank plus one more per blank that varies within the fixed-word family. All gate cells and all wires from the input or computational bits are fixed within that family. Only active free pairs can cause variation.

Use identical routing for the fresh second and third positions of each attached triple, as in [compile_triples](sudoku/sparse_strip.py). These fresh variables always occur once, in the same respective positions. When their pair is free, the varying cells consist of the same number of cells on their own wires and the two clause cells, regardless of which input literal was first. When inactive all those cells are fixed. The two sets of fresh wires are disjoint and the first-literal wires remain fixed. Every word activates exactly one such pair per copy. Consequently every $U_z$ has the same unit-weight score $C$, obtainable from any one mask.

For each $z_i$, change the weight of the source-cell placement for the value unequal to the target bit to 2. Exactly one placement at that cell is retained in each mask. Its excess cost is exactly the mismatch bit. Summation proves the score formula and the binomial distribution. A nonneutral word has precisely one 1 per complementary pair, giving weight $m$ above the offset for the zero target. $\square$

## 2. A single weight change locates the SAT question

Keep the zero target. Its unique winner is known and neutral, since $m\ge1$. Let $e$ be the **false** placement on the binary source cell for $p_+$. This is a different cell from the marked three-way cell. It has weight 1 and lies in exactly those maximum masks whose mark is not $+$. Increase just its weight by $m+1$. The new weight $m+2$ is within the previous bound $2N$ for $N$ placement coordinates.

Every positive mask now costs $C+m$. The cheapest remaining mask is the zero word, now costing $C+m+1$. Consequently

$$
\min_{U\ \mathrm{maximum}}W'(U)=
\begin{cases}
C+m & P\text{ is satisfiable},\\
C+m+1 & P\text{ is unsatisfiable}.
\end{cases}
$$

This is an exact one-unit difference. The new minimum need not be unique. No promise of uniqueness after the change is made.

For a total decision problem, ask if some **canonical** mask has $d\ge4m$ and $W'\le C+m$, supplying the thresholds as inputs. This is in NP by the mask verifier, and the construction proves NP-hardness even when the original optimum and completion are supplied. Equivalently on these outputs one can ask whether the marked $+$ digit ever occurs, which is also in NP by exhibiting a grid. A deterministic polynomial-time solution to either decision problem on the constructed instances would give P = NP. Conversely P = NP suffices by the verifiers.

This locates the change of quantifiers. We can isolate and even return the mask for **any specified word**. We cannot infer from that operation how to select **a word satisfying a specified predicate**. The earlier [hardness of finding a maximum](sudoku/isolation_reduction.md) concerned unrestricted inputs. Here even finding a maximum is easy on the constructed instances before the weight change.

## 3. Both programs in one comparison

Let $A,B$ be the numbers of maximum masks with marks $+,-$. Then

$$
A+B=2^m,\qquad A-B=\sum_x (2P(x)-1).
$$

One can compare marks on completed grids instead, with the same sign and the known common multiplier $2^{4m}$. The neutral masks play no role. The following two choices make the strict comparison $A>B$ the answer to both source decisions.

**Classical verifier.** For a verifier $V(u)$ on $k$ bits with $s_V$ accepting inputs, use $m=k+2$ and let $x=(b,t,u)$. With $b=0$ accept unless $(t,u)$ is all zero. With $b=1$ accept exactly when $V(u)=1$, ignoring $t$. Thus

$$
A=2^{k+1}-1+2s_V,\quad B=2^{k+1}+1-2s_V,\quad A-B=4s_V-2.
$$

This particular comparison can have a small relative gap. For SAT one can instead use the simpler marked-existence reduction in section 2. The [earlier two-board encoding](joint_counting_proof.md#2-put-the-two-decisions-in-the-same-coordinates) also retains a constant relative gap.

**Quantum circuit.** Use the [observable compiler](cancellation_geometry_v67_proof.md) for the project's real gate alphabet. Let $F$ be its cubic Boolean phase, with $v$ free path bits, $h$ Hadamards in the mirrored computation and measured acceptance probability $p$. Set $P=F$ and $m=v$. Its identity gives

$$
A-B=-\sum_x(-1)^{F(x)}=2^{h/2}(2p-1).
$$

If $v=0$ the phase is constant and can be evaluated directly, or append an unused bit and double both counts and the stated multiplier. For the promised inputs the sign distinguishes $p\ge2/3$ from $p\le1/3$. Keep the source circuit and normalization. This is a reduction for the bounded-error circuit promise, with no claim that a bare Sudoku automatically certifies the promise.

The relative gap on the nonneutral marks is $2^{h/2-v}|2p-1|$ for $v\ge1$. It can be exponentially small in the [existing example](memory_test.md). Preserving the sign exactly does not make coarse estimates reliable. Existence of a marked digit and comparison of its frequency with a second digit are different decisions.

## 4. What the theorem rules out

For fixed $m$, choose the base score centered on zero. The normalized histogram is always $(1+t)^{2m}$ as a generating polynomial. The zero winner always has neutral output. For the marked $+$ digit the corresponding polynomial is $s t^m$. The total histogram erases precisely the distinction needed here. Even the exact total number of grids, the common maximum dimension, the number of maxima, their normalized histogram and the winner's marked value together cannot determine the answer. The constant-zero and constant-one predicates already disagree with all those summaries equal.

A sharper bound holds in a **restricted access model**. Suppose a deterministic procedure sees only these fixed summaries and can request the marked value of any chosen maximum index, including adaptively. On the all-negative active table it must inspect every one of the $2^m$ active indices to decide whether $+$ occurs. An unqueried index can be changed to $+$ by a circuit testing equality to that one word, with every reply unchanged. This bound is for access to marked values only. It does not cover reading the board, the other bits of a mask, or the explicit circuit. In particular it must not be used as a lower bound on the project's cubic quantum compiler.

The project uses several operations with different guarantees.

| Operation | Preserved information | Missing inference |
|---|---|---|
| Deterministic circuit to exact-one equations | One extension per word and the actual output bit | Checking one extension does not select accepting inputs. |
| Full exact-one strip embedding | One grid per assignment and readable winners | Relaxing clues or using existence-only projections can lose counts. |
| Attaching the independent binary pairs | Each word occurs with identical multiplicity | Total size alone drops every output label. |
| Isolating a prescribed word | The chosen maximum and its output | One result gives no count of the other outputs. |
| Mirrored quantum circuit to cubic phase | A signed sum with known normalization | A bounded physical probability gap need not give a large relative counting gap. |

The invariant proved here is the labeled truth table, with a known replication factor, along this particular compilation. The retained table can encode an arbitrary verifier. Relabeling its entries, isolating a known entry or counting all entries together supplies no general rule for aggregating the labels. A complete proof still needs a uniform polynomial computation on the **explicit** input for the required decision. No class separation or equality follows. This closes the inference from the listed summaries alone.

## 5. Checks of the small case

[The check](marked_cell_check.py) uses the project's compact strip wiring and contraction of binary equations. It verifies that the remaining signed equations reproduce the source triples. For $m=1$ it checks all four predicates, all 64 completions per predicate, and the possible supports of families containing at least 16 completions by splitting any group displaying three winners. Every admissible subfamily must omit a winner, so this covers every contender for maximum. It also checks the placement scores and one-coordinate change. Run from this directory with Python 3.10 or later using `python marked_cell_check.py`.

| Predicate values at 0 and 1 | Maximum masks | Base scores | New least score |
|---|---:|---|---:|
| 0, 0 | 4 | 1325, 1326, 1326, 1327 | 1327 |
| 0, 1 | 4 | 1325, 1326, 1326, 1327 | 1326 |
| 1, 0 | 4 | 1325, 1326, 1326, 1327 | 1326 |
| 1, 1 | 4 | 1325, 1326, 1326, 1327 | 1326 |

The check uses the exact compact representation of the blank cells, omitting the fixed Latin padding. It is a finite consistency check. The argument for arbitrary input lengths is in sections 1–3.
