# Which choices become mandatory when a group fills?

[Counting solver](attainment.py) · [Sudoku extraction](guarded_choices.py) · [Construction](attainment_family.py) · [Tests](attainment_checks.py) · [Results](attainment_checks.log) · [Replay data](attainment_proof.json)

The [previous pass](reserve.md#4-what-a-universal-proof-would-still-need) found three groups, each able to occupy three positions. There were nine positions. All three groups had to fill. The lost information was **where** they could fill.

For each color we had forbidden every triple of positions except one. To be used three times, a color has to occupy exactly its exceptional triple. If all three exceptions coincide, this is impossible. If they partition the nine positions, they give a solution. The solver now learns both conclusions from shuffled inputs. The same reasoning works for three colors on $3t$ positions with one exceptional $t$-set each, for every $t\ge3$.

| Test | Verified outcome |
|---|---|
| Prior shuffled resource systems at $t=3,5$ | Shared exceptions refuted, separate exceptions lifted to valid allocations |
| Shared exception compiled to Sudoku | All 78,889 holes filled by eliminating the active branch |
| Disjoint exceptions compiled to Sudoku | A second valid completion of 78,889 holes, differing at 40,533 positions |
| 100 groups with two fillings per group | One consistent cover of 300 positions |
| 100 values with capacity 50 | One filling recovered among $\binom{100}{50}$ subsets |
| Six groups with six fillings each | All 36 local fillings survive pair checks, a modular equation proves impossibility |
| 31 groups with three fillings each | Initially unknown, [now refuted](substitutions.md) |

The two Sudoku tests are compressed, constructed square-box boards. The other large numbers concern the intermediate mathematical problems. The full pipeline still completes all 57 archived grids with zero additional removals from the optional global pass.

## 1. When a local capacity must be attained

The input is an explicit list of domains and forbidden partial assignments. An option is a pair (position, value). Every position selects exactly one option. For each arity $t$ separately, connect options that appear together in a forbidden $t$-set. Keep isolated options. Every ban of that arity lies inside one connected group.

In a group with $v$ options and $b$ distinct bans, write

$$
m=\binom vt-b.
$$

Any $h$ chosen options have $\binom ht$ distinct unbanned subsets of size $t$. The group gets the largest capacity $c$ with $\binom ct\le m$, capped by its number of distinct positions. Give it $c$ seats and connect each represented position to all these seats.

The existing [matching routine](tight.py) detects a set of positions with fewer available seats than positions, or returns the union of tight sets when a matching exists. Only the **checked cardinalities** matter for soundness. If a set $S$ can reach exactly $|S|$ seats, any full solution must use them all for $S$. Every touched group must attain its bound using only options from $S$. This remains true if other positions outside $S$ could also reach those seats.

## 2. Listing every way to attain the counting bound in polynomial time

**Proposition.** Suppose $c=v$ or $\binom ct\le m<\binom{c+1}t$. Given explicitly listed bans, all allowed size-$c$ fillings of a group can be listed in time polynomial in its input length, with variable $t$ and $c$. The claim concerns the counting bound. If the cap comes solely from the number of positions and fails this test, the implementation skips that layer.

For an option $x$, let $d_x=\binom{v-1}{t-1}-b_x$, where $b_x$ counts bans containing it. This counts unbanned $t$-sets containing $x$, even when some such sets are unusable for other reasons.

* If $d_x<\binom{c-1}{t-1}$, **exclude** $x$. A filling containing it would need at least that many incident sets.
* If $m-d_x<\binom ct$, **require** $x$. A filling omitting it would need at least that many sets avoiding it.

For $c=0$ only the empty filling is possible. Otherwise apply the tests, exclude positions outside $S$, and complete the required options from the survivors. Check distinct positions and all bans. This is exact because the tests remove no attainable filling.

**Why this avoids exponential enumeration.** The cases $v\le c+1$ need at most $v+1$ trials. An isolated group is immediate. Otherwise $v\ge c+2$ and

$$
b>\binom vt-\binom{c+1}t\ge\binom{v-1}{t-1},
\qquad \binom vt\le vb.
$$

If $t>v/2$, then $c\ge t-1$ and $\binom vc\le v\binom vt$ by the ratios of consecutive binomial coefficients. Now take $t\le v/2$. Write $q$ for the number of options left after exclusions. If $q<c$ we are done. When $c\ge 2t$, sum the incidence test over the survivors to get

$$
q\binom{c-1}{t-1}\le tm<t\binom{c+1}t,
\qquad q<\frac{c(c+1)}{c+1-t}\le c+2t.
$$

Thus either $c<2t$ or $q-c<2t$. A candidate is specified by at most $2t$ survivors, using the smaller of the chosen set and its complement. Split those into two sets of size at most $t$. The number of trials is bounded by

$$
\left(\sum_{j=0}^t\binom vj\right)^2
\le (t+1)^2\binom vt^2
\le (t+1)^2 v^2 b^2.
$$

All counts have polynomial bit length. A single trial can scan the explicit bans. This proves the proposition even if no filling attains the bound. It does not bound the time for listing all maximum independent sets of an arbitrary hypergraph at its true optimum.

## 3. Combining the fillings

The solver gives each filling one Boolean indicator. Each tight group needs one indicator true. Each tight position must be covered once. Options in the intersection of a group's surviving fillings are mandatory. The implementation sends these facts back into [elimination](reserve.py) if the full problem remains open. It also checks for contradictions between arities. It accepts a complete proposal only after checking every original ban.

**Theorem for two fillings.** Take a single arity, assume all positions are tight, and suppose the proposition applies to every group. If each group has at most two fillings, the algorithm decides feasibility and constructs a witness in polynomial time. The same holds if the preliminary sound filtering reduces the tables to at most two fillings each.

An empty table is a contradiction. Otherwise we need one filling per group with no pair sharing a position. This suffices since the capacities sum to the number of positions. The [existing pair filter](partners.py) repeatedly removes any pair lacking a compatible common choice in some other group. It also checks individual support. A solution always survives.

At a fixed point, extend any compatible partial selection by one more group. Each selected filling allows a nonempty subset of the next group's choices. Every two such subsets intersect by pair support. On a domain of size at most two, pairwise intersection implies a common element. This gives an extension and proves by induction that the greedy construction succeeds. For larger tables a failed greedy choice returns unknown. The pass also tries [modular elimination](divisor.py) at 2, 3 and the number of groups. A refutation requires a checked nonzero constant combination.

**Example using arithmetic.** In the six-group test the recovered fillings in group $i$ select column $j$, symbol $i+j\pmod 6$ and four private positions. A full cover must use every column and symbol once. Summing the symbol equations would give $15\equiv15+15\pmod6$, impossible even modulo two. The input has 48,012 forbidden sets. The solver recovers six tables of six fillings and finds its own modular certificate. All 36 fillings survive pair filtering.

## 4. Why three fillings change the question

**Reduction.** Deciding whether tight groups can fill together already expresses arbitrary graph 3-coloring with exactly three local fillings per group, arity five and three options per position. Here is a direct construction.

1. Discard isolated vertices. Give each incidence of a vertex a separate copy. Join the corresponding copies across every original edge. For each consecutive pair of copies of one vertex, add two adjacent auxiliary vertices, each adjacent to both copies. They force the copies equal, and equal colors always extend. A copy has at most five neighbors. Each auxiliary has three.
2. For each edge create three positions, one per color. A vertex group has one filling for each color, claiming that color's position on every incident edge. Pad its fillings to size five with the same private positions. An edge group claims one of its three positions plus four private ones. To cover the three edge positions exactly once, its endpoints must differ and the edge must choose the remaining color. Conversely a coloring gives a full cover.
3. There are exactly five positions per group on average. Edge positions have three possible groups. Give each private position two extra options in the next two groups cyclically, absent from their intended fillings. In each group's support forbid every five-set except the three intended fillings. The support has at least seven and at most 23 options. Any pair lies in more than three five-sets, so each group is recovered as a connected component. Since $\binom55\le3<\binom65$, its capacity is five. All positions are tight. The explicit expansion costs a constant per group, which can be large.

This preserves feasibility in both directions. The construction proves a limit on what follows from counting the local possibilities alone. It does not prove a time lower bound. The [earlier resource construction](reserve.md#2-an-exact-converse-on-an-infinite-family) also applies because every value appears in a ban and each ban uses distinct positions.

**A limit of the original pass.** Start with a five-cycle. Add a copy of each vertex adjacent to the original neighbors of that vertex, then a hub adjacent to the five copies. A three-coloring would let us recolor each original using the hub color with its copy's color. The recolored vertices were independent and each copy avoids the colors of the original neighbors. This gives a two-coloring of an odd cycle, impossible. The test checks all $3^{11}$ original colorings. On the resulting 155-position instance with 116,401 explicit bans, all 93 fillings survived the original checks.

The [follow-up](substitutions.md) now discovers the copies and their substitutions, exposes the two-color obstruction and proves a limit on that procedure.

## 5. Sudoku interface and replay

In [the direct encoding](attainment_checks.py), a common off literal appears in every position row and test row. With the switch on, each position selects a value. Each forbidden tuple gets a test row with one escape per named value. A separate exact-one equation contains that escape, the named value and a private slack bit. The escape can be chosen only if the named value is absent. Thus the test row is satisfiable precisely when the tuple is avoided. With the switch off every position and escape is false and the slack bits are determined.

[Discovery](guarded_choices.py) looks for repeated cross-row conflicts on position rows and a single conflict per escape. Replay rechecks the switch, row indices and conflict edges, then recomputes the contradiction. For arbitrary input the extracted bans are necessary conditions. The witness function verifies every original equation. Only refutations feed the optional [global deductions](global_counts.py).

The [compiler](unique_family.py) uses a known inactive solution to set clues. Discovery sees shuffled holes and missing row and column symbols. In this strip the affected box constraints repeat the column constraints. The tests verify all holes and consume every missing symbol exactly once. The saved proof records contain the projected modular certificate and the guarded step on the signed input, regenerated from the recorded seed. These constructions concern the **active branch**. The compiled puzzles always have the known inactive completion.

Run from the parent directory with assertions enabled. The first command also compares regenerated records with the saved file. Use `--write` to replace it.

~~~sh
python -S -m sudoku.attainment_checks
python -S -m sudoku.reserve_checks
python -S -m sudoku.global_checks
~~~
