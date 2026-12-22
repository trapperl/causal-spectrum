# Discovering which decisions can wait

[Solver](postpone.py) · [Cycle calculation](postpone_cycle.py) · [Run log](postpone_run.log) · [Checks](postpone_checks.log) · [Previous obstruction](xor_proofs.md)

Can our tools discover their own simplifications? Here we choose a precise class of transformations and ask the solver to find and certify instances of them. It tries to forget some rows, solve the smaller problem, then restore the rows in reverse order. It needs no puzzle type or proposed order. It can return **unknown**. The procedure preserves feasibility and recovers one witness. Counts and uniqueness can change.

## What changed

Each entry counts decisions made before unrestricted search. All positive answers were decoded and checked. The columns are cumulative.

| Existing test set | Previous XOR solver | Add postponement | Also allow earlier one-level probes |
|---|---:|---:|---:|
| Sudoku, 77 | 66 | 66 | 77 |
| Three-coloring, 120 | 72 | 120 | 120 |
| 3-SAT, 120 | 115 | 120 | 120 |
| Total, 317 | 253 | 306 | 317 |

[Controlled comparison](postpone_panel.log) · [Probes alone with pair filtering](postpone_trials.log) · [Integrated run](postpone_run.log)

The 53 extra graph and formula cases all needed row removal in the comparison with the same preprocessing and removal disabled. Single rows sufficed. The 11 additional Sudoku solutions came from reusing earlier trial logic on the recovered exact-cover groups. Each trial temporarily selects one candidate, runs pair filtering once to closure and discards the candidate if that leads to contradiction. No trial calls another trial. These are conditional tests. The [specialized solver](complete.md) already handled these boards.

These are familiar small tests. The graphs have 4–8 vertices and the formulas 3–7 variables. On a [separate set](postpone_larger.log) of 80 random 14-vertex graphs the new binary pass with cycles alone matched a reference search on 38 feasible and 42 infeasible cases. All these graph panels use relation tables. The direct encoding below behaves differently. No timing advantage or worst-case conclusion follows from the scores.

## 1. Turn a proposed simplification into a counterexample problem

Use a binary constraint network. Choose one option per row. Every chosen pair must be compatible. For a block B write H for the remaining network. Removing B is safe in the following strong sense if

$$
  \forall u\in\mathrm{Sol}(H)\quad \exists v\quad (u,v)\in\mathrm{Sol}(H+B).
$$

Thus a solution of the smaller network can always be extended without revising it. We look for a counterexample to that statement. If a sound test refutes all counterexamples, the deletion is certified. This lets the same tools that reason about assignments reason about transformations.

**One row.** For each option a in the row form a group of all outside options incompatible with a. An assignment to H has no extension exactly when it hits every such group. The groups can overlap. One outside choice may block several options. Requiring exactly one hit per group would be unsound.

The [existing pair filter](partners.py) tests necessary conditions on H and these groups together. For each surviving pair x,y and required group G there must be a member compatible with both. Use the same test on diagonal pairs. In a genuine counterexample, the chosen member of G supports every chosen pair. Inductively all these pairs survive each update. Therefore loss of a whole required group certifies deletion. Empty blocker groups and an outside row with no candidate compatible with hits in all groups give cheaper special cases. A passing counterexample test proves nothing.

Before deletion we also apply pair filtering to the original rows and retain the learned incompatibilities. This preserves all original solutions. Every fixed singleton is compatible with every surviving option by the support condition. We save these singletons and the order of removed rows. On reversal choose any compatible option for each certified row. Induction on the stack proves correctness. The algorithm checks the final masks against the original XOR target and lists.

There are polynomially many pairs and groups. A productive update deletes a pair or an option and only these changes schedule further work. There are at most as many successful removals as rows, with at most one scan of remaining rows between successes.

**Limit on perfect recognition.** For a specified row in an arbitrary input binary network, deciding the displayed property is coNP-complete, even with a known solution of the full network. A counterexample is checked by trying each option of the row. For hardness take a graph and give every vertex three colors and a dummy value. On every pair of vertices require that both are dummy or both real, with distinct real colors on edges. Add one singleton row compatible only with dummy values. The full network always admits the dummy solution. Removing the singleton permits a nonextendible assignment exactly when the graph is three-colorable. This uses the standard NP-completeness of three-colorability and concerns the raw network before filtering. It does not establish hardness of finding some other useful reduction.

## 2. A certificate for blocks of unbounded length

The solver also discovers induced cycles in the graph of nontrivial binary constraints. For each center and two of its neighbors, find a shortest path between them avoiding the center and its other neighbors. A shortest path has no chord, and the exclusions prevent chords through the center. The candidate family is polynomial in size and can miss cycles.

At each cycle row i independently compute every remaining domain that the outside rows could leave. Start with its full domain and intersect with the options allowed by one choice from each outside row. Merge identical sets. Ignore conflicts among outside choices and correlations between different cycle rows. This enlarges the set of adversarial restrictions, so a universal success remains sound.

For each possible domain at the first vertex store the diagonal relation on that domain. As each vertex is added, compose each stored relation with the edge compatibility relation and restrict the new endpoint to each possible domain there. Merge identical results. By induction each state records precisely the achievable pairs of endpoints of a path under some sequence of restrictions. **Every** final state must contain a pair compatible across the closing edge. Then every real outside assignment allows an extension. During reconstruction ordinary path dynamic programming stores one witness per endpoint for each starting value.

With at most w options per cycle row there are at most $2^w$ domains and $2^{w^2}$ endpoint relations per step. For fixed w the whole scan and reconstruction are polynomial, even for long cycles. The integrated pass uses w = 3. Its cap of 2,048 states exceeds the theoretical maximum of 512 at that width. Exceeding a cap aborts the certificate.

## 3. Why a group can succeed when every single row fails

Use the [direct graph encoding](postpone_checks.py). Each vertex chooses one of three nonzero two-bit colors and places it at every incident edge. A separate edge row chooses a nonzero value there. The target is zero. Eliminating the edge rows leaves exactly inequality on the endpoints. On a simple cubic graph pair filtering leaves this network intact. Any compatible pair can be supported at any third vertex by avoiding at most two colors.

**Separation.** For any simple cubic bipartite graph with no four-cycle, no vertex can be postponed individually in this network. Remove a vertex and color its three neighbors with all three colors. Give all other vertices on their side color one. Every remaining vertex on the deleted side sees at most one of the three special neighbors, since seeing two would give a four-cycle. Each can therefore avoid its neighbors' colors. This coloring blocks all three choices at the removed vertex. The argument applies at every vertex.

Yet the cycle test succeeds. Every induced cycle is even and each cycle vertex has at most one outside neighbor, so every possible list has at least two colors. An even cycle with such lists is colorable. For identical lists alternate two colors. Otherwise orient an edge so its first endpoint has a color absent at the second. Use that color and continue greedily around the long way to the second endpoint. Its closing edge is automatically satisfied. The general relation calculation certifies exactly this guarantee without a bipartiteness test.

After deleting a cycle from a connected cubic component, every nonempty remaining induced subgraph of that component has a vertex of degree at most two. The single-row test succeeds there. Three different color blockers would have to come from at most two neighboring rows. Two compatible blockers of different colors already occupy both rows, leaving no support for the third. Pair filtering removes those pairs and then the blockers. With fewer neighbors the same contradiction occurs earlier. Repeating empties the component. More generally this reasoning works on any residual bipartite graph of maximum degree three with the same three-color domains and inequality edges. A component still regular of degree three contains a cycle, and the path scan finds an induced one.

An infinite example has left and right parts indexed modulo n for n at least seven. Connect left i to right i, i+1 and i+3. The six nonzero ordered differences of the offsets are distinct modulo n, excluding four-cycles. The tests for n = 7, 11, 16, 32 each found a six-row block, used at most 48 endpoint relations at a step and then removed every other vertex individually.

**Earlier obstruction.** On the direct complete bipartite family from [the previous draft](xor_proofs.md), another vertex on the same side always supplies a color that can be copied. The fast single-row test detects this because that option is incompatible with every blocker of the copied color. If a side has only one vertex, the other side has degree at most one. The tests include 32 vertices per side and 1,024 edges. This resolves that particular obstruction without generalizing the earlier degree bound.

**Failures remain.** With the same direct encoding the integrated no-search solver returns unknown for both the colorable Petersen graph and the impossible three-coloring of the four-clique. The [test](postpone_checks.py) independently checks a Petersen coloring. On the four-clique every vertex deletion leaves a triangle using all three colors, and a triangle block can be forced down to two colors. An inability to certify a deletion is never an infeasibility verdict.

## 4. How the binary network is obtained

The common input is still [explicit XOR lists](universal.md). When the target bit count equals the sum of maximal row bit counts, [capacity](xor_solver.py) forces maximal choices, all contained in the target, with disjoint support. Pairwise disjointness then guarantees exact coverage. This handles the existing Sudoku and table encodings. Otherwise the compiler greedily isolates rows whose coordinate masks are mutually disjoint and each touch at most two other rows. Their values are forced by the target and the other contributions on those coordinates. Membership in the isolated row is a test on at most two choices. Every leftover bit must also touch at most two rows or this pass declines. This second route recovers the direct cubic and complete bipartite examples because edge rows touch two vertices and each vertex touches at least three edge rows.

## 5. Reproduction and prior work

Run from the parent research directory with assertions enabled. CORPUS points to the [same Champagne data](capacity.md). The default CLI is unchanged. The opt-in mode first tries the original no-search solver, then binary removal with cycles, then at most 64 one-level exact-cover probes. Without --no-search the original complete search remains a fallback.

~~~sh
echo '{"kind":"coloring","vertices":3,"edges":[[0,1],[1,2],[2,0]]}' | python -S -m sudoku.universal --discover --no-search
python -S -m sudoku.postpone_checks
python -S -m sudoku.postpone_panel "$CORPUS"
python -S -m sudoku.postpone_trials "$CORPUS"
python -S -m sudoku.postpone_run "$CORPUS"
python -S -m sudoku.postpone_run --larger
~~~

The [checks](postpone_checks.log) include 1,200 small binary networks with exhaustive audits of 1,029 removals, 500 random cycle tests with 2,250 successful reconstructions, and 1,500 raw XOR systems checked against attainable targets. Unknown outcomes are counted separately.

Variable elimination by extension has an established [binary CSP literature](https://ijcai.org/Proceedings/2020/0702.pdf). The [even cycle list-coloring lemma](https://dwest.web.illinois.edu/pubs/dischnewT.pdf) is classical. This draft makes no priority claim. The research question is which transformation families can be found and certified cheaply. The adversarial extension test and shared endpoint calculation give two concrete answers. Neither guarantees a reduction on every instance.
