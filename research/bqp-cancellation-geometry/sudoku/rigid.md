# When a conditional repair would have to solve the whole Sudoku

[Construction](rigid.py) · [Parity step](rigid_strip.py) · [Solver](conditional.py) · [Checks](rigid_checks.py) · [Results](rigid_checks.log)

**Proof draft.** A safe deletion exists in any solvable state with an unresolved cell. Pick a completion and delete an alternative it does not use. The [open progress question](conditional.md) asks for a polynomial-time way to *identify* such a move or construct a completion. This note tests a particular answer to that question on unique puzzles.

**Claim.** There is an infinite family of uniquely solvable, ordinary square-box Sudokus with the following properties after the initial pair filtering.

* No global permutation preserving the current conflicts and coverage weights can move a placement to a different option of its cell.
* Conditioning on any one surviving placement gives no contradiction by pair filtering and leaves at least one cell with eight or more options.
* Every conditional same-cell map passing the previous pair test and changing the trigger sends every surviving option of each cell to the digit of the unique completed grid. Thus even an exhaustive finder of the nonconstant maps admitted by the previous rule would stall.
* The existing binary linear algebra followed by elementary propagation solves the entire family in polynomial time. The solver needs no diagram of the hidden equations.

The first three claims apply to the [conditional solver](conditional.py) with its original settings. It deliberately skips maps with one output per cell. A constant map to a solution always works for a wrong trigger. Producing one already supplies the solution. The result is a limitation on the specified move rules. Other transformations and other proof systems remain available.

**Reading guide.** A placement event means choosing a particular digit in a particular cell. Two events are compatible if they can still be selected together according to the pair filter. A word is a five-bit pattern. A scope is the list of five bit positions to which a word applies. Different scopes can overlap. Section 3 proves that local consistency can survive even when the chosen word disagrees with the unique global solution. Section 4 shows what this forces any conditional repair to do.

## 1. A system of hidden bits

Take m a power of two at least 32. Work with indices modulo m. For each i define a scope of five bits

$$
S_i=i+\{0,1,3,7,12\}.
$$

Require even parity on each scope. Let A be the incidence matrix over the field of two elements. Three facts will be useful.

1. **Unique solution.** If T cyclically shifts coordinates then A is the sum of the five corresponding powers of T. In characteristic two, repeatedly squaring gives $A^m=5I=I$ because $T^m=I$. Hence the only solution is zero.
2. **Small overlaps.** All ten positive differences of the offsets are distinct. For m at least 32 they are disjoint from their negatives modulo m. Two different scopes therefore meet in at most one bit.
3. **Connectivity after a pin.** Remove any one scope's five bits. Among the remaining bits connect those that occur together in any scope. Each cyclic gap between successive remaining bits is at most three because the erased set has no run of three. Distances one, two and three all occur as differences of offsets. Thus the remaining bits are connected.

Write W for the 16 even words of length five in lexicographic order. Introduce Boolean indicators $P_{i,t}$ for choosing word t in scope i, and $z_j=1-x_j$. Use only positive exactly-one groups

$$
\{P_{i,t}:t\in W\},\qquad
\{z_j\}\cup\{P_{i,t}:t_k=1\}\quad(j=S_i[k]).
$$

The first, or master, group selects a word. The second, or link, group equates its bit with the shared bit. This has exactly one assignment.

## 2. From the bits to actual Sudoku cells

We use the project's [exact-one to Sudoku construction](uniqueness.md#4-from-exactly-one-groups-to-a-sudoku) and its [implementation](unique_family.py). For clarity the features of that construction needed here are recorded below.

A blank represents an edge of a bipartite graph. Its endpoint palettes are the missing colors in the corresponding row and column of a Latin strip. Each endpoint has degree equal to its palette size. An assignment must use each color there once. The Sudoku embedding makes the box requirement on this strip repeat the column requirement. Everything outside the holes is given. The embedding uses the known coloring to construct the clues. The solving algorithm receives only the puzzle data.

The graph has the following properties.

* A Boolean source is a two-color edge. Alternating two-color paths and splitters relay its bit. At a splitter the three pairs are $\{t,f\},\{t,z\},\{f,z\}$. Choosing any one port color determines the other two by successive exclusions. Here z denotes a third color. The wiring can change the two-color coding.
* At a vertex for a group of size q, port j has colors 0 and j. Zero means true. A slack edge has colors 1 through q. Slack color k forces port k to zero and all other ports to their own indices. Conversely the true port determines the slack. The opposite copy carries the same bits. The auxiliary tethers with palettes $\{j,j+1\}$ are forced by the slack color, by propagating from its position to both ends. They record thresholds of that color.
* The master slack edge therefore has 16 options representing the words. A link slack has nine options. All other blank edges have two options. The auxiliary coloring is unique given the bits.

We make one modification, used only to exclude global permutations in section 5. Let B be the number of unmodified graph edges divided by m. Each repeated block uses the same number of edges, including the circuit for one shared bit. Here B is 1,373. Replace the source edge for each $z_j$ by an alternating path with $2(B+6j)$ additional edges. Its odd length preserves the old endpoint colors and has a unique extension. The new vertices have palettes $\{0,1\}$. This keeps the graph simple and bipartite. The original Latin and Sudoku embedding then applies unchanged.

There are quadratically many blank edges in m. The maximum palette is constant, and the box width in the earlier construction is linear in the number of graph vertices up to a constant factor and power-of-two rounding. In particular, the full explicit grid grows polynomially in m.

## 3. What pair filtering actually sees

Every event at a blank is a predicate on a word of one scope. A shared bit or a copy of its signal can use any scope containing it. An entire local requirement can be evaluated on one word. For example, a link reads the eight word indicators whose words have a one in its slot, plus the complement bit for that slot. These nine values determine the link and its auxiliary edges. Wires read just the signal they carry. Here the listed blank options are the colors in the intersection of the endpoint palettes. Every such option occurs for some word. A clue has just its fixed event.

**Local protection.** Optionally fix a complete word on one scope R. A pair of events is protected if one can realize both with words on their scopes agreeing on overlaps and with that fixed word. This includes diagonal pairs. If the two events use the same scope, use the same word. Include fixed clues as constants.

Given a protected pair and any requirement, extend the realizing words to the scope needed by the requirement. Reuse its word if already given. Otherwise at most three of its five bits have been specified, one by each event scope and one by R. The remaining bits allow an even extension. The chosen event in the requirement supports the pair, and both new pairs are protected. This argument also applies to a shared signal read from a different incident scope, since the common bit agrees. Equivalently a shared signal can be recorded as just a pin on its bit. Such a pin contributes at most one prescribed bit to the extension. All these pairs satisfy the original conflicts. By induction none is ever lost to pair filtering. The argument with no fixed R gives protection at the root.

For a single trigger a, choose a realizing word t on its scope R. Every protected event under this pin is compatible with a before conditioning. Hence the same protection holds in the restricted branch. Every other master cell has at least eight surviving words because its scope shares at most one bit with R, and fixing one bit leaves eight even words of length five. This proves the claim about contradictions and the two-option finish.

**No extra surviving events that escape the word description.** A converse about single events is important here. In a pair-closed state, the options compatible with one selected master word satisfy ordinary support at each exact-one group. If only one event can fill a group, all events incompatible with that forced event lose support alongside the master word. Thus each step of a forced chain can be used with that word kept as an assumption.

Starting with one master slack color determines all its ports, their wires and sources. The link groups now have all their word indicators fixed. If none is selected, their complement port must be true by support for zero. Otherwise it must be false. This forces the link slacks, threshold tethers and shared signals. Consequently a surviving pair involving a master option and an event of its block must agree on the event's value. Two surviving master options must agree on shared bits, since the pair needs common support in the shared signal cell.

Now let e survive conditioning on a. Take support for e in its own master cell. This supplies a compatible word u realizing e. In the conditioned state the pair (e,u) also has support in the master cell of R, giving some t realizing a and agreeing with u. If both cells are the same, use the same word. Thus **every** surviving input to a conditional map is covered by at least one complete pin t of the trigger scope. This rules out a map that varies only on spurious auxiliary inputs. We do not claim these pin assignments extend to global solutions.

## 4. Conditional rigidity

Suppose the same-cell map f passes the [three conditional checks](conditional.md) and sends a to a different option b. Fix any t on R realizing a. Consider the protected assignments just constructed.

Each shared bit has a physical two-option source cell. The action of f there gives a unary Boolean function $h_j$ on observed inputs. Both bit values are observed off R. On R there is only the pinned value. In every scope, take any local word consistent with t. Its entire block and incident shared signals have simultaneous pairwise compatible input options. The images are still in their own cells and pairwise compatible, so each whole local palette is used exactly once. All the wiring and group identities hold in the image. In particular,

$$
\sum_{j\in S_i} h_j(x_j)=0\pmod 2
$$

for every such local word. Auxiliary outputs are determined by the output bits. This uses only complete local blocks, never an assumed global extension of a wrong trigger.

Write $h_j(x)=c_j+d_j x$ for each unpinned bit. For any two free bits in the same scope, flip both in a local word. Even parity and agreement with t are unchanged. Subtracting the two output equations gives equal slopes. By connectivity all free slopes equal one common d. On pinned bits put $c_j=h_j(t_j)+d t_j$ using that same d. Every scope has at least one permitted input word, and its parity is even. Substitution yields $Ac=0$, so c is zero.

* If d is one, all observed bits are unchanged. The whole trigger block is unchanged by uniqueness of its auxiliary coloring. This contradicts the prescribed move.
* If d is zero, every observed output bit is zero. Every output cell therefore has the color of the unique completed Sudoku.

The second case must hold for every pin t realizing a. Section 3 covers every surviving input. Thus the map is constant within every cell. This conclusion concerns the form of the certificate itself, even on a branch with no genuine solutions. It is stronger than the observation that a unique solution cannot be moved to a second solution.

## 5. Why the global pass cannot rescue the move

The preceding conditional argument fixes cell identities. The [global pass](map_search.py) can move cells, so it needs a separate argument.

At the root, two events of the same block are compatible exactly when their word predicates overlap. Across blocks, compatibility means the predicates can be witnessed with consistent shared bits. Necessity follows by supporting a surviving pair in one master cell and then supporting that master option and the other event in the other master cell. Sufficiency follows from local protection. This also characterizes the compatibility sets of shared literals, where a literal is a test that one specified bit equals zero or equals one.

Group events with identical full compatibility sets, including self-compatibility. Any automorphism preserves the sizes of these classes. All copies of a given bit literal have the same set. An event has that set only if its predicate is that literal, as can be checked by compatibility with each option of its own master. For a bit absent from its scope, the literal is compatible with every master option, whereas a nonconstant local predicate is not.

A class appearing in two different blocks must represent a shared literal, apart from fixed clues. To see this, test the second event against the first block's master options. With no overlap it accepts all. With one common bit it accepts all or just one side of that bit. A nonconstant predicate of the first block matching those answers must be the shared literal. Hence every remaining non-clue class belongs to a single block. Its size is at most B, since it has at most one event per cell. Here the cells of a shared source circuit always represent shared literals. The repeated local cells per block are bounded by B.

For each bit j its two literal classes are larger than B by construction. Their unpadded sizes are independent of j. Each bit occurs once in each of the five slot positions across the repeated blocks and is the first port in each link group. Its fan-out always feeds five such ports. Every binary cell contributing to one literal contributes once to the other. Master slack events have support size one out of sixteen and cannot be literals. For each of the five links the two slack copies each supply one option for $x_j=0$ and none for $x_j=1$. The other eight options each select one word. Hence the sizes differ by ten. The added paths increase both sizes by $2B+12j$. All the resulting sizes are distinct, and the class of fixed clues is larger still.

Thus every bit literal class is preserved individually. Each master word is distinguished from the other words in its own cell by its compatibility with those classes. To exclude motion of auxiliary events we need a little more. The compatibility pattern of a master option with all the bit literals specifies all five bits of its scope and no other bits. Any image having that pattern must belong to the same block, since no different scope contains those five bits. Its predicate must select just that word. Hence each master option maps within its class of identical compatibility sets. Finally two different options of any blank have disjoint, nonempty predicates on an incident block. Some master word distinguishes them. Its class is preserved, so the options cannot be exchanged by a global map. This even forbids such a move without imposing the weight test.

## 6. A polynomial way through

Reduce every Sudoku exact-one equation modulo two, with one indicator per surviving placement. Two-choice groups express complementation, so alternating paths, sources and splitter ports transmit the Boolean values in the linear system itself. At a splitter each of the three colors occurs in two port domains. At the group vertex the zero-color equation sums the true indicators to one. Thus these linear equations include all the source group equations after substitution.

For a link in slot k, the equation gives $x_j=1+z_j=\sum_t t_k P_{i,t}$ modulo two. Sum the five links. Every even word contributes zero, giving the hidden parity equation for that scope. The ordinary Sudoku linear system therefore forces every x to zero. It need not determine every placement by linear algebra alone.

Now use the original exactly-one semantics. Each complement z is true, so every word with a one in any slot is excluded by its link. The all-zero word is forced in each master. Propagation determines every auxiliary cell. This proves progress and completion for the whole family. Gaussian elimination over a two-element field and monotone filtering have polynomial bit cost in the explicit board size.

The optional solver pass uses the project's existing binary kernel and pair support. The compact run reuses the [strip sign compressor](thirds.py) and the same binary projection, then propagates. It receives just hole locations and row and column missing-symbol sets under independent relabelings. It is not told the scopes, the hidden bits, the wiring, or the completed board.

## 7. What was tested

For m = 32 the explicit side is 70,368,744,177,664. We constructed the strip in memory and verified **137,760 of 137,760** missing digits. We did not materialize the full grid or run the full pair algorithm at that size. The negative result is the argument above.

The [checks](rigid_checks.py) verify rank and connectivity at four sizes. For m = 32 they run pair support on the word representation with all sixteen first-scope pins, sufficient up to translation of the parity system. Each pin leaves 59 possible bit inputs. The 58 independent homogeneous equations on their images allow exactly two maps, zero and identity. The checks also reconstruct the local predicates of all 278,656 candidate placements in the actual compressed strip by propagation and verify the marker counts. Finally, on 400 small inputs they compare the entire feasible set before and after the optional prepass with the 288 valid completed 4×4 grids. These finite checks supplement the proof.

Run from the parent research directory with Python 3.12 and assertions enabled.

~~~sh
python -S -m sudoku.rigid_checks
python -S -m sudoku.conditional_checks
echo '[1,0,0,4,3,4,0,0,2,1,0,3,0,3,2,0]' | python -S -m sudoku.conditional --parity
~~~

The default conditional solver retains its earlier behavior. The combined solver can return unknown. What remains open is whether *every* feasible unfinished state admits polynomially discoverable progress, including when the binary equations leave every candidate individually possible.
