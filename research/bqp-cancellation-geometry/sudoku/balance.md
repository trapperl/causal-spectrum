# When repairs and all single-placement modular tests stall together

[Generator](balance_family.py) · [Counting pass](balance.py) · [Checks](balance_checks.py) · [Log](balance_checks.log) · [Certificates](balance_proofs.json)

**Proof draft.** The [previous family](rigid.md) defeated nonconstant repairs but yielded to parity. Does failure of those repairs force progress by linear arithmetic? **No.** Here is an infinite family of uniquely solvable square-box Sudokus on which the same repair rules, pair support, single-placement trials with a binary finish, and individual integer projections of the linear exact-one equations all stall. This includes testing the same linear equations modulo every modulus. A polynomial-time counting rule discovers the missing deductions from the constraints.

The key distinction is that an integer solution of the relaxed equations can assign *negative* amounts to choices. Counting uses the fact that genuine choices are nonnegative and each Boolean event occurs at most once. The negative result concerns individual projections. It does not cover arbitrary inequalities, degree-two products, or every other tool in the project.

## 1. The first contradiction

Imagine 49 switches arranged in seven columns of seven. Each column permits at most three on. There are also seven crossing lines through a given switch x. Each line has seven switches and must contain zero, five or six on. Apart from x, these lines partition the 42 switches outside its column.

If x is on, the seven lines require at least 28 more switches on. The six other columns allow at most 18. Including x in both counts, **the same set would have to contain at least 29 and at most 19**. So x is off. This works for every switch.

The solver is never given the switches or the lines. It reconstructs local tables of choices and proves incompatible bounds on their shared variables. In the first test it recovered all 364,791 missing digits from the compressed puzzle after independent relabeling of rows, columns and symbols.

## 2. An infinite family

Use the N points of the d-dimensional vector space over the field of seven elements, where $N=7^d$ and $d\ge 2$. A line consists of the seven points $p+tv$ with one fixed nonzero direction v. Two different points determine exactly one line. Lines in the last coordinate direction partition the points into **columns**. Call the other lines **crossing lines**. At each point there are $D=(N-1)/6$ lines, of which $r=D-1$ are crossing lines.

Each point has a bit. Use these permitted local words of length seven.

| Line type | Allowed numbers of ones | Words |
|---|---|---:|
| Crossing | 0, 5, 6 | 29 |
| Column | 0, 1, 2, 3 | 64 |

The other points on the r crossing lines through x partition all points outside its column. If x is one, the sum over x and those outside points obeys

$$
1+4r \ \le S\le\ 1+3(N/7-1).
$$

The two bounds count exactly the same points, omitting the other six in the column of x. The lower bound exceeds the upper since $4/6>3/7$ and $N>7$. Thus the all-zero assignment is the unique solution. Each permitted table has full projection onto any three positions. For crossing lines, assign all zeros if the three bits are zero. Otherwise extend to weight five. Columns can extend by zeros.

### Compiling the constraints

Use the [existing exact-one compiler](unique_family.py) and [Latin strip embedding](uniqueness.md#4-from-exactly-one-groups-to-a-sudoku). For each line create a master group with one indicator per legal word. For each of its seven positions add a link group with the complement of that point's bit in the first slot and every word indicator having a one there in the remaining slots. Both groups require exactly one true literal. The sole selected word determines the bits and vice versa. As in [the earlier construction](rigid.md), each Boolean assignment has a unique auxiliary coloring. Clues outside the strip are fixed, and box constraints repeat column constraints on the strip. The all-zero assignment is used to build the clues, then withheld from the solver.

A modification of the source paths prevents global permutations from moving a choice. For point j numbered from zero, replace its complement's source edge with an alternating two-color path with $2(256+5Dj)$ additional edges. This preserves the endpoint colors and has one extension. Section 5 justifies the lengths. The number of edges is polynomial in N, and the maximum palette size is 65. The earlier embedding therefore produces ordinary Sudoku grids of polynomial side in N.

## 3. Why even all moduli give no individual move

### Local consistency

All the word support arguments in [sections 2 and 3 of the earlier proof](rigid.md) use only deterministic wiring, a master word at each block, overlaps of size at most one and the ability to extend any three specified bits. These properties hold here. To recall the argument, temporarily fix a complete word on one line R realizing a trigger placement. Support an event pair by words on the two relevant lines agreeing on common bits and with R. When a new requirement needs support, its line is either already represented or has at most three prescribed bits. Extend to a legal word. This protects every such pair through repeated filtering, including after conditioning on the trigger. Fixing one bit leaves at least seven words on every other line, ruling out the one-placement binary finish.

Conversely, a master choice fixes all its ports and sources by propagation, then all its links and auxiliary edges. In a pair-closed branch any surviving placement e must have support in its master cell, giving a word u. Supporting the pair of e and u in the trigger master gives a word t realizing the trigger and consistent with u. If the lines coincide use the same word. This covers all surviving placements by local representations even when the branch has no actual solution.

### Signed integer witnesses

A stronger fact holds for either local table, both unrestricted and after fixing any one bit. Differences of permitted words include every unit vector on the free positions. On a crossing line choose a weight-five word with a zero at the desired free position and flip it to reach six. This works even with another bit prescribed. On a column take zeros on the free positions and flip the desired bit.

Hence any integral vector of free bit values can be realized as the signed sum of permitted words with integer coefficients adding to one. Give one permitted word coefficient one, then add multiples of the unit differences. Here the coefficients may be negative. Use the same coefficients for every placement indicator local to the line. All linear exact-one equations still hold, since each word gives a valid local coloring and the coefficients sum to one. Shared wires agree because a Boolean function of one input bit is affine on that bit.

To protect **one requested placement**, take the word u realizing it as above. In the trial case also take t on R. Give the point bits the values of those words, consistently on their overlap. Give every other point arbitrary Boolean values. Use the actual local coloring on the one or two selected lines. For each remaining line use signed weights realizing its assigned bit values. Only the intersection with R must be fixed in every contributing word, since only R was pinned for the trial. Agreement with u elsewhere is needed in the integer sums. Thus at most one bit per remaining line needs to be fixed word by word.

Every contributing local event survives filtering by the protection argument. In particular the integer witness respects the zero entries from deleted placements. This gives an integer solution making the requested placement one. To make it zero, request another surviving placement of the same cell if available. The same construction applies without a trigger at the root. Previously forced singleton values follow from the equations. By induction there can be no first further deletion by alternating these projections and pair filtering, including during one placement trial. Reducing the integer witnesses modulo any modulus keeps them valid. This argument does not assume a simultaneous Boolean realization of the projections, and it does not grant the integer relaxation any products encoding forbidden pairs.

## 4. Why the nonconstant repairs fail

Consider a same-cell conditional map satisfying the [pair certificate](conditional.md). As above, fix a word t on the trigger line R. Each point's physical two-option source cell induces a unary output function on its observed bit values. On R there is just one input per point. Every other point sees both values. For any local input word consistent with t, all the events in that line's gadgets are pairwise compatible. Their outputs still fill the palettes, and therefore the output bits form a permitted word. This forces all auxiliary outputs once the output bits are known.

### Local map lemma

On a crossing line with zero or one input bit pinned, unary maps taking every permitted input to a permitted output must do one of three things on observed inputs.

1. Copy the inputs.
2. Return all zeros.
3. Fix at least five output bits to one.

To see this, call a coordinate varying if its output can take both values. If none vary the result follows from the allowed weights. If exactly one varies, the two output weights differ by one, so they must be five and six.

Suppose at least two vary. First take no pin or one input pinned to one. Start with all free inputs one. Flipping any one or any two free inputs produces an allowed input. Let b be the output at the starting vector, even if that vector is itself disallowed. For two varying positions the two single flips and their double flip have allowed output weights. Each single flip is adjacent in weight to the double flip, so all three weights belong to five and six, and the two single weights are equal. Thus b agrees on all varying positions. A constant free position would also make b an allowed output by flipping that position alone. Then flipping two varying positions would change its weight by two, impossible. Consequently all free positions vary. Their common output in b must be one since otherwise flipping two gives weight two or three. With a pinned one, the double flip also forces that pinned output to be one. The map is identity on observed inputs.

With a zero pin, the all-ones free input, its single flips and the all-zeros free input are allowed. The initial output must have weight five or six for a single flip to be legal. With five, each varying position starts at zero so there are five constant ones. With six, every varying position starts at one. Flipping all free inputs decreases the weight by the number of varying positions. With at least two varying, only a decrease by six works. That gives identity on the free inputs and zero on the pin.

The finite checker independently enumerates 16,384 unrestricted choices of the seven unary functions and 8,192 for each pin value. A pinned one that stays one is compatible with the identity case, which is why a single constant one at the pin alone does not imply case 3.

### From one line to all lines

If a point **outside R** outputs constant one, every crossing line through it must have at least five constant ones by the lemma. The identity case is impossible at that free point. The constant-one set then violates the same count as in section 2, because every column allows at most three constant ones. Thus no such point exists. In particular case 3 is impossible on any crossing line other than R, since at most one of its points belongs to R.

All crossing lines other than R are therefore identity or zero. The points outside R in distinct columns share a crossing line. Those in the same column can be connected via a point outside R in a different column. Since every outside point sees both bit values, shared outside points force agreement on which map type applies. Every point on R also belongs to a crossing line other than R. Hence the same type applies to the entire pinned system, including the outputs on R.

Identity cannot change the trigger. The only remaining possibility for every pin t is the all-zero output, with the unique auxiliary coloring. All surviving events lie under some such pin, so the whole repair is constant in each cell. The previous nonconstant repair rule cannot use it. Knowing that constant output already provides the completed board.

## 5. Global maps that can move cell identities

We use the [earlier compatibility-class argument](rigid.md#5-why-the-global-pass-cannot-rescue-the-move). Two events are compatible at the root precisely when they have mutually consistent realizing words. Necessity follows by taking support in their master cells. Sufficiency follows from the local extension argument. All occurrences of one point literal have identical compatibility sets. A nonconstant predicate appearing in identical compatibility classes in two different blocks must be a single shared literal. Test against all words in the first block and use the at-most-one-bit overlap.

Here are explicit size bounds for the markers in this version of the compiler.

* A class confined to one block has at most 245 events. Its predicate can equal at most one word indicator or its complement. That indicator has at most seven occurrences. Its binary circuit uses at most $1+6(7-1)+24\cdot7=205$ cells. Each fan-out split costs at most six edges, and each occurrence uses at most two conversions of at most nine edges each and a last wire of at most six. The eight groups each add at most two slack events and three events on a single threshold tether. Distinct thresholds cannot give the same predicate or its complement. Every word occurs, so the slack indices all have nonempty support.
* Each point's own source circuit before padding has the same size because it feeds D first ports. It contributes equally to both signs. Other contributions per incident block to a specified point literal come from at most two slack edges and the threshold tethers of its own link and the master, at most eight events. A different link cannot encode that point literal, because its complement option groups all words with its own bit zero, on which the other bit still varies. Individual words are never literals. The two signs differ in size by exactly $2D$ from those slack edges. The threshold tethers and other binary cells contribute equally to both signs.
* Padding adds $512+10Dj$ to both classes of point j, so all the literal sizes are mutually distinct and exceed the unmarked bound. The fixed clues form a still larger class.

A permutation preserving conflicts must preserve each point literal class. The list of compatible literals for a master word specifies exactly its seven point values. Any image has the same scope and represents the very same word. In particular each master word stays in its compatibility class. Any two different options of the same blank are distinguished by a master word, so the earlier global deletion test cannot move one to the other.

## 6. Discovering the missing count without the geometry

Compress two-option exactly-one groups into complementary signed literals as before. Take a remaining group P. Whenever a second group consists of a proper subset T of P and just one outside literal z, the truth value of the complement of z equals the sum on T. For every possible winner of P, this determines a pattern of truth values for all such linked terms. This inference requires no prior knowledge of the hidden points. The pass uses simple groups of length at least four and overlaps of at least two.

For a proposed true literal x, collect tables containing x for which every pattern with x true requires additional true terms. Take tables whose remaining terms are disjoint. Their minimum additional counts plus one give a lower bound on a sum of distinct literals. Upper-bound the same sum by covering terms with tables, each charged its maximum number of true terms. Uncovered terms cost one each. Overlap in the upper cover is safe by nonnegativity. A strict gap proves x false. The [verifier](balance.py) reconstructs these bounds from the signed groups and the proposed indices, independent of the order used to find them.

In this family the long groups after sign compression are the masters and their links. Remaining tether groups of size three do not enter discovery. Each true word indicator and shared literal has its own sign component because different sources give different local predicates. The slack copy of each group repeats the same literals via its two-choice color requirements. Other links of the same block differ by at least two terms in either direction, by full triple coverage. Across blocks the only possible common term is a single shared complement. Thus only the masters have useful links and the engine recovers exactly the line tables.

The positive-gain tables are precisely the crossing lines through x, disjoint off x. A column outside x's column covers seven counted points at cost three. Any crossing line costs six and covers at most seven. The greedy lowest-cost-per-new-term cover therefore takes all the other columns, leaving x at cost one. This proves automatic discovery for the whole family. Setting every point to zero eliminates every nonzero word and propagation completes the board.

The number of tables and their patterns is polynomial in the explicit input length. Each lower scan considers each table once. Every upper step covers a new term, with costs compared as exact fractions. The previous transformations, if needed after this pass, retain their own polynomial bounds and can return unknown. The discovery heuristic need not find every valid counting proof.

## 7. Reproduction and limits

The dimension-two example has side 18,014,398,509,481,984. The experiment uses the compact strip of 364,791 blanks, with 748,874 eligible placements. It never constructs the whole grid in memory. The negative claims about the full pair solver and transformations above are mathematical arguments. The measured integer pass gave period one for all 11,116 compressed variables. The counting pass found 49 certificates. Dimension three was checked on the underlying equations only. The 400 small 4×4 grids check solution preservation and correctness. The 40 signed test systems include both unique and multiple solutions. They do not establish a new solve rate for standard Sudoku.

From the parent research directory, with Python 3.12 and assertions enabled, run

~~~sh
python -S -m sudoku.balance_checks
python -S -m sudoku.conditional --parity --balance < grid.json
~~~

The CLI accepts a flat JSON grid with zero for blanks. Both switches are optional. The [saved proofs](balance_proofs.json) refer to canonical signed group indices after the fixed shuffle in the [test](balance_checks.py). The checker rebuilds the puzzle and verifies them. Run with --write only to regenerate that file.

**Remaining proof question.** The failure of a transformation has not forced a successful linear projection. This example instead exposes a gap between signed local witnesses and nonnegative counts. We still need a guarantee of progress when even nonnegative local weights accommodate every individual choice.
