# When counting pairs creates an equation the line solver cannot see

[Solver](moments.py) · [Checks](moment_checks.py) · [Results](moment_checks.log) · [Saved proof](moment_proof.json)

**Proof draft.** A useful move means a step that preserves at least one completion whenever a completion exists and strictly reduces the remaining choices. The interesting question is whether we can **find** such a step in polynomial time at every unfinished feasible state. Existence alone is easy given a completion. With a uniform polynomial bound on finding a deletion, at most the initial number of placements can be deleted before we can read and check a grid. A procedure promised to work only on feasible inputs can be stopped at its polynomial bound and the answer checked. This is why the discovery guarantee matters.

Two infinite families below separate consecutive steps of the project.

* Even when the [previous counting rule](balance.md), individual integer projections, pair closure and the specified repairs stall, merely requiring nonnegative weights on all the local choices can still leave **every individual placement** feasible.
* Counting the **pairs** of true literals in overlapping tables gives a polynomial-time solution for the first family. On the second, the count on each plane leaves several possible totals. All are multiples of three. Passing these new equations to the project's [eliminator](thirds.py) solves the whole family.

These are counterexamples to a specific collection of earlier move rules and positive results for the enlarged procedure. The universal question remains open. The negative proof does not cover arbitrary product projections, the full collection of experimental search procedures or repetitions of stronger tests inside every trial.

## 1. The 49-point contradiction

Take the 49 points of an affine plane over the integers modulo seven. Each of the 56 lines contains seven points. Each point belongs to eight lines. Each pair lies on exactly one line. Put a Boolean switch at every point. Permit **zero, four or five** switches on along each line.

Suppose there are $s>0$ on. Write $A,B$ for the numbers of lines with four and five on. Count incidences, then ordered pairs of different on-points.

$$
4A+5B=8s,\qquad 12A+20B=s(s-1).
$$

Subtracting multiples of the first equation from the second gives

$$
5B=s(s-25),\qquad 4A=s(33-s).
$$

Nonnegativity gives $25\le s\le33$. The first equation forces $5\mid s$, so only 25 and 30 remain. At 30 the second equation gives $4A=90$, impossible. At 25 there are no five-lines. Pick an off-point. The lines through it partition all the on-points into groups of four, which cannot total 25.

**Every switch is off.** This conclusion uses just two counts and integrality. We never search the $2^{49}$ switch settings.

## 2. Two families of ordinary Sudoku

Take all points of $\mathbb F_7^d$ and all lines $p+tv$ for $v\ne0$, counting each line once. Use all the permitted seven-bit words of the indicated weights on **every** line.

| Family | Dimension | Allowed weights | Words per line |
|---|---|---|---:|
| I | $d\ge2$ | 0, 4, 5 | 57 |
| II | $d\ge3$ | 0, 3, 4 | 71 |

Every point is in a plane, so section 1 solves family I in every dimension. For II the same count in a plane gives

$$
4B=s(s-17),\qquad 3A=s(25-s),
$$

where $A,B$ count lines of weights three and four. A positive total lies between 17 and 25. Checking the two divisibilities leaves 21, 24 and 25. At 25 only four-lines and empty lines occur, impossible at an off-point. Hence every plane total lies in **$\{0,21,24\}$**. These are necessary possibilities only.

Work inside any affine three-dimensional subspace. Let $S$ be its total. Seven parallel planes partition it, so $S=0\bmod 3$. Each point lies in 57 planes, since plane directions correspond to nonzero linear forms up to nonzero scale. Each pair lies in eight planes, since the form must vanish on their difference. Sum the plane totals through point $x$, with switch value $u_x$.

$$
0\equiv57u_x+8(S-u_x)=49u_x+8S\equiv u_x\pmod3.
$$

Thus every bit is zero. This argument also proves full column rank of the plane equations modulo three. Every point is inside such a three-dimensional subspace. At dimension three the unrefined counts for the entire space even admit $s=147$, and each plane test in isolation admits positive totals. Combining the plane equations supplies the missing inference.

### Transfer to the grid

Use the [same construction and markers](balance.md#compiling-the-constraints), with the uniform word list supplied to [the generator](balance_family.py). One master exactly-one group chooses a word on each line. One link per point on that line contains the point's complement and precisely the indicators for words having that bit on. The selected word fixes every linked bit. Conversely the bits fix the word and all the auxiliary colors uniquely by the [strip construction](rigid.md#2-from-the-bits-to-actual-sudoku-cells). The known all-zero assignment builds the clues and is withheld during solving. This gives a unique completion of an ordinary square-box Sudoku. There are $N=7^d$ points, $D=(N-1)/6$ lines per point and $ND/7$ lines. Word lists have bounded size, marker paths and grid side are polynomial in $N$.

## 3. Why the earlier tests stall

Write $a=4$ or $3$ for the smaller positive line weight. Any three specified bits extend to a legal word by filling to weight $a$. Distinct lines share at most one bit.

**Pair support and linear integer tests.** The [support and integer witness argument](balance.md#3-why-even-all-moduli-give-no-individual-move) applies unchanged. To recall the hypotheses, pin any word on the trigger line $R$. A compatible pair represented on two other lines can get support on a new line by specifying at most three shared bits. This protects the local choices through repeated pair closure. Every other master retains at least 22 options, ruling out the one-trial binary finish. Conversely, support in the master cells gives a consistent representation of each surviving placement with some trigger word.

On a line with zero or one prescribed bit, differences of legal words include every free unit vector. Choose a weight-$a$ word with the desired coordinate zero and increase it by one. Hence signed integer combinations of local colorings with coefficients summing to one realize arbitrary integer free-bit marginals. Keep an actual word realizing the queried placement, and the trigger word if present. On other lines, only the bit shared with the trigger must be fixed in every contributing word. Match the queried word's other bits in the signed sums. Shared single-bit wires then agree and all exact-one equations hold. Thus even in a single-placement trial, projecting the linear equalities onto individual coordinates over the integers or any modulus supplies no further deletion.

**Nonnegative witnesses for any one placement at the root.** Fix an entire word realizing the placement. Use a point mass there. On every other line meeting it, choose uniformly exactly $a$ of the six free bits to turn on. This is legal for either intersection bit. Every other free bit now has marginal $a/6$. On disjoint lines, mix uniform words of weight $a$ and $a+1$ with probability $a/6$ on the higher weight. Their expected weight is $7a/6$, as required. Lift each distribution to the deterministic local coloring. All shared point wires agree in marginal, giving a nonnegative rational solution of the exact-one equations, with every value in $[0,1]$. This works for each request separately, including requests for auxiliary events. For value zero, select a different option in the same cell.

The previous lower and upper bounds also hold in these distributions when their seed is true. For a point literal use a word realizing it. The lower bound sums disjoint conditional expectations, and the upper cover uses nonnegativity. They cannot cross. These witnesses do not supply joint probabilities consistent on arbitrary pairs, and the nonnegative argument does not pin two independently requested words.

**Global permutations.** The [compatibility-class proof](balance.md#5-global-maps-that-can-move-cell-identities) still applies. A word indicator occurs at most six times, within the previous bound of seven. There are still eight groups per block. The 245-event bound on a class confined to one block uses occurrences and the number of groups, since at most one threshold in a group can realize a particular nonconstant predicate up to complement. It is independent of the larger master size. Triple coverage keeps a different link from representing the point literal. The two signs still differ by $2D$ slack events and the same padding separates all literal classes. The compatibility sets with those literals fix each master word class. Distinct options of any one exactly-one group are incompatible. They are distinguished by master words. In the same block their nonempty predicates are disjoint. Across blocks incompatibility requires opposite values of the shared bit, which also separates their supporting words. The global permutation test therefore cannot delete an option.

## 4. Why a nonconstant conditional repair cannot move a trigger

Fix a word $t$ on trigger line $R$ realizing the trigger. As in the [conditional proof](balance.md#4-why-the-nonconstant-repairs-fail), the source cells give a unary output function at each point. Only its observed inputs matter. On $R$ one input is seen, and outside it both occur. For every word consistent with $t$ on another line, the corresponding events are pairwise compatible under the pin. The certificate preserves their pairs, so their images fill the palettes and produce a legal output word. The auxiliary coloring is determined once these output bits are known.

Call an output varying when it depends on the input. A line with just one varying coordinate has exactly $a$ constant ones, since its output weights must be consecutive. With at least two varying coordinates, **all free coordinates vary**. Otherwise take two varying positions and a constant-output free position as a buffer. On the remaining four positions put $a-1$ ones respecting the possible pin. Use the buffer to make all four input pairs legal, choosing one for 00 and zero otherwise. The four output pairs range over the whole square, forcing three consecutive output weights, impossible.

With all free coordinates varying, they must all copy or all flip. Swapping a zero and a one between a copy and a flip in a weight-$a$ input changes the output weight by two, impossible. On an unpinned line a flip sends weight $a+1$ to $6-a$, forbidden. In family I even with a pin the flip is impossible. With pin zero, weight five gives output weight one or two. With pin one, it gives two or three. If the free positions copy, the pinned output must also copy. Changing a pinned one to zero breaks weight $a$, and changing a pinned zero to one breaks weight $a+1$. Family II permits an extra flip with pin one, so we use unpinned planes there.

### Family I

Work in any plane containing $R$. If no point varies, the constant outputs form a solution there, hence all zero. A single varying point would give two legal plane solutions by changing its output alone. With at least two varying points their line $L$ copies every free input.

Suppose all varying points are on $L$. The seven other lines through a varying point each have four constant ones, giving 28 distinct constant ones off $L$. Pick one of them, $z$. At least six lines through $z$ meet varying points on $L$. Each then has exactly four constant ones, including $z$. The remaining lines have at most five. This bounds the entire constant-one set by $1+6\cdot3+2\cdot4=27$, a contradiction.

Thus two distinct intersecting lines each copy all free inputs and intersect at a varying point. Every other free point lies on a line meeting both at distinct free positions. Of its eight directions, exclude the two parallels, the direction to the intersection and at most two directions to pins on the lines. The remaining transversal copies throughout. Hence all free points copy. Every point of $R$ also copies by looking at a line other than $R$ through it.

A plane copying $R$ would leave the trigger unchanged, so a map moving it must give the all-zero output on every such plane. These planes cover the space.

### Family II

Use any plane disjoint from $R$. Its varying set is closed under lines by the local lemma. Thus it is empty, a point, a line or the whole plane. Two intersecting full lines fill the plane by taking a transversal through any outside point.

Evaluate the output on the zero input within the plane. This is a legal plane assignment. A single varying point would also allow its one-bit change, but no two of $0,21,24$ differ by one. A line of varying points would force every one of its 49 nonparallel lines to have exactly three constant ones. The varying line copies, so these are 49 lines of weight three in the zero-input output. The formula for $A$ gives only 0, 28 or 8 at the possible totals. Thus the plane either copies entirely or has no variation.

The disjoint planes connect all points outside $R$. Project along $R$ after taking its origin as zero. The inverse image of any quotient line avoiding zero is such a plane. Any two distinct nonzero images either share a line avoiding zero or can be joined through an image outside their common one-dimensional span. Equal images share a plane as well. The quotient has dimension at least two. Hence if any point varies, all outside points copy. Looking at lines meeting $R$ now forces all pins to copy, preventing a change to the trigger. Otherwise the outputs everywhere are constant and solve the system, hence are zero.

For either family this applies for **every** word realizing the trigger. Each surviving event is represented under at least one such word by pair support in its own and the trigger's master cells. The only trigger-changing output is therefore the unique coloring, constant in every cell. The [specified rule](conditional.py) excludes such maps. Producing one would already give the full solution.

## 5. How to discover the count without the coordinates

The algorithm reuses [signed group compression and table discovery](balance.md#6-discovering-the-missing-count-without-the-geometry). Within a line the master and its seven links are recovered because the links have one outside literal each. Two distinct links differ in at least two word choices each way by triple coverage. Across lines at most one literal is shared. The same circuit argument leaves only these large groups after compression.

More generally, take $m$ tables on $n$ signed literals, each with possible weights $0,a,b$ where $0<a<b$. Check that each literal occurs $r$ times and each distinct pair occurs $\lambda$ times. For each proposed total $s$ the necessary block counts are

$$
B=\frac{s[\lambda(s-1)-(a-1)r]}{b(b-a)},\qquad
A=\frac{s[(b-1)r-\lambda(s-1)]}{a(b-a)}.
$$

Reject fractional or negative counts and $A+B>m$. If $s<n$, the blocks through any false literal have total weight $\lambda s$. Reject unless the gcd of the positive weights actually used divides this value. Zero always survives this relaxation. If zero is alone, set every literal false. If every surviving total is divisible by three, add a sum-zero equation modulo three. The eliminator uses signs $1-2x$ and returns only forced signs. The algorithm can leave other divisors unused.

Try all tables of a common width and weight set together. Also take two tables meeting at one point, adding the points on lines joining their other points across the two tables. In the affine families this recovers precisely a plane. In coordinates on the two axes, a point $(u,v)$ off the axes is the midpoint of $(2u,0)$ and $(0,2v)$. Collect all tables contained in that plane. Repeated axis pairs within it can be skipped. This discovers covering planes for I and all planes for II unless the entire family was already solved by the first test. In other systems the heuristic can miss proofs. Every deduction requires the incidence and arithmetic checks on reconstituted tables independently of how they were found.

There are at most quadratically many pairs of explicit tables. Each scan, count, total loop, gcd calculation and linear elimination has polynomial cost in the explicit input size. Every repeated productive pass removes at least one placement. This proves polynomial discovery and solving on these families. It gives no such bound on the number of guesses required on arbitrary puzzles.

## 6. Reproduction and scope

Run from the parent research directory with assertions enabled.

~~~sh
python -S -m sudoku.moment_checks
python -S -m sudoku.conditional --parity --balance --moments < grid.json
~~~

The solver accepts a flat JSON array with zero for blanks. The new pass is optional. The checks use all 32,768 local map specifications per menu, including pinned cases, plus exhaustively enumerated small incidence systems. The relabeled dimension-three tests use the exact-one equations before grid compilation. The second family produced 399 plane equations and fixed all 343 switches. The family I dimension-two run uses the actual compressed strip, with scrambled row, column and symbol labels. Its side is $2^{52}$ and it has 541,233 holes. The previous count returned zero moves. Integer projection gave period one for all 19,201 compressed variables. The single saved certificate identifies 49 point values. Applying the same deduction and propagating recovered all 541,233 digits. The checker also rejects three corruptions. Use the checks with the optional flag --write only to regenerate the certificate.

The enormous full board and its full pair matrix were never materialized. The pair and repair limitations are proof arguments. The 400 small 4×4 cases check preservation of solution sets. They establish no improvement in the solve rate for human-sized puzzles.

**Next proof target.** The point and pair incidence counts need not be uniform in a general residual puzzle. Can the existing projection machinery find a nonnegative integer combination of tables that equalizes these incidences on a useful subset, or prove a useful deduction when equalization fails? Either way, discovery cost and guaranteed progress still require proof.
