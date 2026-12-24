# 117 · How can one grain resolve a group of unknowns?

[Experiment](report.md) · [Observed components](../../binary/scope_components.py) · [Planner](../../binary/scope_represent.py) · [Independent replay](../../binary/replay117.py)

Suppose two sites always have opposite labels, and two grains can each reach the same two empty cells. Both grains together fill one of each cell regardless of which label is at the first site. One grain alone reveals its label, and the relation gives the other. A useful board can contain **fewer** grains than there are uncertain sites.

## What came from Quantum Reality

| Research note | Transfer to this experiment |
|---|---|
| [Exact-one solution structure, Lemma 2](https://github.com/trapperl/quantum-reality-research/blob/a2a81d21efebcf976336c3bb365012fdbdb4db78/research/bqp-cancellation-geometry/sudoku/solution_structure.md) | A connected system of pair equations can be represented by one root value and signs. We derive those equations from the measured moves. |
| [Independent affine representatives](https://github.com/trapperl/quantum-reality-research/blob/88c2ce300cd99b2f886e0f9baba5ddbc21da3de0/research/bqp-cancellation-geometry/sudoku/rank_selection.md) | Choose independent measurements from distinct groups. Here occupying a site removes a measurement row, so the fixed-vector exchange algorithm alone does not solve the board design. The path test below accounts for that change. |
| [R185, operational ordering](https://github.com/trapperl/quantum-reality-research/blob/2fb3b3c555b766e61b54129cde6bcc0f463c5832/derivations/R185.md) | Compare what two interventions reveal along each possible difference. In this binary setting we can use kernel inclusion. When neither dominates, the planner needs a secondary criterion. |
| [Reusing equivalent subproblems](https://github.com/trapperl/quantum-reality-research/blob/88c2ce300cd99b2f886e0f9baba5ddbc21da3de0/research/bqp-cancellation-geometry/sudoku/shared.md) | Cache a canonical list of remaining conflicts. Split blocks when no selectable grain belongs to both. |

These are mathematical adaptations to the grain simulator. No conclusion about quantum physics or the complexity of general satisfiability follows.

## From observations to free choices

Start in the [independent blocked family](../116-observe/math.md) identified at calibration. A binary site has two possible routes for each command with a common label correspondence. Let $x_i$ select the route. A possible proposal then has the form $x_i$ or $1+x_i$ over the field of two elements. When an initially empty target has at most two possible senders, exactly one proposal is equivalent to odd parity. Its observed state supplies an equation on one or two sites. An origin's departure tells whether its selected destination newly filled. If just one of the two destinations filled, this also fixes the origin's route.

The learner constructs a graph of $x_i+x_j=c$ edges. A unary equation joins an origin to a fixed zero vertex. Traversing the signed edges either detects a contradiction, fixes an anchored component or leaves one freely selectable root. A site with no edges forms its own component. With $d$ free components every internal assignment is determined by a vector of $d$ bits, so the family has $2^d$ possibilities. This uses only the panels, the inferred correspondence and measured answers. The audit later checks the same equivalence classes relative to a true map.

## Arrival rank when the board changes the measurement

Fix a command. The optional grains are the unresolved origins. For every grain $i$ let $u_i,v_i$ be its two distinct possible destinations. Assume at most two candidate senders per destination across all these origins. For a selected set $S$, delete the rows at occupied sites using projection $P_S$. The column describing the effect of flipping component $G$ is

$$
a_G(S)=P_S\sum_{i\in S\cap G}(e_{u_i}+e_{v_i}).
$$

These columns form a binary matrix $A_S$. The arrivals are an affine function of the free bits. Constants from observed signs change the answer, while the kernel determines which differences it hides. The guaranteed arrival rank is the number of independent binary measurements. A component is individually identifiable if every kernel vector vanishes there. A rank-one measurement of two bits can reveal only their relative choice.

### Why one representative per group suffices for the rank objective

Take any board of rank $r$, even one with several grains from the same group. Choose a nonsingular $r$ by $r$ minor. For each of its columns expand the sum of individual grain contributions. Multilinearity of the determinant implies at least one nonzero term choosing **one grain from each of the r groups**. Keep only those grains. Every row of the minor stays open. Additional rows may open, so the selected columns remain independent.

Any group individually identified by the original board belongs to every column basis. Otherwise its column could be expressed through a basis omitting it, producing a kernel vector that flips the group. The smaller independent board therefore retains every originally identified group and may identify more. This proves sufficiency for maximizing rank and, at equal rank, individually resolved sites, under an upper budget on grains. The experiment permits any subset of unresolved origins. Each chosen representative costs one grain and reveals its entire group.

### Accounting for blockers

For a board with one representative per selected group, regard each selected origin as an edge between its two candidate landing cells. An occupied destination removes its row from the binary incidence matrix. A dependence is a nonempty set of edges having even degree at every remaining open vertex. Any cycle gives such a dependence, including two parallel edges. A path between two occupied endpoints does too. Conversely, an acyclic nonempty dependent set must have two leaves in a nontrivial tree. Both leaves are occupied, giving such a path.

Since candidate degree is at most two, following each edge in both directions enumerates every segment and cycle. A forbidden set contains all origins along a cycle, or all origins along a path together with both endpoint blockers. Duplicate origins count once. We also forbid pairs from the same group and remove redundant supersets.

To keep the best independent board, the planner must delete at least one origin from each forbidden set. It splits disconnected blocks and branches on keeping or dropping a frequent origin. It caches equal residual lists of forbidden sets. Positive integer costs encode rank first, then the number of recovered sites, then uncertain groups with small spatial margins. If the soft search threshold is reached the remaining greedy cover is feasible, but optimality is withheld. Search time can be exponential.

### Comparing commands

Board $A$ distinguishes every difference board $B$ can distinguish exactly when $\ker A\subseteq\ker B$. Each optimized independent board reads a set of component coordinates, so this is simply containment in the opposite direction for the revealed coordinate sets. If one set strictly contains the other, choose it. Otherwise compare the frozen objectives. Two equally ranked boards can resolve different uncertainties.

## Boundaries of the claim

The optimum concerns the rank of **arrivals before a response**, with the measured history fixed, arbitrary subsets of free sites, the two supplied commands and binary fan-in. It does not maximize the accuracy of guesses on unobserved sites. A realized departure can supply additional information to a dependent control board. Changing the first board or using more than two candidate senders is outside this proof.

[Exhaustive tests](../../binary/test_scope_represent.py) evaluated all 64 placements on each of 30 small geometries. They enumerated the possible group assignments for each placement and compared distinguishable arrival patterns and fixed sites with the optimizer, including repeated representatives. [Two-stage tests](../../binary/test_replay117.py) independently trace the consistent flip sets through successive measurements.

## A separate lower bound that also covers departures

The [post-score check](../../binary/limits117.py) uses only the free **singletons** after the first probe. A singleton can flip independently without changing the prior history. For a fixed second command, take three such sites where the first site's two possible destinations are the other two. If a grain is absent at any member of the triple, its outgoing label is invisible. If all three grains are present, both choices at the first origin are blocked. Even knowing every departure cannot reveal the invisible label.

Pack disjoint triples for each command. On any board, pick one invisible singleton from each triple. All chosen labels can flip simultaneously. The smaller of the two packing counts is therefore a lower bound on residual binary choices after **any** second board, conditional on keeping the first measurement fixed and allowing unrestricted shared label maps. Greedy packing need not give the tightest bound.

[All 72 active worlds](limits.json) had a strictly positive lower bound. Across the 48 primary worlds the bound totals 922 bits and the planner left 1,147. Across the 24 shuffled worlds the bound totals 222 and the planner left 267. The lower bound equaled the actual residual in nine primary and four shuffled worlds. Elsewhere a gap remains for approaches that exploit the values of departures. This check was added after scoring. It has no effect on the frozen decision.
