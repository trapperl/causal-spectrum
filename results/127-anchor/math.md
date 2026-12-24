# 127 · When two boards can create a witness

A **witness** is a site whose directions under both commands together determine how the commands correspond. In the [blind cases of 125](../125-witness/report.md), calibration left exactly the same sites ambiguous under both commands. The learner can create a witness by measuring one of those sites twice.

## Assumptions and cost

Use noiseless single-step observations on reset boards. Each board contains grains on a subset of the free sites, with a single command for the whole board. A grain moves precisely when its destination was initially empty and no other grain proposed that destination. The observer sees the final occupancy of every cell. The goal is to distinguish **every** route map consistent with calibration.

The [calibration check](../../binary/bridge127.py) requires complete displacement sets, a common material partition and the frozen graph from 110. It checks for two possible alignments, no uncertainty outside a nonempty set of $F$ free sites, and a common pair of distinct horizontal shifts per command at the free sites. Index each pair in increasing order. Then the measured direction indices for site $i$ take the form

$$
d_{i,0}=x_i, \qquad d_{i,1}=x_i \oplus s.
$$

Here $s$ is the global alignment bit. For each alignment the learner checks one complete map against calibration. Every free site had both candidate destinations occupied when probed, and none had an isolated measurement. Any subset of the $x_i$ can therefore change without affecting those observations. With arbitrary material assignments there are exactly $2^{F+1}$ distinct joint maps.

Every free site needs a grain. Otherwise its routes can change without affecting a reply. If no site is probed under both commands, reverse $s$ and reverse $x_i$ at every site probed under command 1. Every measured proposal stays identical. This indistinguishability argument also applies along an adaptive sequence of replies. **At least two boards and $F+1$ placements are necessary.** At that placement budget the schedule must cover all free sites and repeat exactly one, the anchor, under opposite commands.

The remaining test concerns schedules fixed before either reply. With one anchor, the $F+1$ measured direction bits range freely over all binary vectors. Indeed, the two anchor readings give $s$ by exclusive or. Then any single reading gives its site's $x_i$. Consequently each board must identify all its own measured directions. A failure on one board cannot be rescued by the other.

## A test using only the placement

Make an undirected multigraph for one board. Each grain gives one edge between its two possible destinations. Mark the vertices occupied **before** the step. Each shift is one-to-one, so the degree of a vertex is at most two. Parallel edges count as a cycle of length two.

**A board identifies every assignment if and only if the graph is a forest with at most one marked vertex per component.**

* **Sufficiency.** At an initially empty vertex, the arrival bit equals the parity of the number of proposals, since there can be zero, one or two. In each tree, root at its marked vertex if present, otherwise at any vertex. Work from leaves toward the root. Each nonroot vertex is initially empty. After subtracting the contributions of the decoded edges modulo two, its arrival bit says whether the last edge points toward it. All edges are recovered.
* **Cycle with no marks.** Orient the cycle consistently in either direction. Each vertex receives exactly one proposal in both cases, and all the cycle grains move. The same sites empty and fill under both assignments, even for a pair of parallel edges.
* **Two marks or a marked cycle.** Take a path between consecutive marks. On a cycle with just one mark, start there and traverse the whole cycle back to it. The internal vertices are empty and have no other incident edges. Orient the edges so that internal vertices alternately receive two proposals and zero. Reversing all these edges interchanges two and zero. The endpoints are blocked, even if they coincide, so all grains on this path stay put either way. The same holds for a single edge between marks. All other proposals can be held fixed.

The two failure constructions preserve departures as well as arrivals. A board that fails this test can still resolve some particular assignments. The test characterizes a guarantee for all assignments, and failing to find a candidate in a limited search does not establish impossibility.

## Row capacity and a fallback

A tree with $m$ edges needs at least $m$ initially empty vertices. In a closed row of 48 sites with $g$ grains this requires $g \leq 48-g$. Hence each board can contain at most 24 grains in that row. A fully free row has no room for the extra anchor placement across two boards. More generally, shifts $p_0,q_0,p_1,q_1$ preserve column residues modulo $h=\gcd(48,p_0,q_0,p_1,q_1)$. Each such class in a row has $n=48/h$ cells. If it contains $f$ free sites and $a$ is one when the anchor lies there and zero otherwise, the same argument gives $f+a\leq 2\lfloor n/2\rfloor$.

A construction with **at most three boards and exactly $F+1$ grains** always works for the horizontal shifts from $-6$ through $6$ in this study. For the first command's shifts $p<q$, let $w$ be the largest power of two dividing $q-p$. Color column $j$ by $\lfloor j/w\rfloor\bmod 2$. Since $2w$ divides 48, translation by $q-p$ exchanges colors even across the seam. Place each color on its own board under command 0, omitting an empty board. No two origins of one color can share a landing, and at least one candidate landing per grain is empty. Measure any one free site alone under command 1. All these boards can be chosen in advance.

## Finite check

An [independent enumeration](../../binary/theorem127.py) computes full output boards directly, including departures. It uses neither the study learner nor its simulator. For cyclic rows of lengths 3 through 8 it checks every occupied subset and every unordered pair of distinct nonzero shifts. It also checks every one-anchor schedule on lengths 3 through 5, including both alignments and all shift pairs for both commands. Label reversal is already included by varying all direction choices.

The enumeration found 3,405 universally decodable panels out of 8,184 across 179,604 assignments. It found 4,179 guaranteed schedules out of 15,579 across 468,300 joint maps. The graph criterion agreed in every case. Both full stripes also passed the graph criterion for all 66 in-window horizontal pairs on a row of length 48.

Run `python binary/theorem127.py` and `python -m unittest discover -s binary -p 'test_theorem127.py'` from the project root.
